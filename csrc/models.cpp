// Predictions: trees and their forests, naive Bayes, nearest neighbours.
#include <atomic>

#include "common.h"
#include "trees.h"

namespace turbosk {
namespace {

class Forest {
 public:
  // A tuple for each tree: its nodes and values as scikit-learn keeps them, the
  // features it was given or None, and their number. None where a new sum
  // starts. `offsets` are those of the fields of a node: the children, the
  // feature, the threshold, and where missing values go. The trees stay `as_they_are`
  // where there are few rows: to arrange them takes a look at each node.
  Forest(i64 width, const py::list& members, const std::vector<i64>& offsets, bool as_they_are, int threads) : trees_(width) {
    require(offsets.size() == 5);
    for (const py::handle& member : members) {
      if (member.is_none()) {
        trees_.part();
        continue;
      }
      const auto parts = member.cast<py::tuple>();
      require(parts.size() == 4);
      const auto nodes = parts[0].cast<py::array>(), values = parts[1].cast<py::array>();
      const i64 n_features = parts[3].cast<i64>(), count = nodes.shape(0), step = nodes.strides(0);
      require(nodes.ndim() == 1 && 0 < count && count <= std::numeric_limits<i32>::max());
      for (std::size_t k = 0; k < 5; ++k) require(offsets[k] >= 0 && offsets[k] + (k < 4 ? 8 : 1) <= nodes.itemsize());
      require(holds<double>(values) && (values.flags() & py::array::c_style) && values.size() == count * width);
      const i64* chosen = nullptr;
      if (!parts[2].is_none()) {
        const auto features = parts[2].cast<py::array>();
        chosen = solid<i64>(features, 1);
        require(features.shape(0) == n_features);
      }
      const char* const at = static_cast<const char*>(nodes.data());
      trees_.add({at + offsets[0], at + offsets[1], at + offsets[2], at + offsets[3], at + offsets[4], step,
                  static_cast<const double*>(values.data()), chosen, count, n_features});
    }
    if (as_they_are) {
      kept_ = members;
      return;
    }
    bool built;
    {
      py::gil_scoped_release free;  // `members` keeps the arrays
      built = trees_.arrange(threads);
    }
    require(built);
  }

  // Adds up or assigns, then divides unless `divisor` is 0. With `begin`, the
  // result starts from it.
  bool predict(const py::array& x, int vote, int check, double scale, double divisor, const std::optional<double>& begin,
               const py::array& out, int threads) const {
    double* const to = writable<double>(out, 2);
    const i64 outputs = out.shape(1);
    const Vote how = static_cast<Vote>(vote);
    require(out.shape(0) == x.shape(0) && fits(how, outputs));
    const double start = begin.value_or(0.0);
    const bool whole = begin.has_value();
    return go(x, how, check, scale, divisor, outputs, threads, [&](i64 at, i64 n, auto&& votes) {
      double* const some = to + at * outputs;
      if (whole) std::fill_n(some, n * outputs, start);
      return votes(some);
    });
  }

  // The place of the largest vote, or the item of `classes` there.
  bool labels(const py::array& x, int vote, int check, double divisor, const std::optional<py::array>& classes, const py::array& out,
              int threads) const {
    i64* const to = writable<i64>(out, 1);
    const i64 width = trees_.width();
    const i64* const names = classes ? solid<i64>(*classes, 1) : nullptr;
    const Vote how = static_cast<Vote>(vote);
    require(out.shape(0) == x.shape(0) && (!classes || classes->shape(0) == width) && fits(how, width));
    return go(x, how, check, 1.0, divisor, width, threads, [&](i64 at, i64 n, auto&& votes) {
      double* const some = scratch<double>(1, kTile * width);
      return votes(some) && largest(some, n, width, names, to + at);
    });
  }

  // -(2 ** -(sum / most)) with the power of numpy
  bool scores(const py::array& x, double most, const py::object& power, const py::array& out, int threads) const {
    double* const to = writable<double>(out, 1);
    require(out.shape(0) == x.shape(0) && fits(Vote::add, 1));
    const Function function(power, 2);
    return go(x, Vote::add, kAnything, 1.0, 0.0, 1, threads, [&](i64 at, i64 n, auto&& votes) {
      double* const some = to + at;
      if (!votes(some)) return false;
      for (i64 i = 0; i < n; ++i) some[i] = -(some[i] / most);
      function(2.0, some, some, n);
      for (i64 i = 0; i < n; ++i) some[i] = -some[i];
      return true;
    });
  }

  // The weighted median over the trees. Returns the rows it is not sure of.
  py::object medians(const py::array& x, const py::array& weights, int check, const py::array& out, int threads) const {
    double* const to = writable<double>(out, 1);
    const double* const weight = solid<double>(weights, 1);
    const i64 m = trees_.trees();
    require(out.shape(0) == x.shape(0) && weights.shape(0) == m && fits(Vote::columns, m));
    for (i64 t = 0; t < m; ++t) require(weight[t] > 0 && weight[t] <= std::numeric_limits<double>::max());
    std::vector<std::vector<i64>> parts(static_cast<std::size_t>(std::max(1, threads)));
    const double margin = 4.0 * static_cast<double>(m) * std::numeric_limits<double>::epsilon();
    const bool fine = go(x, Vote::columns, check, 1.0, 0.0, m, threads, [&](i64 at, i64 n, auto&& votes) {
      double* const some = scratch<double>(1, kTile * m * 3);
      double *const columns = some + kTile * m, *const own = columns + kTile * m;
      if (!votes(some)) return false;
      turn(some, m, n, m, columns, kTile);
      for (i64 t = 0; t < m; ++t) {
        std::fill(columns + t * kTile + n, columns + (t + 1) * kTile, static_cast<double>(t));
        std::fill_n(own + t * kTile, kTile, weight[t]);
      }
      alignas(64) double middle[kTile];
      alignas(64) u64 doubtful[kTile];
      if (!loops().median(columns, own, m, margin, middle, doubtful))
        for (i64 i = 0; i < n; ++i)
          if (doubtful[i]) parts[static_cast<std::size_t>(slot())].push_back(at + i);
      std::copy_n(middle, n, to + at);
      return true;
    });
    if (!fine) return py::none();
    std::vector<i64> all;
    for (const auto& part : parts) all.insert(all.end(), part.begin(), part.end());
    return py::array_t<i64>(static_cast<py::ssize_t>(all.size()), all.data());
  }

  static bool largest(const double* votes, i64 n, i64 width, const i64* names, i64* out) {
    bool ordered = true;
    for (i64 i = 0; i < n; ++i, votes += width) {
      i64 place = 0;
      double most = votes[0];
      ordered &= most == most;
      for (i64 k = 1; k < width; ++k) {
        const double v = votes[k];
        ordered &= v == v;
        const bool more = v > most;
        place = more ? k : place;
        most = more ? v : most;
      }
      out[i] = names ? names[place] : place;
    }
    return ordered;
  }

 private:
  bool fits(Vote vote, i64 outputs) const {
    if (outputs < 1 || trees_.trees() < 1) return false;
    if (vote == Vote::scaled) return trees_.width() == 1;
    if (vote == Vote::columns) return trees_.width() == 1 && outputs == trees_.trees();
    return outputs == trees_.width() && (vote == Vote::add || trees_.trees() == 1);
  }

  // finish(first row, rows, votes), where votes(out) writes those of the rows.
  template <class F>
  bool go(const py::array& x, Vote vote, int check, double scale, double divisor, i64 outputs, int threads, F&& finish) const {
    return by_float(x, [&](auto type) {
      using T = decltype(type);
      const Table<T> from(x);
      const i64 n = from.n, m = from.m;
      require(x.ndim() == 2 && trees_.columns() <= m && m > 0);
      py::gil_scoped_release free;
      return share(n, kTile, threads, [&](i64 lo, i64 hi) {
        u32* const keys = scratch<u32>(0, static_cast<i64>(trees_.room(m)));
        const Flags flags(FE_OVERFLOW);
        const Rows<T> source(from, kTile, true);
        for (i64 at = lo; at < hi; at += kTile) {
          const i64 size = std::min(kTile, hi - at);
          const T* const some = source.at(at, size);
          const auto votes = [&](double* out) {
            return trees_.predict(loops(), some, source.step, size, m, vote, check, scale, divisor, keys, out, outputs);
          };
          if (!finish(at, size, votes)) return false;
        }
        return flags.clean();
      });
    });
  }

  Trees trees_;
  py::object kept_;  // the arrays of trees that stay as they are
};

// The class with the largest prior[c] + (start[c] - 0.5 * distance from its
// mean), or, with `out` of two dimensions, these numbers in Fortran order.
bool likelihoods(const py::array& x, const py::array& means, const py::array& variances, const py::array& start, const py::array& prior,
                 const std::optional<py::array>& classes, const py::array& out, int threads) {
  const Table<double> from(x);
  const double *mean = solid<double>(means, 2), *variance = solid<double>(variances, 2);
  const double *begin = solid<double>(start, 1), *known = solid<double>(prior, 1);
  const i64 n = from.n, m = from.m, count = means.shape(0);
  require(x.ndim() == 2 && means.shape(1) == m && variances.shape(0) == count && variances.shape(1) == m && start.shape(0) == count);
  require(prior.shape(0) == count && count > 0 && out.ndim() >= 1);
  const bool labels = out.ndim() == 1;
  double* numbers = nullptr;
  i64* places = nullptr;
  i64 leap = 0;
  const i64* names = nullptr;
  if (labels) {
    places = writable<i64>(out, 1);
    require(out.shape(0) == n);
    if (classes) {
      names = solid<i64>(*classes, 1);
      require(classes->shape(0) == count);
    }
  } else {
    const Table<double> to(out);
    require(to.n == count && to.m == n && (to.column == 1 || n < 2) && out.writeable());
    numbers = const_cast<double*>(to.data);
    leap = to.row;
  }
  py::gil_scoped_release free;
  if (n > 1 && m > 1 && !from.solid() && from.upright()) {  // numpy then adds column after column
    return share(n, kTile, threads, [&](i64 lo, i64 hi) {
      double* const all = scratch<double>(0, count * (kTile + 1));
      double* const one = all + count * kTile;
      const Flags flags(kWarned);
      for (i64 at = lo; at < hi; at += kTile) {
        const i64 size = std::min(kTile, hi - at);
        std::fill_n(all, count * kTile, 0.0);
        for (i64 j = 0; j < m; ++j) {
          const double* const own = from.data + j * from.column + at;
          if (!loops().d.ordinary(own, size, kFinite)) return false;
          for (i64 c = 0; c < count; ++c) loops().add_distances(own, mean[c * m + j], variance[c * m + j], all + c * kTile, size);
        }
        for (i64 c = 0; c < count; ++c)
          for (i64 i = 0; i < size; ++i) {
            const double half = 0.5 * all[c * kTile + i];
            const double rest = begin[c] - half;
            all[c * kTile + i] = known[c] + rest;
          }
        for (i64 i = 0; i < size; ++i) {
          for (i64 c = 0; c < count; ++c) one[c] = all[c * kTile + i];
          if (!labels) for (i64 c = 0; c < count; ++c) numbers[c * leap + at + i] = one[c];
          else if (!Forest::largest(one, 1, count, names, places + at + i)) return false;
        }
      }
      return flags.clean();
    });
  }
  return share(n, 32, threads, [&](i64 lo, i64 hi) {
    double* const all = scratch<double>(0, count);
    const Rows<double> source(from, 1, true);
    const Flags flags(kWarned);
    for (i64 i = lo; i < hi; ++i) {
      const double* const row = source.at(i, 1);
      if (!loops().d.ordinary(row, m, kFinite)) return false;
      for (i64 c = 0; c < count; ++c) {
        const double half = 0.5 * loops().distance(row, mean + c * m, variance + c * m, m);
        const double rest = begin[c] - half;
        all[c] = known[c] + rest;
      }
      if (labels) {
        if (!Forest::largest(all, 1, count, names, places + i)) return false;
      } else {
        for (i64 c = 0; c < count; ++c) numbers[c * leap + i] = all[c];
      }
    }
    return flags.clean();
  });
}

// ---- Nearest neighbours -----------------------------------------------------

// The points of a KD tree of scikit-learn, those of each leaf side by side and
// in columns.
class Points {
 public:
  Points(const py::array& data, const py::array& order, const py::array& starts, const py::array& ends, const py::array& leaf,
         const py::array& bounds) {
    const double* const from = solid<double>(data, 2);
    const i64* const place = solid<i64>(order, 1);
    const i64 *const start = solid<i64>(starts, 1), *const end = solid<i64>(ends, 1), *const last = solid<i64>(leaf, 1);
    const double* const box = solid<double>(bounds, 3);
    n_ = data.shape(0), m_ = data.shape(1), nodes_ = starts.shape(0);
    require(n_ > 0 && m_ > 0 && order.shape(0) == n_ && ends.shape(0) == nodes_ && leaf.shape(0) == nodes_ && nodes_ > 0);
    require(bounds.shape(0) == 2 && bounds.shape(1) == nodes_ && bounds.shape(2) == m_ && n_ < std::numeric_limits<i32>::max());
    py::gil_scoped_release free;
    first_.assign(static_cast<std::size_t>(nodes_), -1);
    size_.assign(static_cast<std::size_t>(nodes_), 0);
    boxes_.resize(static_cast<std::size_t>(2 * nodes_ * m_));
    places_.reserve(static_cast<std::size_t>(n_ + 4 * nodes_));
    // Only nodes that can be reached count.
    std::vector<i64> open{0};
    i64 seen = 0;
    while (!open.empty()) {
      const i64 k = open.back();
      open.pop_back();
      require(k < nodes_);
      for (i64 j = 0; j < m_; ++j) {
        boxes_[static_cast<std::size_t>(2 * k * m_ + j)] = box[k * m_ + j];
        boxes_[static_cast<std::size_t>((2 * k + 1) * m_ + j)] = box[(nodes_ + k) * m_ + j];
      }
      if (!last[k]) {
        open.push_back(2 * k + 2);
        open.push_back(2 * k + 1);
        continue;
      }
      const i64 count = end[k] - start[k], room = (count + 3) / 4 * 4;
      require(start[k] >= 0 && count >= 0 && end[k] <= n_);
      first_[static_cast<std::size_t>(k)] = static_cast<i64>(places_.size());
      size_[static_cast<std::size_t>(k)] = count;
      const std::size_t at = values_.size();
      // What fills a leaf up is nowhere near.
      values_.resize(at + static_cast<std::size_t>(room * m_), std::numeric_limits<double>::infinity());
      for (i64 i = 0; i < count; ++i) {
        const i64 p = place[start[k] + i];
        require(p >= 0 && p < n_);
        places_.push_back(static_cast<i32>(p));
        for (i64 j = 0; j < m_; ++j) values_[at + static_cast<std::size_t>(j * room + i)] = from[p * m_ + j];
      }
      places_.resize(places_.size() + static_cast<std::size_t>(room - count));
      most_ = std::max(most_, room);
      seen += count;
    }
    require(seen == n_);
  }

  // The `count` nearest points of each row. Returns the rows where equal
  // distances leave the answer open, or None after more than a few of them.
  // With `y`, `labels` gets the most frequent y among them, the least of these.
  py::object nearest(const py::array& x, i64 count, const std::optional<py::array>& places, const std::optional<py::array>& distances,
                     const std::optional<py::array>& y, const std::optional<py::array>& labels, int threads) const {
    const Table<double> from(x);
    const i64 n = from.n;
    require(x.ndim() == 2 && from.m == m_ && count >= 1 && count <= n_ && count <= 256 && y.has_value() == labels.has_value());
    i64* const near = places ? writable<i64>(*places, 2) : nullptr;
    double* const far = distances ? writable<double>(*distances, 2) : nullptr;
    const i64* const kinds = y ? solid<i64>(*y, 1) : nullptr;
    i64* const names = labels ? writable<i64>(*labels, 1) : nullptr;
    require(!places || (places->shape(0) == n && places->shape(1) == count));
    require(!distances || (distances->shape(0) == n && distances->shape(1) == count));
    require(!y || (y->shape(0) == n_ && labels->shape(0) == n));
    std::vector<std::vector<i64>> parts(static_cast<std::size_t>(std::max(1, threads)));
    std::atomic<i64> doubts{0};
    const bool ordered = near || far;
    bool fine;
    {
      py::gil_scoped_release free;
      fine = share(n, 16, threads, [&](i64 lo, i64 hi) {
        double* const apart = scratch<double>(0, most_ + 2 * (count + 1));
        Best best{apart + most_, scratch<i32>(1, count + 1), count};
        std::vector<Open> open;
        const Rows<double> source(from, 1, true);
        for (i64 i = lo; i < hi; ++i) {
          const double* const q = source.at(i, 1);
          if (!loops().d.ordinary(q, m_, kFinite)) return false;
          search(q, best, apart, open);
          bool doubtful = !(best.next > best.at[count - 1] * kWide) || !(best.at[count - 1] < std::numeric_limits<double>::infinity());
          if (ordered)
            for (i64 k = 1; k < count; ++k) doubtful |= best.at[k] == best.at[k - 1];
          if (doubtful) {
            parts[static_cast<std::size_t>(slot())].push_back(i);
            if (++doubts > n / 8 + 16) return false;
            continue;
          }
          for (i64 k = 0; k < count; ++k) {
            if (near) near[i * count + k] = best.place[k];
            if (far) far[i * count + k] = std::sqrt(best.at[k]);
          }
          if (names) names[i] = frequent(best.place, count, kinds);
        }
        return true;
      });
    }
    if (!fine) return py::none();
    std::vector<i64> all;
    for (const auto& part : parts) all.insert(all.end(), part.begin(), part.end());
    return py::array_t<i64>(static_cast<py::ssize_t>(all.size()), all.data());
  }

 private:
  // Rounding moves a distance by less than this: closer ones count as equal.
  static constexpr double kWide = 1 + 1e-12;

  struct Best {  // in ascending order
    double* at;
    i32* place;
    i64 count;
    double next = 0;  // the least of those left out
  };
  struct Open {
    i64 node;
    double least;
  };

  double least(i64 node, const double* q) const {
    const double *const low = boxes_.data() + 2 * node * m_, *const high = low + m_;
    double sum = 0;
    for (i64 j = 0; j < m_; ++j) {
      const double a = low[j] - q[j], b = q[j] - high[j];
      const double d = std::max(std::max(a, b), 0.0);
      sum += d * d;
    }
    return sum;
  }

  void search(const double* q, Best& best, double* apart, std::vector<Open>& open) const {
    const i64 count = best.count;
    const double infinity = std::numeric_limits<double>::infinity();
    std::fill_n(best.at, count, infinity);
    best.next = infinity;
    double limit = infinity;
    open.clear();
    open.push_back({0, 0.0});
    while (!open.empty()) {
      auto [node, bound] = open.back();
      open.pop_back();
      if (bound > limit) continue;
      while (first_[static_cast<std::size_t>(node)] < 0) {
        const double a = least(2 * node + 1, q), b = least(2 * node + 2, q);
        const bool left = a <= b;
        const double other = left ? b : a;
        if (other <= limit) open.push_back({2 * node + (left ? 2 : 1), other});
        node = 2 * node + (left ? 1 : 2);
        bound = left ? a : b;
        if (bound > limit) break;
      }
      if (bound > limit) continue;
      const i64 first = first_[static_cast<std::size_t>(node)], size = size_[static_cast<std::size_t>(node)];
      loops().apart(q, values_.data() + first * m_, (size + 3) / 4 * 4, size, m_, apart);
      for (i64 i = 0; i < size; ++i) {
        const double d = apart[i];
        if (!(d <= limit)) continue;
        if (d >= best.at[count - 1]) {
          best.next = std::min(best.next, d);
          continue;
        }
        best.next = std::min(best.next, best.at[count - 1]);
        i64 k = count - 1;
        for (; k > 0 && best.at[k - 1] > d; --k) best.at[k] = best.at[k - 1], best.place[k] = best.place[k - 1];
        best.at[k] = d;
        best.place[k] = places_[static_cast<std::size_t>(first + i)];
        limit = best.at[count - 1] * kWide;
      }
    }
  }

  static i64 frequent(const i32* places, i64 count, const i64* kinds) {
    i64 found = 0, most = 0;
    for (i64 k = 0; k < count; ++k) {
      const i64 kind = kinds[places[k]];
      i64 times = 0;
      for (i64 l = 0; l < count; ++l) times += kinds[places[l]] == kind;
      if (times > most || (times == most && kind < found)) most = times, found = kind;
    }
    return found;
  }

  i64 n_, m_, nodes_, most_ = 0;
  std::vector<double> values_, boxes_;  // the lower bounds of a node, then the upper ones
  std::vector<i32> places_;
  std::vector<i64> first_, size_;  // of the points of a leaf; -1 for other nodes
};

}  // namespace

void add_models(py::module_& m) {
  py::class_<Forest>(m, "Forest")
      .def(py::init<i64, const py::list&, const std::vector<i64>&, bool, int>())
      .def("predict", &Forest::predict)
      .def("labels", &Forest::labels)
      .def("scores", &Forest::scores)
      .def("medians", &Forest::medians);
  m.def("likelihoods", &likelihoods);
  py::class_<Points>(m, "Points")
      .def(py::init<const py::array&, const py::array&, const py::array&, const py::array&, const py::array&, const py::array&>())
      .def("nearest", &Points::nearest);
}

}  // namespace turbosk
