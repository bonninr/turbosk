// Categories: their codes, how often they occur, and means of a target by category.
#include <atomic>

#include "common.h"

namespace turbosk {
namespace {

template <class T>
auto codes_of() {
  if constexpr (std::is_same_v<T, float>) return loops().codes_f;
  else if constexpr (std::is_same_v<T, double>) return loops().codes_d;
  else if constexpr (std::is_same_v<T, i32>) return loops().codes_i;
  else return loops().codes_l;
}

// The columns of a table, kTile rows at a time.
template <class T>
class Columns {
 public:
  explicit Columns(const Table<T>& x) : x_(x), solid_(x.row == 1 || x.n < 2), copy_(solid_ ? nullptr : scratch<T>(3, kTile * x.m)) {}
  void look(i64 at, i64 n) {
    at_ = at;
    if (!solid_) turn(x_, at, n, copy_);
  }
  const T* operator[](i64 j) const { return solid_ ? x_.data + j * x_.column + at_ : copy_ + j * kTile; }

 private:
  const Table<T>& x_;
  bool solid_;
  T* copy_;
  i64 at_ = 0;
};

class Encoder {
 public:
  // The sorted categories of each column.
  explicit Encoder(const std::vector<py::array>& columns) {
    for (const py::array& column : columns) {
      by_number(column, [&](auto type) {
        using T = decltype(type);
        add(solid<T>(column, 1), column.shape(0));
      });
      kept_.push_back(column);
    }
  }

  // Codes of x, a row of `tables` per column that starts with the value for an
  // unknown one: out[i, j] = tables[j, code + 1], with out in Fortran order.
  // Returns 0, 1 where something was unknown, 3 where that was infinite.
  int values(const py::array& x, const py::array& tables, const py::array& out, const std::optional<py::array>& known, int threads) const {
    if (holds<i64>(tables)) return values_as<i64>(x, tables, out, known, threads);
    if (holds<u8>(tables)) return values_as<u8>(x, tables, out, known, threads);
    return values_as<double>(x, tables, out, known, threads);
  }

  // The same with 32-bit places, row by row.
  int places(const py::array& x, const py::array& tables, const py::array& out, int threads) const {
    return by_number(x, [&](auto type) {
      using T = decltype(type);
      const Table<T> from(x);
      const i32* const table = solid<i32>(tables, 2);
      i32* const to = writable<i32>(out, 1);
      const i64 m = from.m, leap = std::max<i64>(1, tables.shape(1));
      const auto& own = check<T>(from, leap);
      require(out.shape(0) == from.n * m && tables.shape(0) == m);
      py::gil_scoped_release free;
      const bool stream = past_caches(static_cast<std::size_t>(from.n * m) * (sizeof(T) + sizeof(i32)));
      std::atomic<int> state{0};
      share(from.n, kTile, threads, [&](i64 lo, i64 hi) {
        Out<i32> writer(to + lo * m, static_cast<std::size_t>(kTile * m), stream);
        Columns<T> columns(from);
        i32* const codes = scratch<i32>(0, kTile * m);
        for (i64 at = lo; at < hi; at += kTile) {
          const i64 size = std::min(kTile, hi - at);
          columns.look(at, size);
          for (i64 j = 0; j < m; ++j) {
            i32* const mine = codes + j * kTile;
            if (!codes_of<T>()(columns[j], size, own[static_cast<std::size_t>(j)], mine)) state |= unknown(columns[j], size, mine);
            const i32* const value = table + j * leap + 1;
            for (i64 i = 0; i < size; ++i) mine[i] = value[mine[i]];
          }
          turn(codes, kTile, m, size, writer.take(), m);
          writer.give(static_cast<std::size_t>(size * m));
        }
        writer.close();
        return true;
      });
      return state.load();
    });
  }

  // How often each category occurs in y, in z, and in both at the same place.
  int agreement(const py::array& y, const py::array& z, const py::array& out, int threads) const {
    return by_number(y, [&](auto type) {
      using T = decltype(type);
      const Table<T> a(y), b(z);
      i64* const to = writable<i64>(out, 2);
      const auto& own = check<T>(a, 0)[0];
      const i64 count = own.count + 1;
      require(a.n == b.n && y.ndim() == 1 && z.ndim() == 1 && out.shape(0) == 3 && out.shape(1) == own.count && own.nan < 0);
      py::gil_scoped_release free;
      // One count for each pair where there are few, else one for each side.
      const bool pairs = count <= 64;
      const i64 size = pairs ? 2 * count * count : 3 * count;
      std::vector<std::vector<i64>> parts(static_cast<std::size_t>(std::max(1, threads)));
      share(a.n, kTile, threads, [&](i64 lo, i64 hi) {
        std::vector<i64>& found = parts[static_cast<std::size_t>(slot())];
        found.resize(static_cast<std::size_t>(size));
        Columns<T> left(a);
        T* const copy = b.row == 1 ? nullptr : scratch<T>(2, kTile);
        alignas(64) i32 first[kTile], second[kTile];
        for (i64 at = lo; at < hi; at += kTile) {
          const i64 some = std::min(kTile, hi - at);
          left.look(at, some);
          const T* right = b.data + at * b.row;
          if (copy) {
            for (i64 i = 0; i < some; ++i) copy[i] = right[i * b.row];
            right = copy;
          }
          codes_of<T>()(left[0], some, own, first);
          codes_of<T>()(right, some, own, second);
          if (pairs) {
            // In turns to two tables: the same pair twice in a row does not wait for itself.
            i64* const table = found.data();
            const i32 width = static_cast<i32>(count);
            for (i64 i = 0; i < some; ++i) first[i] = (first[i] + 1) * width + second[i] + 1;
            i64 i = 0;
            for (; i + 2 <= some; i += 2) {
              ++table[first[i]];
              ++table[count * count + first[i + 1]];
            }
            for (; i < some; ++i) ++table[first[i]];
            continue;
          }
          for (i64 i = 0; i < some; ++i) {
            const i64 k = first[i] + 1, l = second[i] + 1;
            ++found[static_cast<std::size_t>(k)];
            ++found[static_cast<std::size_t>(count + l)];
            found[static_cast<std::size_t>(2 * count + k)] += k == l;
          }
        }
        return true;
      });
      std::vector<i64> all(static_cast<std::size_t>(3 * count));
      for (const auto& found : parts) {
        if (found.empty()) continue;
        for (i64 k = 0; k < size; ++k) {
          const i64 more = found[static_cast<std::size_t>(k)];
          if (!pairs) {
            all[static_cast<std::size_t>(k)] += more;
          } else {
            const i64 first = k % (count * count) / count, second = k % count;
            all[static_cast<std::size_t>(first)] += more;
            all[static_cast<std::size_t>(count + second)] += more;
            if (first == second) all[static_cast<std::size_t>(2 * count + first)] += more;
          }
        }
      }
      for (int part = 0; part < 3; ++part) std::copy_n(all.begin() + part * count + 1, own.count, to + part * own.count);
      return all[0] || all[static_cast<std::size_t>(count)] ? 1 : 0;
    });
  }

 private:
  template <class T>
  std::vector<Categories<T>>& list() {
    if constexpr (std::is_same_v<T, float>) return f_;
    else if constexpr (std::is_same_v<T, double>) return d_;
    else if constexpr (std::is_same_v<T, i32>) return i_;
    else return l_;
  }

  template <class T>
  const std::vector<Categories<T>>& check(const Table<T>& x, i64 leap) const {
    const auto& own = const_cast<Encoder*>(this)->list<T>();
    require(static_cast<i64>(own.size()) == x.m);
    for (const auto& c : own) require(leap == 0 || leap >= c.count + 1 + (c.nan >= 0));
    return own;
  }

  template <class T>
  void add(const T* values, i64 count) {
    require(count < std::numeric_limits<i32>::max());
    Categories<T> c{values, count, -1, nullptr, 0, false};
    if (count && values[count - 1] != values[count - 1]) c.nan = static_cast<i32>(--c.count);
    for (i64 k = 1; k < c.count; ++k) require(values[k - 1] < values[k]);
    // Whole numbers close to each other have a table.
    const double width = c.count ? static_cast<double>(values[c.count - 1]) - static_cast<double>(values[0]) : -1;
    if (width >= 0 && width <= 1 << 16) {
      bool whole = std::fabs(static_cast<double>(values[0])) < 1e6;
      for (i64 k = 0; k < c.count && whole; ++k) whole = values[k] == static_cast<T>(static_cast<i64>(values[k]));
      if (whole) {
        c.span = static_cast<i64>(width);
        c.dense = c.span + 1 == c.count;
        if (!c.dense) {
          auto table = std::make_unique<i32[]>(static_cast<std::size_t>(c.span + 1));
          for (i64 k = 0; k < c.count; ++k) table[static_cast<i64>(values[k] - values[0])] = static_cast<i32>(k);
          c.table = table.get();
          tables_.push_back(std::move(table));
        }
      }
    }
    list<T>().push_back(c);
  }

  template <class T>
  static int unknown(const T* x, i64 n, const i32* codes) {
    i32 least = 0;
    for (i64 i = 0; i < n; ++i) least = std::min(least, codes[i]);
    if (least == 0) return 0;
    if constexpr (std::is_floating_point_v<T>)
      for (i64 i = 0; i < n; ++i)
        if (std::isinf(x[i])) return 3;
    return 1;
  }

  template <class V>
  int values_as(const py::array& x, const py::array& tables, const py::array& out, const std::optional<py::array>& known,
                int threads) const {
    return by_number(x, [&](auto type) {
      using T = decltype(type);
      const Table<T> from(x);
      const V* const table = solid<V>(tables, 2);
      const i64 m = from.m, leap = std::max<i64>(1, tables.shape(1));
      const auto& own = check<T>(from, leap);
      const Table<V> to(out);
      require(to.n == from.n && to.m == m && tables.shape(0) == m && (to.row == 1 || to.n < 2) && out.writeable());
      V* const start = const_cast<V*>(to.data);
      bool* mask = nullptr;
      i64 mask_step = 0;
      if (known) {
        const Table<bool> flags(*known);
        require(flags.n == from.n && flags.m == m && (flags.row == 1 || flags.n < 2) && known->writeable());
        mask = const_cast<bool*>(flags.data);
        mask_step = flags.column;
      }
      py::gil_scoped_release free;
      const bool stream = past_caches(static_cast<std::size_t>(from.n * m) * (sizeof(T) + sizeof(V)));
      std::atomic<int> state{0};
      share(from.n, kTile, threads, [&](i64 lo, i64 hi) {
        std::vector<Out<V>> writers(static_cast<std::size_t>(m));
        const i64 room = static_cast<i64>(Out<V>::size(kTile));
        char* const rooms = stream ? scratch<char>(1, m * room) : nullptr;
        for (i64 j = 0; j < m; ++j) writers[j].open(start + j * to.column + lo, kTile, stream, rooms + (stream ? j * room : 0));
        Columns<T> columns(from);
        alignas(64) i32 codes[kTile];
        for (i64 at = lo; at < hi; at += kTile) {
          const i64 size = std::min(kTile, hi - at);
          columns.look(at, size);
          for (i64 j = 0; j < m; ++j) {
            if (!codes_of<T>()(columns[j], size, own[static_cast<std::size_t>(j)], codes)) state |= unknown(columns[j], size, codes);
            const V* const mine = table + j * leap + 1;
            V* const place = writers[j].take();
            for (i64 i = 0; i < size; ++i) place[i] = mine[codes[i]];
            writers[j].give(static_cast<std::size_t>(size));
            if (mask)
              for (i64 i = 0; i < size; ++i) mask[j * mask_step + at + i] = codes[i] >= 0;
          }
        }
        for (auto& writer : writers) writer.close();
        return true;
      });
      return state.load();
    });
  }

  std::vector<Categories<float>> f_;
  std::vector<Categories<double>> d_;
  std::vector<Categories<i32>> i_;
  std::vector<Categories<i64>> l_;
  std::vector<std::unique_ptr<i32[]>> tables_;
  std::vector<py::array> kept_;
};

// Places of fixed-width text among the categories.
class Words {
 public:
  explicit Words(const py::array& words) : kept_(words) {
    read(words, text_, step_, width_);
    const i64 count = words.shape(0);
    require(count < 1 << 30);
    u64 size = 16;
    while (size < 4 * static_cast<u64>(count)) size *= 2;
    slots_.assign(size, 0);
    for (i64 k = 0; k < count; ++k) {
      u64 at = hash(text_ + k * step_, width_) & (size - 1);
      while (slots_[at]) {
        require(!equal(text_ + k * step_, width_, text_ + (slots_[at] - 1) * step_, width_));
        at = (at + 1) & (size - 1);
      }
      slots_[at] = static_cast<i32>(k + 1);
    }
  }

  // The codes of some of the words of a column; -1 stands for the unknown.
  // Returns whether there are none of these.
  bool codes(const char* text, i64 step, i64 width, i64 n, i64* to) const {
    const u64 mask = slots_.size() - 1;
    i64 least = 0;
    for (i64 i = 0; i < n; ++i) {
      const char* const word = text + i * step;
      u64 at = hash(word, width) & mask;
      while (slots_[at] && !equal(word, width, text_ + (slots_[at] - 1) * step_, width_)) at = (at + 1) & mask;
      to[i] = static_cast<i64>(slots_[at]) - 1;
      least = std::min(least, to[i]);
    }
    return least == 0;
  }

 private:
  static void read(const py::array& a, const char*& text, i64& step, i64& width) {
    require(a.ndim() == 1);
    require(a.dtype().kind() == 'U' && a.dtype().byteorder() == '=');
    text = static_cast<const char*>(a.data());
    step = a.strides(0);
    width = a.itemsize();
  }

  static u64 word(const char* text, i64 left) {
    u64 w = 0;
    std::memcpy(&w, text, left < 8 ? 4 : 8);
    return w;
  }

  // Zeros at the end belong to the width, not to the text.
  static u64 hash(const char* text, i64 width) {
    u64 h = 0x9E3779B97F4A7C15ull, sum = 0;
    for (i64 k = 0; k < width; k += 8) {
      const u64 w = word(text + k, width - k);
      sum += (w ^ (w >> 29)) * h;
      h += 0x3C79AC492BA7B654ull;  // stays odd
    }
    sum ^= sum >> 32;
    return (sum * 0xD6E8FEB86659FD93ull) >> 24;
  }

  static bool equal(const char* a, i64 width, const char* b, i64 other) {
    if (width == other) {
      u64 differ = 0;
      for (i64 k = 0; k < width; k += 8) differ |= word(a + k, width - k) ^ word(b + k, width - k);
      return differ == 0;
    }
    for (i64 k = 0; k < std::max(width, other); k += 4) {
      u32 x = 0, y = 0;
      if (k < width) std::memcpy(&x, a + k, 4);
      if (k < other) std::memcpy(&y, b + k, 4);
      if (x != y) return false;
    }
    return true;
  }

  py::array kept_;
  const char* text_;
  i64 step_, width_;
  std::vector<i32> slots_;
};

// The codes of a table of fixed-width text, a column of `out` after the other.
// Returns whether all words are known.
bool text_codes(const std::vector<const Words*>& tables, const py::array& x, const py::array& out, int threads) {
  require(x.dtype().kind() == 'U' && x.dtype().byteorder() == '=' && x.ndim() == 2);
  const i64 n = x.shape(0), m = x.shape(1), row = x.strides(0), column = x.strides(1), width = x.itemsize();
  const Table<i64> to(out);
  require(static_cast<i64>(tables.size()) == m && to.n == n && to.m == m && (to.row == 1 || n < 2) && out.writeable());
  const char* const text = static_cast<const char*>(x.data());
  i64* const first = const_cast<i64*>(to.data);
  py::gil_scoped_release free;
  std::atomic<bool> all{true};
  share(n, kTile, threads, [&](i64 lo, i64 hi) {
    bool known = true;
    for (i64 at = lo; at < hi; at += kTile)
      for (i64 j = 0; j < m; ++j)
        known &= tables[static_cast<std::size_t>(j)]->codes(text + at * row + j * column, row, width, std::min(kTile, hi - at), first + j * to.column + at);
    if (!known) all = false;
    return true;
  });
  return all;
}

// ---- Different values -------------------------------------------------------

// The different values of a column and how often they occur.
class Counter {
 public:
  static constexpr i64 kFirst = -1024, kWindow = 4096, kSlots = 1024;

  // Whole numbers from kFirst on, by their distance from it; -1 for others.
  void add(const i32* places, i64 n) {
    i32 low = low_, high = high_;
    for (i64 i = 0; i < n; ++i) {
      low = std::min(low, places[i]);
      high = std::max(high, places[i]);
      ++window_[places[i] + 1];
    }
    low_ = low, high_ = high;
  }

  // One of the others. False for a value that needs care: NaN with a payload.
  template <class T>
  bool add(T v) {
    u64 key = 0;
    std::memcpy(&key, &v, sizeof v);
    if constexpr (std::is_floating_point_v<T>) {
      if (v != v) {
        const T plain = std::numeric_limits<T>::quiet_NaN();
        if (std::memcmp(&v, &plain, sizeof v) != 0) return false;
        ++missing_;
        return true;
      }
    }
    return add_key(key, 1);
  }

  bool add(const Counter& other) {
    for (i64 k = other.low_ + 1; k <= other.high_ + 1; ++k) window_[k] += other.window_[k];
    low_ = std::min(low_, other.low_), high_ = std::max(high_, other.high_);
    missing_ += other.missing_;
    for (i64 k = 0; k < static_cast<i64>(other.keys_.size()); ++k)
      if (other.counts_[k] && !add_key(other.keys_[k], other.counts_[k])) return false;
    return true;
  }

  template <class T>
  std::pair<std::vector<T>, std::vector<i64>> result() const {
    std::vector<std::pair<T, i64>> all;
    for (i64 k = std::max<i64>(0, low_); k <= high_; ++k)
      if (window_[k + 1]) all.emplace_back(static_cast<T>(k + kFirst), window_[k + 1]);
    if (used_) {
      for (i64 k = 0; k < kSlots; ++k)
        if (counts_[k]) {
          T value;
          std::memcpy(&value, &keys_[k], sizeof value);
          all.emplace_back(value, counts_[k]);
        }
      std::sort(all.begin(), all.end());
    }
    if (missing_) {
      if constexpr (std::is_floating_point_v<T>) all.emplace_back(std::numeric_limits<T>::quiet_NaN(), missing_);
    }
    std::pair<std::vector<T>, std::vector<i64>> found;
    for (const auto& [value, count] : all) found.first.push_back(value), found.second.push_back(count);
    return found;
  }

 private:
  // False if there are many.
  bool add_key(u64 key, i64 count) {
    if (keys_.empty()) keys_.resize(kSlots), counts_.resize(kSlots);
    u64 at = (key * 0x9E3779B97F4A7C15ull) >> 54;
    while (counts_[at] && keys_[at] != key) at = (at + 1) % kSlots;
    if (!counts_[at]) {
      keys_[at] = key;
      ++used_;
    }
    counts_[at] += count;
    return used_ <= kSlots / 2;
  }

  i64 window_[kWindow + 1] = {};  // the first for others
  i32 low_ = kWindow, high_ = -1;
  i64 missing_ = 0, used_ = 0;
  std::vector<u64> keys_;
  std::vector<i64> counts_;
};

// As a list of pairs, a value per column. None where a column has many
// different ones, or some that need care: infinite, NaN with a payload, zeros
// with a sign.
py::object count_values(const py::array& x, int threads) {
  return by_number(x, [&](auto type) -> py::object {
    using T = decltype(type);
    const Table<T> from(x);
    const i64 m = from.m;
    std::vector<std::pair<std::vector<T>, std::vector<i64>>> found(static_cast<std::size_t>(m));
    bool fits;
    {
      py::gil_scoped_release free;
      const T first = static_cast<T>(Counter::kFirst);
      const Categories<T> window{&first, Counter::kWindow, -1, nullptr, Counter::kWindow - 1, true};
      std::vector<std::vector<Counter>> parts(static_cast<std::size_t>(std::max(1, threads)));
      fits = share(from.n, kTile, threads, [&](i64 lo, i64 hi) {
        std::vector<Counter>& counters = parts[static_cast<std::size_t>(slot())];
        if (counters.empty()) counters.resize(static_cast<std::size_t>(m));
        Columns<T> columns(from);
        alignas(64) i32 places[kTile];
        for (i64 at = lo; at < hi; at += kTile) {
          const i64 size = std::min(kTile, hi - at);
          columns.look(at, size);
          for (i64 j = 0; j < m; ++j) {
            const T* const own = columns[j];
            Counter& counter = counters[static_cast<std::size_t>(j)];
            if constexpr (std::is_floating_point_v<T>) {
              T least = T{0}, most = T{0};
              i64 missing = 0;
              if (!float_loops<T>().limits(own, size, least, most, missing)) return false;
            }
            const bool all = codes_of<T>()(own, size, window, places);
            counter.add(places, size);
            if (all) continue;
            for (i64 i = 0; i < size; ++i)
              if (places[i] < 0 && !counter.add(own[i])) return false;
          }
        }
        return true;
      });
      fits = fits && share(m, 1, threads, [&](i64 lo, i64 hi) {
        for (i64 j = lo; j < hi; ++j) {
          Counter* whole = nullptr;
          for (auto& counters : parts) {
            if (counters.empty()) continue;
            Counter& part = counters[static_cast<std::size_t>(j)];
            if (!whole) whole = &part;
            else if (!whole->add(part)) return false;
          }
          found[static_cast<std::size_t>(j)] = whole->result<T>();
        }
        return true;
      });
    }
    if (!fits) return py::none();
    py::list columns;
    for (const auto& [values, counts] : found)
      columns.append(py::make_tuple(py::array_t<T>(static_cast<py::ssize_t>(values.size()), values.data()),
                                    py::array_t<i64>(static_cast<py::ssize_t>(counts.size()), counts.data())));
    return columns;
  });
}

// ---- Means of a target ------------------------------------------------------

constexpr int kUnknown = 255;  // among codes of one byte

// The mean of `count` rows, drawn towards that of all as the variances say.
double drawn_to(double mean, double variance, i64 count, double own, double squares) {
  const double known = variance * static_cast<double>(count);
  const double rest = squares / static_cast<double>(count);
  const double part = known / (known + rest);
  const double near = part * own, far = (1 - part) * mean;
  return part != part ? mean : near + far;
}

// The mean of y for each code of each column, drawn towards the mean of all: by
// `smooth` rows of it, or, below 0, as far as the variances say. The sums go
// from row to row, one after the other.
py::list target_means(const py::array& codes, const py::array& y, const std::vector<i64>& counts, double smooth, double mean,
                      double variance, const std::optional<py::array>& rows, int threads) {
  return by_number(y, [&](auto type) {
    using T = decltype(type);
    const Table<u8> from(codes);
    const Table<T> target(y);
    const i64* const chosen = rows ? solid<i64>(*rows, 1) : nullptr;
    const i64 n = rows ? rows->shape(0) : from.n, m = from.m;
    require(codes.ndim() == 2 && (from.row == 1 || from.n < 2) && y.ndim() == 1 && target.n == n && static_cast<i64>(counts.size()) == m);
    if (chosen)
      for (i64 i = 0; i < n; ++i) require(chosen[i] >= 0 && chosen[i] < from.n);
    py::list found;
    std::vector<double*> to;
    for (const i64 count : counts) {
      require(count > 0 && count < kUnknown);
      py::array_t<double> one(static_cast<py::ssize_t>(count));
      to.push_back(one.mutable_data());
      found.append(one);
    }
    py::gil_scoped_release free;
    share(m, 1, threads, [&](i64 lo, i64 hi) {
      for (i64 j = lo; j < hi; ++j) {
        const u8* const own = from.data + j * from.column;
        const i64 count = counts[static_cast<std::size_t>(j)];
        double* const out = to[static_cast<std::size_t>(j)];
        const auto each = [&](auto&& f) {
          if (chosen) {
            for (i64 i = 0; i < n; ++i) f(own[chosen[i]], static_cast<double>(target.data[i * target.row]));
          } else {
            for (i64 i = 0; i < n; ++i) f(own[i], static_cast<double>(target.data[i * target.row]));
          }
        };
        double sums[256];  // with room for the unknown
        if (smooth >= 0) {
          double weights[256];
          std::fill_n(sums, 256, smooth * mean);
          std::fill_n(weights, 256, smooth);
          each([&](u8 c, double v) { sums[c] += v, weights[c] += 1.0; });
          for (i64 c = 0; c < count; ++c) out[c] = weights[c] == 0 ? mean : sums[c] / weights[c];
          continue;
        }
        i64 seen[256] = {};
        double squares[256] = {};
        std::fill_n(sums, 256, 0.0);
        each([&](u8 c, double v) { ++seen[c], sums[c] += v; });
        for (int c = 0; c < 256; ++c) sums[c] /= static_cast<double>(seen[c]);
        each([&](u8 c, double v) {
          const double d = v - sums[c];
          const double square = d * d;
          squares[c] += square;
        });
        for (i64 c = 0; c < count; ++c) {
          out[c] = drawn_to(mean, variance, seen[c], sums[c], squares[c]);
        }
      }
      return true;
    });
    return found;
  });
}

// The means as above for each fold, from the rows of all other folds, in one go
// for up to eight of them. As a table with a line of 256 for each fold and
// column, where codes without a category have the mean of the y used.
py::array_t<double> fold_means(const py::array& codes, const py::array& folds, i64 count, const py::array& y,
                               const std::vector<i64>& categories, double smooth, int threads) {
  const Table<u8> from(codes);
  const u8* const fold = solid<u8>(folds, 1);
  const double* const target = solid<double>(y, 1);
  const i64 n = from.n, m = from.m;
  require(codes.ndim() == 2 && (from.row == 1 || n < 2) && folds.shape(0) == n && y.shape(0) == n && count >= 2 && count <= 8);
  require(static_cast<i64>(categories.size()) == m);
  for (const i64 c : categories) require(c > 0 && c < kUnknown);
  i64 rows[8] = {};
  for (i64 i = 0; i < n; ++i) {
    require(fold[i] < count);
    ++rows[fold[i]];
  }
  for (i64 f = 0; f < count; ++f) require(rows[f] < n);
  py::array_t<double> tables({count, m, i64{256}});
  double* const to = tables.mutable_data();
  double means[8] = {}, variances[8] = {};
  const bool plain = smooth >= 0;
  bool signs = false;
  {
    py::gil_scoped_release free;
    share(count, 1, threads, [&](i64 lo, i64 hi) {
      double* const some = scratch<double>(0, n + 1);
      for (i64 f = lo; f < hi; ++f) {
        i64 used = 0;
        for (i64 i = 0; i < n; ++i) some[used] = target[i], used += fold[i] != f;
        const auto value = [some](i64 i) { return some[i]; };
        // numpy starts from a zero: a sum of nothing but negative zeros loses its sign.
        means[f] = (0.0 + sum_in_pairs(0, used, value)) / static_cast<double>(used);
        variances[f] = spread_around(means[f], used, value);
      }
      return true;
    });
    // smooth + 1 + 1 ..., which is not smooth + n to the last bit.
    std::vector<double> weights;
    if (plain) {
      weights.resize(static_cast<std::size_t>(n + 1));
      weights[0] = smooth;
      for (std::size_t k = 1; k < weights.size(); ++k) weights[k] = weights[k - 1] + 1.0;
      for (i64 f = 0; f < count; ++f) signs |= smooth * means[f] == 0 && std::signbit(smooth * means[f]);
    }
    if (!signs) {
      share(m, 1, threads, [&](i64 lo, i64 hi) {
        double* const sums = scratch<double>(0, 256 * 8);
        double* const squares = scratch<double>(1, 256 * 8);
        for (i64 j = lo; j < hi; ++j) {
          const u8* const own = from.data + j * from.column;
          for (int c = 0; c < 256; ++c)
            for (int f = 0; f < 8; ++f) sums[8 * c + f] = plain ? smooth * means[f] : 0.0;
          loops().fold_sums(own, fold, target, n, sums);
          i64 seen[256][8] = {};
          for (i64 i = 0; i < n; ++i) ++seen[own[i]][fold[i]];
          for (auto& line : seen) {
            i64 all = 0;
            for (const i64 k : line) all += k;
            for (i64& k : line) k = all - k;
          }
          if (!plain) {
            for (int c = 0; c < 256; ++c)
              for (int f = 0; f < 8; ++f) sums[8 * c + f] /= static_cast<double>(seen[c][f]);
            std::fill_n(squares, 256 * 8, 0.0);
            loops().fold_squares(own, fold, target, n, sums, squares);
          }
          for (i64 f = 0; f < count; ++f) {
            double* const out = to + (f * m + j) * 256;
            std::fill_n(out, 256, means[f]);
            for (i64 c = 0; c < categories[static_cast<std::size_t>(j)]; ++c) {
              const i64 here = seen[c][f];
              if (plain) {
                const double weight = weights[static_cast<std::size_t>(here)];
                if (weight != 0) out[c] = sums[8 * c + f] / weight;
              } else {
                out[c] = drawn_to(means[f], variances[f], here, sums[8 * c + f], squares[8 * c + f]);
              }
            }
          }
        }
        return true;
      });
    }
  }
  require(!signs);
  return tables;
}

// out[i, j] = tables[folds[i], j, codes[i, j]], both in Fortran order.
void fold_values(const py::array& codes, const py::array& folds, const py::array& tables, const py::array& out, int threads) {
  const Table<u8> from(codes);
  const u8* const fold = solid<u8>(folds, 1);
  const double* const table = solid<double>(tables, 3);
  const Table<double> to(out);
  const i64 n = from.n, m = from.m, leap = tables.shape(2), block = m * leap;
  require(codes.ndim() == 2 && folds.shape(0) == n && tables.shape(1) == m && tables.shape(0) <= 256 && leap == 256);
  require(to.n == n && to.m == m && (from.row == 1 || n < 2) && (to.row == 1 || n < 2) && out.writeable());
  for (i64 i = 0; i < n; ++i) require(fold[i] < tables.shape(0));
  double* const start = const_cast<double*>(to.data);
  py::gil_scoped_release free;
  const bool stream = past_caches(static_cast<std::size_t>(n * m) * 9);
  share(n, kTile, threads, [&](i64 lo, i64 hi) {
    for (i64 j = 0; j < m; ++j) {
      Out<double> writer(start + j * to.column + lo, 512, stream);
      const u8* const own = from.data + j * from.column;
      const double* const mine = table + j * leap;
      for (i64 at = lo; at < hi; at += 512) {
        const i64 size = std::min<i64>(512, hi - at);
        double* const place = writer.take();
        for (i64 i = 0; i < size; ++i) place[i] = mine[fold[at + i] * block + own[at + i]];
        writer.give(static_cast<std::size_t>(size));
      }
      writer.close();
    }
    return true;
  });
}

}  // namespace

void add_categories(py::module_& m) {
  py::class_<Encoder>(m, "Encoder")
      .def(py::init<const std::vector<py::array>&>())
      .def("values", &Encoder::values)
      .def("places", &Encoder::places)
      .def("agreement", &Encoder::agreement);
  py::class_<Words>(m, "Words").def(py::init<const py::array&>());
  m.def("text_codes", &text_codes);
  m.def("count_values", &count_values);
  m.def("target_means", &target_means);
  m.def("fold_means", &fold_means);
  m.def("fold_values", &fold_values);
}

}  // namespace turbosk
