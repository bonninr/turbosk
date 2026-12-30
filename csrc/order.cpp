// What needs values in order: quantiles for a fit, areas under curves, spreads.
#include "common.h"

namespace turbosk {
namespace {

// ---- Quantiles --------------------------------------------------------------

template <class T>
struct Kept {  // a list that grows without a look at what it held
  std::unique_ptr<T[]> items;
  i64 size = 0, room = 0;
  T* end(i64 more) {
    if (size + more > room) {
      const i64 wider = std::max<i64>(2 * room, size + more + 1024);
      auto next = std::make_unique_for_overwrite<T[]>(static_cast<std::size_t>(wider));
      std::copy_n(items.get(), size, next.get());
      items = std::move(next);
      room = wider;
    }
    return items.get() + size;
  }
};

// What a thread knows of a column, and of all of them. Outside of windows_of,
// where a compiler for Windows on ARM fails.
template <class T>
struct Column {
  T least = std::numeric_limits<T>::infinity(), most = -std::numeric_limits<T>::infinity();
  i64 missing = 0;
};

template <class T>
struct Part {
  std::vector<Column<T>> columns;
  std::vector<Kept<T>> kept;
  std::vector<i64> below;
};

constexpr i64 kAround = 6;  // ranks that are found around each quantile

// For each column: how many values it has without NaN, the least and the
// largest, and for each fraction the values at some ranks around it. A sample
// says between which values to look. None where it was wrong, or where values
// need care: infinite, and zeros with a sign, which have no order among zeros.
template <class T>
py::object windows_of(const Table<T>& x, const std::vector<double>& fractions, int threads) {
  const i64 n = x.n, m = x.m, count = static_cast<i64>(fractions.size());
  py::array_t<i64> counts(m), ranks({m, count, kAround});
  py::array_t<T> least(m), most(m), values({m, count, kAround});
  i64 *const counted = counts.mutable_data(), *const rank = ranks.mutable_data();
  T *const low = least.mutable_data(), *const high = most.mutable_data(), *const value = values.mutable_data();
  bool fine;
  {
    py::gil_scoped_release free;
    constexpr T infinity = std::numeric_limits<T>::infinity();
    const i64 size = std::min(n, std::clamp<i64>(n / 32, 1024, 4096));
    std::vector<T> from(static_cast<std::size_t>(m * count)), to(from.size());
    const auto sample = std::make_unique_for_overwrite<T[]>(static_cast<std::size_t>(size * m));
    share(size, 64, threads, [&](i64 lo, i64 hi) {
      for (i64 k = lo; k < hi; ++k) {
        // One row out of each stretch, in no regular order.
        const u64 mixed = (static_cast<u64>(k) + 1) * 0x9E3779B97F4A7C15ull;
        const i64 first = n * k / size, width = n * (k + 1) / size - first;
        const T* const row = x.data + (first + static_cast<i64>((mixed >> 33) % static_cast<u64>(width))) * x.row;
        for (i64 j = 0; j < m; ++j) sample[static_cast<std::size_t>(j * size + k)] = row[j * x.column];
      }
      return true;
    });
    fine = share(m, 1, threads, [&](i64 lo, i64 hi) {
      for (i64 j = lo; j < hi; ++j) {
        T* const some = sample.get() + j * size;
        T* const end = std::remove_if(some, some + size, [](T v) { return v != v; });
        const i64 valid = end - some;
        T* sorted = some;  // up to here everything is in its place
        const auto at = [&](i64 rank) {
          if (some + rank >= sorted) {
            std::nth_element(sorted, some + rank, end);
            sorted = some + rank + 1;
          }
          return some[rank];
        };
        std::vector<std::pair<i64, T*>> wanted;
        for (i64 q = 0; q < count; ++q) {
          const double f = fractions[static_cast<std::size_t>(q)], all = static_cast<double>(valid);
          const double middle = f * (all - 1), margin = 5 * std::sqrt(all * f * (1 - f)) + 5;
          const i64 a = static_cast<i64>(std::floor(middle - margin)), b = static_cast<i64>(std::ceil(middle + margin));
          from[static_cast<std::size_t>(j * count + q)] = -infinity;
          to[static_cast<std::size_t>(j * count + q)] = infinity;
          if (a >= 0) wanted.emplace_back(a, &from[static_cast<std::size_t>(j * count + q)]);
          if (b < valid) wanted.emplace_back(b, &to[static_cast<std::size_t>(j * count + q)]);
        }
        std::sort(wanted.begin(), wanted.end());
        for (const auto& [rank, place] : wanted) *place = at(rank);
      }
      return true;
    });

    std::vector<Part<T>> parts(static_cast<std::size_t>(std::max(1, threads)));
    fine = fine && share(n, kTile, threads, [&](i64 lo, i64 hi) {
      Part<T>& part = parts[static_cast<std::size_t>(slot())];
      if (part.columns.empty()) {
        part.columns.resize(static_cast<std::size_t>(m));
        part.kept.resize(static_cast<std::size_t>(m));
        part.below.resize(static_cast<std::size_t>(m * count));
      }
      T* const tile = scratch<T>(0, kTile * m);
      for (i64 at = lo; at < hi; at += kTile) {
        const i64 rows = std::min(kTile, hi - at);
        turn(x, at, rows, tile);
        for (i64 j = 0; j < m; ++j) {
          const T* const own = tile + j * kTile;
          Column<T>& column = part.columns[static_cast<std::size_t>(j)];
          if (!float_loops<T>().limits(own, rows, column.least, column.most, column.missing)) return false;
          Kept<T>& kept = part.kept[static_cast<std::size_t>(j)];
          kept.size += float_loops<T>().collect(own, rows, count, from.data() + j * count, to.data() + j * count, kept.end(kTile + 8),
                                                part.below.data() + j * count);
        }
      }
      return true;
    });

    if (fine) {
      for (i64 j = 0; j < m; ++j) {
        Column<T> all;
        for (const Part<T>& part : parts) {
          if (part.columns.empty()) continue;
          const Column<T>& one = part.columns[static_cast<std::size_t>(j)];
          all = {std::min(all.least, one.least), std::max(all.most, one.most), all.missing + one.missing};
        }
        counted[j] = n - all.missing, low[j] = all.least, high[j] = all.most;
      }
      fine = share(m * count, 1, threads, [&](i64 lo, i64 hi) {
        for (i64 k = lo; k < hi; ++k) {
          const i64 j = k / count, valid = counted[j];
          i64 below = 0, room = 0;
          for (const Part<T>& part : parts) {
            if (part.columns.empty()) continue;
            below += part.below[static_cast<std::size_t>(k)];
            room += part.kept[static_cast<std::size_t>(j)].size;
          }
          if (valid == 0) return false;
          // Out of the values around any of the fractions, those around this one.
          T* const all = scratch<T>(1, room + 8);
          T* end = all;
          i64 other = 0;
          for (const Part<T>& part : parts) {
            if (part.columns.empty()) continue;
            const Kept<T>& kept = part.kept[static_cast<std::size_t>(j)];
            end += float_loops<T>().collect(kept.items.get(), kept.size, 1, &from[static_cast<std::size_t>(k)], &to[static_cast<std::size_t>(k)], end, &other);
          }
          const i64 middle = static_cast<i64>(fractions[static_cast<std::size_t>(k % count)] * static_cast<double>(valid - 1));
          const auto place = [&](i64 r) { return std::clamp<i64>(middle + r - kAround / 2 + 1, 0, valid - 1); };
          const i64 first = place(0) - below, last = place(kAround - 1) - below;
          if (first < 0 || last >= end - all) return false;  // an unlucky sample
          std::nth_element(all, all + first, end);
          std::partial_sort(all + first, all + last + 1, end);
          for (i64 r = 0; r < kAround; ++r) {
            rank[k * kAround + r] = place(r);
            value[k * kAround + r] = all[place(r) - below];
          }
        }
        return true;
      });
    }
  }
  if (!fine) return py::none();
  return py::make_tuple(counts, least, most, ranks, values);
}

py::object windows(const py::array& x, const std::vector<double>& fractions, int threads) {
  return by_float(x, [&](auto type) -> py::object {
    const Table<decltype(type)> from(x);
    require(x.ndim() == 2 && from.n > 0 && from.m > 0 && !fractions.empty());
    for (const double f : fractions) require(f >= 0 && f <= 1);
    return windows_of(from, fractions, threads);
  });
}

// The rows `chosen`, or all, as columns to sort. False for values that need
// care, as above.
bool lines(const py::array& x, const std::optional<py::array>& chosen, const py::array& out, int threads) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const Table<T> from(x), to(out);
    const i64* const rows = chosen ? solid<i64>(*chosen, 1) : nullptr;
    const i64 n = rows ? chosen->shape(0) : from.n, m = from.m;
    require(to.n == n && to.m == m && (to.row == 1 || n < 2) && out.writeable());
    if (rows)
      for (i64 i = 0; i < n; ++i) require(rows[i] >= 0 && rows[i] < from.n);
    T* const start = const_cast<T*>(to.data);
    py::gil_scoped_release free;
    const bool stream = past_caches(static_cast<std::size_t>(n * m) * 2 * sizeof(T));
    return share(n, kTile, threads, [&](i64 lo, i64 hi) {
      std::vector<Out<T>> writers(static_cast<std::size_t>(m));
      for (i64 j = 0; j < m; ++j) writers[j].open(start + j * to.column + lo, kTile, stream);
      T* const tile = scratch<T>(0, kTile * m);
      for (i64 at = lo; at < hi; at += kTile) {
        const i64 size = std::min(kTile, hi - at);
        if (rows) {
          for (i64 i = 0; i < size; ++i) {
            const T* const row = from.data + rows[at + i] * from.row;
            for (i64 j = 0; j < m; ++j) tile[j * kTile + i] = row[j * from.column];
          }
        } else {
          turn(from, at, size, tile);
        }
        for (i64 j = 0; j < m; ++j) {
          T least = T{0}, most = T{0};
          i64 missing = 0;
          if (!float_loops<T>().limits(tile + j * kTile, size, least, most, missing)) return false;
          std::copy_n(tile + j * kTile, size, writers[j].take());
          writers[j].give(static_cast<std::size_t>(size));
        }
      }
      for (auto& writer : writers) writer.close();
      return true;
    });
  });
}

// Sorts numbers without NaN or zeros with a sign, digit by digit.
void sort_numbers(double* x, double* spare, i64 n) {
  constexpr int kBits = 11, kDigits = 6;
  constexpr u64 kSize = u64{1} << kBits;
  const auto key = [](double v) {
    u64 b;
    std::memcpy(&b, &v, sizeof b);
    return b ^ (static_cast<u64>(static_cast<i64>(b) >> 63) | u64{1} << 63);
  };
  std::vector<u32> counts(static_cast<std::size_t>(kDigits * kSize));
  for (i64 i = 0; i < n; ++i) {
    const u64 k = key(x[i]);
    for (int d = 0; d < kDigits; ++d) ++counts[static_cast<std::size_t>(d) * kSize + (k >> d * kBits & (kSize - 1))];
  }
  double *from = x, *to = spare;
  for (int d = 0; d < kDigits; ++d) {
    u32* const places = counts.data() + static_cast<std::size_t>(d) * kSize;
    if (places[key(from[0]) >> d * kBits & (kSize - 1)] == n) continue;  // all have this digit
    u32 at = 0;
    for (u64 k = 0; k < kSize; ++k) at += std::exchange(places[k], at);
    for (i64 i = 0; i < n; ++i) to[places[key(from[i]) >> d * kBits & (kSize - 1)]++] = from[i];
    std::swap(from, to);
  }
  if (from != x) std::copy_n(from, n, x);
}

// Of each column of the rows `chosen`, the values at the places `low` of their
// order, or, where `between`, the middle to the next one. None for values that
// need care, NaN among them.
py::object drawn_quantiles(const py::array& x, const py::array& chosen, const py::array& low, const py::array& between, int threads) {
  const Table<double> from(x);
  const i64 *const rows = solid<i64>(chosen, 1), *const places = solid<i64>(low, 1);
  const bool* const middle = solid<bool>(between, 1);
  const i64 n = chosen.shape(0), m = from.m, count = low.shape(0);
  require(x.ndim() == 2 && n > 0 && n < (i64{1} << 31) && between.shape(0) == count);
  for (i64 i = 0; i < n; ++i) require(rows[i] >= 0 && rows[i] < from.n);
  for (i64 k = 0; k < count; ++k) require(places[k] >= 0 && places[k] < n);
  py::array_t<double> out({m, count});
  double* const to = out.mutable_data();
  bool fine;
  {
    py::gil_scoped_release free;
    const auto lines = std::make_unique_for_overwrite<double[]>(static_cast<std::size_t>(n * m));
    share(n, 64, threads, [&](i64 lo, i64 hi) {
      for (i64 i = lo; i < hi; ++i) {
        const double* const row = from.data + rows[i] * from.row;
        for (i64 j = 0; j < m; ++j) lines[static_cast<std::size_t>(j * n + i)] = row[j * from.column];
      }
      return true;
    });
    fine = share(m, 1, threads, [&](i64 lo, i64 hi) {
      for (i64 j = lo; j < hi; ++j) {
        double* const line = lines.get() + j * n;
        double least = line[0], most = line[0];
        i64 missing = 0;
        if (!loops().d.limits(line, n, least, most, missing) || missing) return false;
        sort_numbers(line, scratch<double>(0, n), n);
        for (i64 k = 0; k < count; ++k) {
          const double value = line[places[k]], next = line[std::min(places[k] + 1, n - 1)];
          to[j * count + k] = middle[k] ? next - (next - value) * 0.5 : value;
        }
      }
      return true;
    });
  }
  if (!fine) return py::none();
  return out;
}

// ---- Areas under ROC curves -------------------------------------------------

struct Point {
  double wrong, right;  // so many above a threshold
  bool operator!=(const Point& other) const { return wrong != other.wrong || right != other.right; }
};

// The part of a curve that some thresholds next to each other make.
struct Stretch {
  std::vector<Point> points;  // corners, and the last point whether it is one or not
  Point first, last;          // the first and the last step
};

// `yes` and `no`: the ascending scores of either class; `at`: the numbers above them.
void walk_down(const double* no, const double* no_end, const double* yes, const double* yes_end, Point at, bool begins, Stretch& out) {
  bool any = false;
  out.points.clear();
  while (no != no_end || yes != yes_end) {
    const double score = no == no_end ? yes_end[-1] : yes == yes_end ? no_end[-1] : std::max(no_end[-1], yes_end[-1]);
    Point step{0, 0};
    while (no != no_end && no_end[-1] == score) --no_end, ++step.wrong;
    while (yes != yes_end && yes_end[-1] == score) --yes_end, ++step.right;
    if (!any) {
      out.first = step;
      any = true;
    } else if (step != out.last || (begins && out.points.empty())) {
      out.points.push_back(at);  // here the curve turns, or it is the very first point
    }
    at = {at.wrong + step.wrong, at.right + step.right};
    out.last = step;
  }
  if (any) out.points.push_back(at);
}

// The area for each column of scores, where y has ones and zeros, as
// scikit-learn finds it: without the points on straight lines, the terms in
// the order of numpy. None if a column has one class only.
template <class Y>
py::object areas_of(const Table<Y>& y, const Table<double>& scores, int threads) {
  const i64 n = scores.n, m = scores.m;
  py::array_t<double> areas(m);
  double* const area = areas.mutable_data();
  bool fine;
  {
    py::gil_scoped_release free;
    // First into buckets of close scores, small enough to sort in a cache.
    const i64 buckets = std::clamp<i64>(n / 1024, 1, 255), sample = std::min(n, 16 * buckets);
    const i64 chunk = kTile * 64, chunks = (n + chunk - 1) / chunk;
    std::vector<Steps> steps(static_cast<std::size_t>(m));
    fine = share(m, 1, threads, [&](i64 lo, i64 hi) {
      double* const some = scratch<double>(0, sample + buckets);
      double* const bounds = some + sample;
      for (i64 j = lo; j < hi; ++j) {
        for (i64 k = 0; k < sample; ++k) some[k] = scores.data[n * k / sample * scores.row + j * scores.column];
        std::sort(some, some + sample);
        for (i64 b = 0; b < buckets; ++b) bounds[b] = some[sample * b / buckets];
        if (!steps[static_cast<std::size_t>(j)].set(bounds, 1, buckets)) return false;
      }
      return true;
    });
    // Sides: 0 for zeros, 1 for ones.
    const i64 kinds = 2 * buckets;
    std::vector<i64> places(static_cast<std::size_t>(chunks * m * kinds));
    std::unique_ptr<u32[]> kind;
    std::unique_ptr<double[]> sorted;
    if (fine) {
      kind = std::make_unique_for_overwrite<u32[]>(static_cast<std::size_t>(n * m));
      sorted = std::make_unique_for_overwrite<double[]>(static_cast<std::size_t>(n * m));
    }
    const auto by_tiles = [&](auto&& f) {
      return share(chunks, 1, threads, [&](i64 lo, i64 hi) {
        double* const tile = scratch<double>(0, kTile * m);
        for (i64 c = lo; c < hi; ++c)
          for (i64 at = c * chunk; at < std::min(n, (c + 1) * chunk); at += kTile) {
            const i64 size = std::min(kTile, n - at);
            turn(scores, at, size, tile);
            for (i64 j = 0; j < m; ++j)
              if (!f(at, size, j, tile + j * kTile, places.data() + (c * m + j) * kinds, kind.get() + j * n + at)) return false;
          }
        return true;
      });
    };
    fine = fine && by_tiles([&](i64 at, i64 size, i64 j, double* own, i64* numbers, u32* mine) {
      if (!loops().d.ordinary(own, size, kFinite)) return false;
      const Ladder& ladder = steps[static_cast<std::size_t>(j)].ladder;
      for (i64 i = 0; i < size; ++i) own[i] = own[i] < ladder.at[0] ? ladder.at[0] : own[i];
      alignas(64) i32 found[kTile];
      loops().climb(own, size, ladder, found);
      const Y* const side = y.data + at * y.row + j * y.column;
      bool known = true;
      for (i64 i = 0; i < size; ++i) {
        const Y s = side[i * y.row];
        known &= s == Y{0} || s == Y{1};
        mine[i] = 2 * static_cast<u32>(found[i]) + (s == Y{1});
        ++numbers[mine[i]];
      }
      return known;
    });
    std::vector<i64> starts(static_cast<std::size_t>(m * (kinds + 1)));
    if (fine) {
      for (i64 j = 0; j < m; ++j) {
        i64 at = 0;
        for (i64 k = 0; k < kinds; ++k) {
          starts[static_cast<std::size_t>(j * (kinds + 1) + k)] = at;
          for (i64 c = 0; c < chunks; ++c) {
            i64& place = places[static_cast<std::size_t>((c * m + j) * kinds + k)];
            const i64 here = place;
            place = at;
            at += here;
          }
        }
        starts[static_cast<std::size_t>(j * (kinds + 1) + kinds)] = at;
      }
      by_tiles([&](i64, i64 size, i64 j, const double* own, i64* numbers, const u32* mine) {
        double* const to = sorted.get() + j * n;
        for (i64 i = 0; i < size; ++i) to[numbers[mine[i]]++] = own[i];
        return true;
      });
      std::vector<Point> totals(static_cast<std::size_t>(m)), above(static_cast<std::size_t>(m * buckets));
      std::vector<Stretch> stretches(static_cast<std::size_t>(m * buckets));
      for (i64 j = 0; j < m && fine; ++j) {
        const i64* const start = starts.data() + j * (kinds + 1);
        Point at{0, 0};
        for (i64 b = buckets - 1; b >= 0; --b) {
          above[static_cast<std::size_t>(j * buckets + b)] = at;
          at.wrong += static_cast<double>(start[2 * b + 1] - start[2 * b]);
          at.right += static_cast<double>(start[2 * b + 2] - start[2 * b + 1]);
        }
        totals[static_cast<std::size_t>(j)] = at;
        fine = at.wrong > 0 && at.right > 0;
      }
      fine = fine && share(m * buckets, 1, threads, [&](i64 lo, i64 hi) {
        for (i64 k = lo; k < hi; ++k) {
          const i64 j = k / buckets, b = k % buckets;
          const i64* const start = starts.data() + j * (kinds + 1) + 2 * b;
          double* const own = sorted.get() + j * n;
          std::sort(own + start[0], own + start[1]);
          std::sort(own + start[1], own + start[2]);
          const Point at = above[static_cast<std::size_t>(k)];
          walk_down(own + start[0], own + start[1], own + start[1], own + start[2], at, at.wrong + at.right == 0,
                    stretches[static_cast<std::size_t>(k)]);
        }
        return true;
      });
      fine = fine && share(m, 1, threads, [&](i64 lo, i64 hi) {
        std::vector<Point> curve;
        for (i64 j = lo; j < hi; ++j) {
          curve.assign(1, {0, 0});
          Stretch* before = nullptr;
          for (i64 b = buckets - 1; b >= 0; --b) {
            Stretch& next = stretches[static_cast<std::size_t>(j * buckets + b)];
            if (next.points.empty()) continue;
            // Whether the curve turns between the two; its very first point stays.
            if (before && !(before->last != next.first) && curve.size() > 2) curve.pop_back();
            curve.insert(curve.end(), next.points.begin(), next.points.end());
            before = &next;
          }
          const Point total = totals[static_cast<std::size_t>(j)];
          for (Point& p : curve) p = {p.wrong / total.wrong, p.right / total.right};
          area[j] = 0.0 + sum_in_pairs(0, static_cast<i64>(curve.size()) - 1, [&](i64 i) {
            const Point &a = curve[static_cast<std::size_t>(i)], &b = curve[static_cast<std::size_t>(i + 1)];
            return (b.wrong - a.wrong) * (b.right + a.right) / 2.0;
          });
        }
        return true;
      });
    }
  }
  if (!fine) return py::none();
  return areas;
}

py::object areas(const py::array& y, const py::array& scores, int threads) {
  const Table<double> from(scores);
  require(y.ndim() == 2 && scores.ndim() == 2 && y.shape(0) == from.n && y.shape(1) == from.m && from.n > 1 && from.m > 0);
  if (holds<i64>(y)) return areas_of(Table<i64>(y), from, threads);
  return areas_of(Table<i32>(y), from, threads);
}

}  // namespace

void add_order(py::module_& m) {
  m.def("windows", &windows);
  m.def("lines", &lines);
  m.def("drawn_quantiles", &drawn_quantiles);
  m.def("areas", &areas);
}

}  // namespace turbosk
