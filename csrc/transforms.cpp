// Values one by one, products, splines, bins, quantiles and powers.
#include "common.h"

namespace turbosk {
namespace {

template <class T>
std::size_t bytes_of(i64 items) {
  return static_cast<std::size_t>(items) * sizeof(T);
}

// Loops that do little with each value wait for main memory, where more threads
// than cores get in each other's way.
int few(int threads) { return std::min(threads, cores()); }

template <class T>
void add_first(const T* found, const i32* first, i32* out, i64 n) {
  for (i64 i = 0; i < n; ++i) out[i] = static_cast<i32>(found[i]) + first[i];
}

bool each(int kind, const py::array& x, const py::array& a, const py::array& b, const py::array& out, int check, int threads) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const Table<T> from(x);
    const T *first = solid<T>(a, 1), *second = solid<T>(b, 1);
    const i64 n = from.n, m = from.m;
    const Table<T> target = result<T>(out, n, m);
    T* const to = const_cast<T*>(target.data);
    require(x.ndim() == 2 && a.shape(0) == m && b.shape(0) == m);
    const bool upright = by_columns(from, target);
    py::gil_scoped_release free;
    constexpr i64 kMost = 512;
    if (upright) {
      const bool stream = past_caches(2 * bytes_of<T>(n * m));
      return share(n * m, kMost, few(threads), [&](i64 lo, i64 hi) {
        Out<T> writer(to + lo, kMost, stream);
        T* const as = scratch<T>(0, 2 * kMost);
        const Flags flags(kWarned);
        i64 last = -1;
        const bool fine = down(lo, hi, n, kMost, [&](i64 j, i64 i, i64 size, i64) {
          if (std::exchange(last, j) != j) std::fill_n(as, kMost, first[j]), std::fill_n(as + kMost, kMost, second[j]);
          const T* const some = from.data + j * from.column + i;
          if (!float_loops<T>().each(static_cast<Each>(kind), some, as, as + kMost, writer.take(), size, check)) return false;
          writer.give(static_cast<std::size_t>(size));
          return true;
        });
        writer.close();
        return fine && flags.clean();
      });
    }
    // Several rows at once, so that short rows fill the registers too.
    const i64 rows = std::max<i64>(1, kMost / m), tile = rows * m;
    std::vector<T> as(static_cast<std::size_t>(tile)), bs(static_cast<std::size_t>(tile));
    for (i64 i = 0; i < tile; ++i) as[i] = first[i % m], bs[i] = second[i % m];
    const bool stream = past_caches(2 * bytes_of<T>(n * m));
    return share(n, rows, few(threads), [&](i64 lo, i64 hi) {
      Out<T> writer(to + lo * m, kMost, stream);
      const Flags flags(kWarned);
      const Rows<T> source(from, rows);
      for (i64 at = lo; at < hi; at += rows) {
        const i64 items = std::min(rows, hi - at) * m;
        const T* const some = source.at(at, std::min(rows, hi - at));
        for (i64 k = 0; k < items; k += kMost) {
          const i64 size = std::min(kMost, items - k);
          if (!float_loops<T>().each(static_cast<Each>(kind), some + k, as.data() + k, bs.data() + k, writer.take(), size, check))
            return false;
          writer.give(static_cast<std::size_t>(size));
        }
      }
      writer.close();
      return flags.clean();
    });
  });
}

// The sums of the squares of each row, with `lanes` numbers side by side.
void squares(const py::array& x, int lanes, const py::array& out) {
  by_float(x, [&](auto type) {
    using T = decltype(type);
    const T* const from = solid<T>(x, 2);
    T* const to = writable<T>(out, 1);
    require(out.shape(0) == x.shape(0) && (lanes == 2 || lanes == 4));
    float_loops<T>().squares(from, x.shape(0), x.shape(1), lanes, to);
  });
}

// Rows divided by their lengths.
bool normalize(const py::array& x, int lanes, const py::array& out, int threads) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const Table<T> from(x);
    T* const to = writable<T>(out, 2);
    const i64 n = from.n, m = from.m;
    require(x.ndim() == 2 && out.shape(0) == n && out.shape(1) == m && m > 0 && (lanes == 2 || lanes == 4));
    py::gil_scoped_release free;
    const i64 rows = std::max<i64>(1, 512 / m);
    const bool stream = past_caches(2 * bytes_of<T>(n * m));
    return share(n, rows, few(threads), [&](i64 lo, i64 hi) {
      Out<T> writer(to + lo * m, static_cast<std::size_t>(rows * m), stream);
      const Rows<T> source(from, rows);
      T* const norms = scratch<T>(0, rows);
      const Flags flags(kWarned);
      for (i64 at = lo; at < hi; at += rows) {
        const i64 size = std::min(rows, hi - at);
        const T* const some = source.at(at, size);
        float_loops<T>().squares(some, size, m, lanes, norms);
        for (i64 i = 0; i < size; ++i) {
          // Finite only if all of the row is.
          if (!(norms[i] <= std::numeric_limits<T>::max())) return false;
          const T norm = std::sqrt(norms[i]);
          norms[i] = norm < 10 * std::numeric_limits<T>::epsilon() ? T{1} : norm;
        }
        float_loops<T>().divide_rows(some, norms, writer.take(), size, m);
        writer.give(static_cast<std::size_t>(size * m));
      }
      writer.close();
      return flags.clean();
    });
  });
}

// Products of columns: `runs` has rows of (to, from, length, feature).
bool products(const py::array& x, const py::array& runs, bool bias, const py::array& out, int threads) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const Table<T> table(x);
    T* const to = writable<T>(out, 2);
    const i64* numbers = solid<i64>(runs, 2);
    const i64 n = x.shape(0), m = x.shape(1), width = out.shape(1), lead = bias ? 1 : 0;
    require(x.ndim() == 2 && out.shape(0) == n && runs.shape(1) == 4 && width >= m + lead);
    std::vector<Run> list(static_cast<std::size_t>(runs.shape(0)));
    for (Run& r : list) {
      r = {numbers[0], numbers[1], numbers[2], numbers[3]};
      numbers += 4;
      require(r.from >= 0 && r.length >= 0 && r.from + r.length <= r.to && r.to + r.length <= width && r.feature >= 0 && r.feature < m);
    }
    py::gil_scoped_release free;
    const i64 rows = std::max<i64>(1, 1024 / width);
    const bool stream = past_caches(bytes_of<T>(n * (m + width)));
    return share(n, rows, few(threads), [&](i64 lo, i64 hi) {
      Out<T> writer(to + lo * width, static_cast<std::size_t>(rows * width), stream);
      const Rows<T> source(table, rows, true);
      const Flags flags(kWarned);
      for (i64 at = lo; at < hi; at += rows) {
        T* row = writer.take();
        const i64 size = std::min(rows, hi - at);
        const T* from = source.at(at, size);
        for (i64 i = 0; i < size; ++i, from += source.step, row += width) {
          if (bias) row[0] = T{1};
          std::memcpy(row + lead, from, static_cast<std::size_t>(m) * sizeof(T));
          if (!float_loops<T>().products(from, row, m, list.data(), static_cast<i64>(list.size()))) return false;
        }
        writer.give(static_cast<std::size_t>(size * width));
      }
      writer.close();
      return flags.clean();
    });
  });
}

// `knots` has a row per column of x. Values outside of the inner knots give
// the row of `below` or `above`.
bool splines(const py::array& x, const py::array& knots, int degree, const py::array& below, const py::array& above,
             const py::array& out, int threads) {
  const Table<double> from(x);
  const double* const t = solid<double>(knots, 2);
  const double *low = solid<double>(below, 2), *high = solid<double>(above, 2);
  double* const to = writable<double>(out, 2);
  const i64 n = from.n, m = from.m, count = knots.shape(1), width = count - degree - 1;
  require(x.ndim() == 2 && degree >= 0 && degree <= kMostDegree && width > degree && knots.shape(0) == m && out.shape(0) == n);
  require(out.shape(1) == m * width && below.shape(0) == m && below.shape(1) == width && above.shape(0) == m && above.shape(1) == width);
  py::gil_scoped_release free;
  const bool stream = past_caches(bytes_of<double>(n * m * (width + 1)));
  return share(n, kTile, threads, [&](i64 lo, i64 hi) {
    // A block of the result is put together in the second cache.
    Out<double> writer(to + lo * m * width, static_cast<std::size_t>(kTile * m * width), stream);
    double* const columns = scratch<double>(0, kTile * m);
    double* const weight = scratch<double>(1, (kMostDegree + 1) * kTile);
    alignas(64) i32 places[kTile];
    const Flags flags(kWarned);
    for (i64 at = lo; at < hi; at += kTile) {
      const i64 size = std::min(kTile, hi - at);
      double* const block = writer.take();
      std::fill_n(block, size * m * width, 0.0);
      turn(from, at, size, columns);
      for (i64 j = 0; j < m; ++j) {
        double* const values = columns + j * kTile;
        std::fill(values + size, values + kTile, values[0]);
        if (!loops().basis(values, t + j * count, count, degree, weight, places)) return false;
        double* row = block + j * width;
        i64 i = 0;
        for (; i < size; i += 4) {
          // Four rows with their weights side by side.
          double square[4 * (kMostDegree + 1 + 3)];
          const int parts = degree + 1;
          for (int p = 0; p < parts; p += 4) loops().turn_8(reinterpret_cast<const u64*>(weight + p * kTile + i), kTile, reinterpret_cast<u64*>(square + p), kMostDegree + 4);
          for (i64 r = i; r < std::min(i + 4, size); ++r, row += m * width) {
            if (places[r] < 0) {
              std::copy_n((places[r] == -1 ? low : high) + j * width, width, row);
            } else {
              std::memcpy(row + places[r] - degree, square + (r - i) * (kMostDegree + 4), static_cast<std::size_t>(parts) * sizeof(double));
            }
          }
        }
      }
      writer.give(static_cast<std::size_t>(size * m * width));
    }
    writer.close();
    return flags.clean();
  });
}

// ---- Places among ascending numbers -----------------------------------------

// How many of the edges of its column each value of x reaches, as a number of
// the type of x, or, with `first`, as the place first[j] + number.
bool bins(const py::array& x, const std::vector<py::array>& edges, const std::optional<py::array>& first, const py::array& out,
          int threads) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const Table<T> from(x);
    const i64 n = from.n, m = from.m;
    require(x.ndim() == 2 && static_cast<i64>(edges.size()) == m && m > 0);
    std::vector<const T*> lists;
    std::vector<i64> counts;
    i64 most = 0;
    for (const py::array& e : edges) {
      lists.push_back(solid<T>(e, 1));
      counts.push_back(e.shape(0));
      most = std::max<i64>(most, e.shape(0));
    }
    const auto run = [&](auto* to, const i32* add, bool upright) {
      using V = std::remove_pointer_t<decltype(to)>;
      const bool stream = past_caches(bytes_of<T>(n * m) + bytes_of<V>(n * m));
      if (most <= 16 && upright) {
        std::vector<T> all(static_cast<std::size_t>(m * most * kTile), std::numeric_limits<T>::infinity());
        for (i64 j = 0; j < m; ++j)
          for (i64 e = 0; e < counts[j]; ++e) std::fill_n(all.begin() + (j * most + e) * kTile, kTile, lists[j][e]);
        return share(n * m, kTile, few(threads), [&](i64 lo, i64 hi) {
          Out<V> writer(to + lo, kTile, stream);
          alignas(64) T last[kTile], found[kTile];
          const bool fine = down(lo, hi, n, kTile, [&](i64 j, i64 i, i64 size, i64) {
            const T* some = from.data + j * from.column + i;
            if (size < kTile) {  // the edges are kTile apart
              std::copy_n(some, size, last);
              std::fill(last + size, last + kTile, T{0});
              some = last;
            }
            if (!float_loops<T>().bins(some, all.data() + j * most * kTile, most, found, kTile)) return false;
            V* const place = writer.take();
            for (i64 k = 0; k < size; ++k) place[k] = static_cast<V>(found[k]);
            writer.give(static_cast<std::size_t>(size));
            return true;
          });
          writer.close();
          return fine;
        });
      }
      if (most <= 16) {
        // Row after row, with the edges laid out in the same way.
        const i64 rows = std::max<i64>(1, 512 / m), tile = rows * m;
        std::vector<T> all(static_cast<std::size_t>(tile * most), std::numeric_limits<T>::infinity());
        std::vector<i32> more(static_cast<std::size_t>(tile));
        for (i64 i = 0; i < tile; ++i) {
          for (i64 e = 0; e < counts[i % m]; ++e) all[static_cast<std::size_t>(e * tile + i)] = lists[i % m][e];
          more[i] = add ? add[i % m] : 0;
        }
        return share(n, rows, few(threads), [&](i64 lo, i64 hi) {
          Out<V> writer(to + lo * m, static_cast<std::size_t>(tile), stream);
          const Rows<T> source(from, rows);
          T* const found = scratch<T>(0, 2 * tile);
          T* const last = found + tile;
          for (i64 at = lo; at < hi; at += rows) {
            const i64 size = std::min(rows, hi - at) * m;
            const T* some = source.at(at, std::min(rows, hi - at));
            if (size < tile) {  // the edges are `tile` apart
              std::copy_n(some, size, last);
              std::fill(last + size, last + tile, T{0});
              some = last;
            }
            V* const block = writer.take();
            if constexpr (std::is_same_v<V, T>) {
              T* const direct = size < tile ? found : block;
              if (!float_loops<T>().bins(some, all.data(), most, direct, tile)) return false;
              if (direct != block) std::copy_n(direct, size, block);
            } else {
              if (!float_loops<T>().bins(some, all.data(), most, found, tile)) return false;
              add_first(found, more.data(), block, size);
            }
            writer.give(static_cast<std::size_t>(size));
          }
          writer.close();
          return true;
        });
      }
      std::vector<Steps> steps(static_cast<std::size_t>(m));
      for (i64 j = 0; j < m; ++j) {
        const std::vector<double> list(lists[j], lists[j] + counts[j]);
        if (counts[j] && !steps[static_cast<std::size_t>(j)].set(list.data(), 1, counts[j])) return false;
      }
      if (upright) {
        return share(n * m, kTile, threads, [&](i64 lo, i64 hi) {
          Out<V> writer(to + lo, kTile, stream);
          alignas(64) double values[kTile];
          alignas(64) i32 found[kTile];
          const bool fine = down(lo, hi, n, kTile, [&](i64 j, i64 i, i64 size, i64) {
            const T* const own = from.data + j * from.column + i;
            if (!float_loops<T>().ordinary(own, size, kFinite)) return false;
            V* const place = writer.take();
            if (counts[j] == 0) std::fill_n(place, size, V{0});
            else {
              const Ladder& ladder = steps[static_cast<std::size_t>(j)].ladder;
              const double least = ladder.at[0];
              for (i64 k = 0; k < size; ++k) values[k] = own[k] < least ? least : static_cast<double>(own[k]);
              loops().climb(values, size, ladder, found);
              for (i64 k = 0; k < size; ++k) place[k] = static_cast<V>(own[k] < least ? 0 : found[k] + 1);
            }
            writer.give(static_cast<std::size_t>(size));
            return true;
          });
          writer.close();
          return fine;
        });
      }
      return share(n, kTile, threads, [&](i64 lo, i64 hi) {
        Out<V> writer(to + lo * m, static_cast<std::size_t>(kTile * m), stream);
        T* const columns = scratch<T>(0, kTile * m);
        alignas(64) double values[kTile];
        alignas(64) i32 found[kTile];
        for (i64 at = lo; at < hi; at += kTile) {
          const i64 size = std::min(kTile, hi - at);
          V* const block = writer.take();
          turn(from, at, size, columns);
          for (i64 j = 0; j < m; ++j) {
            const T* const own = columns + j * kTile;
            if (!float_loops<T>().ordinary(own, size, kFinite)) return false;
            const i32 more = add ? add[j] : 0;
            if (counts[j] == 0) {
              for (i64 i = 0; i < size; ++i) block[i * m + j] = static_cast<V>(more);
              continue;
            }
            const Ladder& ladder = steps[static_cast<std::size_t>(j)].ladder;
            const double least = ladder.at[0];
            for (i64 i = 0; i < size; ++i) values[i] = own[i] < least ? least : static_cast<double>(own[i]);
            loops().climb(values, size, ladder, found);
            for (i64 i = 0; i < size; ++i) block[i * m + j] = static_cast<V>((own[i] < least ? 0 : found[i] + 1) + more);
          }
          writer.give(static_cast<std::size_t>(size * m));
        }
        writer.close();
        return true;
      });
    };
    if (first) {
      const i32* const add = solid<i32>(*first, 1);
      i32* const to = writable<i32>(out, 1);
      require(first->shape(0) == m && out.shape(0) == n * m);
      py::gil_scoped_release free;
      return run(to, add, false);
    }
    const Table<T> target = result<T>(out, n, m);
    const bool upright = by_columns(from, target);
    py::gil_scoped_release free;
    return run(const_cast<T*>(target.data), nullptr, upright);
  });
}

// The place of each x between the quantiles of its column, from 0 to 1, or,
// with `inverse`, the value at that place.
bool quantiles(const py::array& x, const py::array& known, const py::array& references, bool inverse, const py::array& out, int threads) {
  const Table<double> from(x), marks(known);
  const double* const share_of = solid<double>(references, 1);
  const i64 n = from.n, m = from.m, count = marks.n;
  const Table<double> to = result<double>(out, n, m);
  require(x.ndim() == 2 && known.ndim() == 2 && marks.m == m && references.shape(0) == count && count >= 2);
  require(share_of[0] == 0.0 && share_of[count - 1] == 1.0);
  py::gil_scoped_release free;
  struct Column {
    Steps steps;
    std::vector<double> values, slopes, lowest;
  };
  std::vector<Column> all(static_cast<std::size_t>(m));
  const bool usable = share(m, 1, threads, [&](i64 lo, i64 hi) {
    for (i64 j = lo; j < hi; ++j) {
      Column& c = all[static_cast<std::size_t>(j)];
      const double* const own = marks.data + j * marks.column;
      if (!(inverse ? c.steps.set(share_of, 1, count) : c.steps.set(own, marks.row, count))) return false;
      c.values.resize(static_cast<std::size_t>(count + 1));
      for (i64 k = 0; k < count; ++k) {
        c.values[k] = inverse ? own[k * marks.row] : share_of[k];
        if (!(std::fabs(c.values[k]) <= std::numeric_limits<double>::max())) return false;
      }
      c.values[count] = c.values[count - 1];
      c.slopes.assign(static_cast<std::size_t>(count), 0.0);
      c.lowest.resize(static_cast<std::size_t>(count));
      const double* const at = c.steps.ladder.at;
      for (i64 k = 0; k < count; ++k) {
        c.lowest[k] = k && at[k] == at[k - 1] ? c.lowest[k - 1] : c.values[k];  // at the first of equal ones
        if (k + 1 == count || at[k + 1] == at[k]) continue;
        c.slopes[k] = (c.values[k + 1] - c.values[k]) / (at[k + 1] - at[k]);
        if (!(std::fabs(c.slopes[k]) <= std::numeric_limits<double>::max())) return false;
      }
    }
    return true;
  });
  if (!usable) return false;
  const bool stream = past_caches(2 * bytes_of<double>(n * m));
  return share(n, kTile, threads, [&](i64 lo, i64 hi) {
    Tiles<double> writer(to, lo, stream);
    double* const columns = scratch<double>(0, kTile * m);
    for (i64 at = lo; at < hi; at += kTile) {
      const i64 size = std::min(kTile, hi - at);
      turn(from, at, size, columns);
      for (i64 j = 0; j < m; ++j) {
        double* const own = columns + j * kTile;
        if (!loops().d.ordinary(own, size, kNoInfinity)) return false;
        const Column& c = all[static_cast<std::size_t>(j)];
        loops().interpolate(own, size, c.steps.ladder, c.values.data(), c.slopes.data(), c.lowest.data(), !inverse, own);
      }
      writer.give(columns, size);
    }
    writer.close();
    return true;
  });
}

// ---- The Yeo-Johnson transform ----------------------------------------------

// expm1(p * log1p(|x|)) / p with p = lambda from 0 on, and
// -expm1(p * log1p(|x|)) / p with p = 2 - lambda below.
void power_strip(const double* x, const double* logs, double lambda, const Function& expm1, double* out, i64 n) {
  double inner[kTile];
  const double other = 2 - lambda;
  for (i64 i = 0; i < n; ++i) inner[i] = (x[i] >= 0 ? lambda : other) * logs[i];
  expm1(inner, inner, n);
  for (i64 i = 0; i < n; ++i) out[i] = (x[i] >= 0 ? inner[i] : -inner[i]) / (x[i] >= 0 ? lambda : other);
}

// Of each column, without NaN: the sum, how many values, and with `spread` the
// sums of their distances from the mean and of the squares of these. All added
// up as numpy does, which puts 0 for NaN: row after row for two and more columns
// next to each other, in pairs where each column is in one piece. None where one
// of them is not finite.
py::object moments(const py::array& x, bool spread, int threads) {
  const Table<double> table(x);
  const double* const from = table.data;
  const i64 n = x.shape(0), m = x.shape(1);
  require(x.ndim() == 2 && n > 1 && m > 1 && (table.solid() || table.upright()));
  py::array_t<double> sums(m), counts(m), offs(m), squares(m);
  double *const sum = sums.mutable_data(), *const count = counts.mutable_data();
  double *const off = offs.mutable_data(), *const square = squares.mutable_data();
  bool fine;
  {
    py::gil_scoped_release free;
    const auto some = [&]<i64 kWide>(i64 j, std::integral_constant<i64, kWide>) {
      double s[kWide] = {}, c[kWide] = {}, d[kWide] = {}, q[kWide] = {}, middle[kWide];
      const double* row = from + j;
      for (i64 i = 0; i < n; ++i, row += m)
        for (i64 k = 0; k < kWide; ++k) {
          const bool there = row[k] == row[k];
          s[k] += there ? row[k] : 0.0;
          c[k] += there ? 1.0 : 0.0;
        }
      for (i64 k = 0; k < kWide; ++k) middle[k] = s[k] / c[k];
      row = from + j;
      for (i64 i = 0; i < n && spread; ++i, row += m)
        for (i64 k = 0; k < kWide; ++k) {
          const double far = row[k] == row[k] ? row[k] - middle[k] : 0.0;
          d[k] += far;
          q[k] += far * far;
        }
      bool known = true;
      for (i64 k = 0; k < kWide; ++k) {
        sum[j + k] = s[k], count[j + k] = c[k], off[j + k] = d[k], square[j + k] = q[k];
        known &= std::isfinite(s[k]) && std::isfinite(q[k]);
      }
      return known;
    };
    const auto alone = [&](i64 j) {
      const double* const own = from + j * table.column;
      i64 there = 0;
      for (i64 i = 0; i < n; ++i) there += own[i] == own[i];
      const auto value = [&](i64 i) { return own[i] == own[i] ? own[i] : 0.0; };
      sum[j] = 0.0 + (there == n ? sum_in_pairs(0, n, [&](i64 i) { return own[i]; }) : sum_in_pairs(0, n, value));
      count[j] = static_cast<double>(there);
      off[j] = square[j] = 0.0;
      if (spread) {
        const double middle = sum[j] / count[j];
        const auto far = [&](i64 i) { return own[i] == own[i] ? own[i] - middle : 0.0; };
        off[j] = 0.0 + sum_in_pairs(0, n, far);
        square[j] = 0.0 + sum_in_pairs(0, n, [&](i64 i) {
          const double d = far(i);
          return d * d;
        });
      }
      return std::isfinite(sum[j]) && std::isfinite(square[j]);
    };
    if (!table.solid()) {
      fine = share(m, 1, threads, [&](i64 lo, i64 hi) {
        for (; lo < hi; ++lo)
          if (!alone(lo)) return false;
        return true;
      });
    } else fine = share(m, 4, threads, [&](i64 lo, i64 hi) {
      for (; lo + 4 <= hi; lo += 4)
        if (!some(lo, std::integral_constant<i64, 4>{})) return false;
      for (; lo < hi; ++lo)
        if (!some(lo, std::integral_constant<i64, 1>{})) return false;
      return true;
    });
  }
  if (!fine) return py::none();
  return py::make_tuple(sums, counts, offs, squares);
}

// A column as a line, log1p(|x|) of it, and the sum of sign(x) * log1p(|x|) in
// the order of numpy. None unless the values are finite and of both signs.
py::object power_open(const py::array& x, const py::object& log1p) {
  const Table<double> from(x);
  const i64 n = from.n;
  require(x.ndim() == 1 && n > 0);
  const Function logarithm(log1p, 1);
  py::array_t<double> line(n), logs(n);
  double *const own = line.mutable_data(), *const known = logs.mutable_data(), total;
  {
    py::gil_scoped_release free;
    const Flags flags(kWarned);
    i64 below = 0;
    for (i64 i = 0; i < n; ++i) own[i] = from.data[i * from.row];
    for (i64 i = 0; i < n; ++i) known[i] = own[i] >= 0 ? own[i] : -own[i], below += own[i] < 0;  // zeros keep their sign
    if (below == 0 || below == n || !loops().d.ordinary(own, n, kFinite)) total = std::numeric_limits<double>::quiet_NaN();
    else {
      logarithm(known, known, n);
      total = 0.0 + sum_in_pairs(0, n, [=](i64 i) { return own[i] < 0 ? -known[i] : own[i] > 0 ? known[i] : 0.0; });
    }
    if (!flags.clean()) total = std::numeric_limits<double>::quiet_NaN();
  }
  if (total != total) return py::none();
  return py::make_tuple(line, logs, total);
}

bool power_line(const py::array& x, const py::array& logs, double lambda, const py::object& expm1, const py::array& out) {
  const double *from = solid<double>(x, 1), *known = solid<double>(logs, 1);
  double* const to = writable<double>(out, 1);
  const i64 n = x.shape(0);
  require(logs.shape(0) == n && out.shape(0) == n);
  const Function function(expm1, 1);
  py::gil_scoped_release free;
  const Flags flags(kWarned);
  for (i64 at = 0; at < n; at += kTile) power_strip(from + at, known + at, lambda, function, to + at, std::min(kTile, n - at));
  return flags.clean();
}

// Brent's search for the least f between two bounds, with the steps of
// scipy.optimize.fminbound to the last bit. NaN if scipy has to do it: where f
// is not finite or the search does not end.
template <class F>
double least_between(double low, double high, double tolerance, F&& f) {
  constexpr double kNone = std::numeric_limits<double>::quiet_NaN();
  const double part = 0.5 * (3.0 - std::sqrt(5.0)), small = std::sqrt(2.2e-16);
  struct Point {
    double x, f;
  };
  Point best{low + part * (high - low), 0.0};
  best.f = f(best.x);
  if (!std::isfinite(best.f)) return kNone;
  Point second = best, third = best;
  double step = 0.0, before = 0.0;
  for (int calls = 1; calls < 500; ++calls) {
    const double middle = 0.5 * (low + high), least = small * std::fabs(best.x) + tolerance / 3.0, twice = 2.0 * least;
    if (!(std::fabs(best.x - middle) > twice - 0.5 * (high - low))) return best.x;
    bool bent = false;
    if (std::fabs(before) > least) {  // to the lowest point of a parabola through all three
      const double r = (best.x - second.x) * (best.f - third.f), s = (best.x - third.x) * (best.f - second.f);
      double p = (best.x - third.x) * s - (best.x - second.x) * r, q = 2.0 * (s - r);
      if (q > 0.0) p = -p;
      q = std::fabs(q);
      const double older = std::exchange(before, step);
      bent = std::fabs(p) < std::fabs(0.5 * q * older) && p > q * (low - best.x) && p < q * (high - best.x);
      if (bent) {
        step = (p + 0.0) / q;
        const double x = best.x + step;
        if (x - low < twice || high - x < twice) step = middle - best.x < 0 ? -least : least;
      }
    }
    if (!bent) {  // or into the longer side
      before = best.x >= middle ? low - best.x : high - best.x;
      step = part * before;
    }
    const double far = std::max(std::fabs(step), least);
    Point next{best.x + (step < 0 ? -far : far), 0.0};
    next.f = f(next.x);
    if (!std::isfinite(next.f)) return kNone;
    if (next.f <= best.f) {
      (next.x >= best.x ? low : high) = best.x;
      third = std::exchange(second, std::exchange(best, next));
      continue;
    }
    (next.x < best.x ? low : high) = next.x;
    if (next.f <= second.f || second.x == best.x) third = std::exchange(second, next);
    else if (next.f <= third.f || third.x == best.x || third.x == second.x) third = next;
  }
  return kNone;
}

// The lambda between two bounds that scipy finds for a column with values of
// both signs. `total` is the sum of sign(x) * log1p(|x|). Or NaN: see above.
double power_search(const py::array& x, const py::array& logs, double total, double low, double high, double tolerance,
                    const py::object& expm1, const py::object& log) {
  const double *from = solid<double>(x, 1), *known = solid<double>(logs, 1);
  const i64 n = x.shape(0);
  require(n > 0 && logs.shape(0) == n && low < high && std::isfinite(high - low));
  const Function exponential(expm1, 1), logarithm(log, 1);
  py::gil_scoped_release free;
  const Flags flags(kWarned);
  double* const line = scratch<double>(1, n);
  const auto value = [line](i64 i) { return line[i]; };
  const double found = least_between(low, high, tolerance, [&](double lambda) {
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    if (!(std::fabs(lambda) >= kEps && std::fabs(lambda - 2) > kEps)) return std::numeric_limits<double>::quiet_NaN();
    for (i64 at = 0; at < n; at += kTile) power_strip(from + at, known + at, lambda, exponential, line + at, std::min(kTile, n - at));
    double spread = spread_around(sum_in_pairs(0, n, value) / static_cast<double>(n), n, value);
    if (!(spread >= std::numeric_limits<double>::min())) return std::numeric_limits<double>::quiet_NaN();
    logarithm(&spread, &spread, 1);
    return -(-static_cast<double>(n) / 2 * spread + (lambda - 1) * total);
  });
  return flags.clean() ? found : std::numeric_limits<double>::quiet_NaN();
}

// The transform of each column, then (y - center) / scale.
bool power(const py::array& x, const py::array& lambdas, const py::array& center, const py::array& scale, const py::object& log1p,
           const py::object& expm1, const py::array& out, int threads) {
  const Table<double> from(x);
  const double *lambda = solid<double>(lambdas, 1), *middle = solid<double>(center, 1), *width = solid<double>(scale, 1);
  const i64 n = from.n, m = from.m;
  const Table<double> to = result<double>(out, n, m);
  require(x.ndim() == 2 && lambdas.shape(0) == m && center.shape(0) == m && scale.shape(0) == m);
  const Function logarithm(log1p, 1), exponential(expm1, 1);
  py::gil_scoped_release free;
  const bool stream = past_caches(2 * bytes_of<double>(n * m));
  return share(n, kTile, threads, [&](i64 lo, i64 hi) {
    Tiles<double> writer(to, lo, stream);
    double* const columns = scratch<double>(0, kTile * m);
    double logs[kTile];
    const Flags flags(kWarned);
    for (i64 at = lo; at < hi; at += kTile) {
      const i64 size = std::min(kTile, hi - at);
      turn(from, at, size, columns);
      for (i64 j = 0; j < m; ++j) {
        double* const values = columns + j * kTile;
        if (!loops().d.ordinary(values, size, kFinite)) return false;
        for (i64 i = 0; i < size; ++i) logs[i] = values[i] >= 0 ? values[i] : -values[i];
        logarithm(logs, logs, size);
        power_strip(values, logs, lambda[j], exponential, values, size);
        for (i64 i = 0; i < size; ++i) values[i] = (values[i] - middle[j]) / width[j];
      }
      writer.give(columns, size);
    }
    writer.close();
    return flags.clean();
  });
}

void ones(const py::array& out, int threads) {
  by_float(out, [&](auto type) {
    using T = decltype(type);
    T* const to = writable<T>(out, 1);
    const i64 n = out.shape(0);
    py::gil_scoped_release free;
    // They come with their places, which were written just before.
    const bool stream = past_caches(bytes_of<T>(n) + bytes_of<i32>(n));
    share(n, 512, few(threads), [&](i64 lo, i64 hi) {
      Out<T> writer(to + lo, 512, stream);
      for (i64 at = lo; at < hi; at += 512) {
        const i64 size = std::min<i64>(512, hi - at);
        std::fill_n(writer.take(), size, T{1});
        writer.give(static_cast<std::size_t>(size));
      }
      writer.close();
      return true;
    });
  });
}

// Whether all values are finite, or, with `gaps`, finite or NaN.
bool ordinary(const py::array& x, bool gaps, int threads) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const Table<T> from(x);
    py::gil_scoped_release free;
    if (from.n > 1 && from.m > 1 && from.upright()) {
      return share(from.n * from.m, 1024, threads, [&](i64 lo, i64 hi) {
        return down(lo, hi, from.n, 1024, [&](i64 j, i64 i, i64 size, i64) {
          return float_loops<T>().ordinary(from.data + j * from.column + i, size, gaps ? kNoInfinity : kFinite);
        });
      });
    }
    const i64 rows = std::max<i64>(1, 1024 / std::max<i64>(1, from.m));
    return share(from.n, rows, threads, [&](i64 lo, i64 hi) {
      const Rows<T> source(from, rows);
      for (i64 at = lo; at < hi; at += rows) {
        const i64 size = std::min(rows, hi - at);
        if (!float_loops<T>().ordinary(source.at(at, size), size * from.m, gaps ? kNoInfinity : kFinite)) return false;
      }
      return true;
    });
  });
}

}  // namespace

void add_transforms(py::module_& m) {
  m.def("each", &each);
  m.def("squares", &squares);
  m.def("normalize", &normalize);
  m.def("products", &products);
  m.def("splines", &splines);
  m.def("bins", &bins);
  m.def("quantiles", &quantiles);
  m.def("power", &power);
  m.def("moments", &moments);
  m.def("power_open", &power_open);
  m.def("power_line", &power_line);
  m.def("power_search", &power_search);
  m.def("ones", &ones);
  m.def("ordinary", &ordinary);
}

}  // namespace turbosk
