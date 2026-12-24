#define _CRT_SECURE_NO_WARNINGS  // getenv
// What Python calls. Each function works on some of the rows in the calling
// thread, without the GIL; src/turbosk/_kernels.py shares the rows out.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <numpy/ndarraytypes.h>
#include <numpy/ufuncobject.h>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "loops.h"
#include "out.h"
#include "trees.h"

#if defined(_MSC_VER) && defined(TURBOSK_AVX2)
#include <intrin.h>
#endif

namespace py = pybind11;

namespace turbosk {
namespace {

const Loops& loops() {
#ifdef TURBOSK_AVX2
  static const bool avx2 = [] {
    if (const char* wish = std::getenv("TURBOSK_BASELINE"); wish && *wish == '1') return false;  // for tests
#ifdef _MSC_VER
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 1, 0);
    if (!(r[2] & 1 << 27) || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] & 1 << 5) != 0;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") != 0;
#endif
  }();
  if (avx2) return kAvx2;
#endif
  return kBaseline;
}

template <class T>
const FloatLoops<T>& float_loops() {
  if constexpr (sizeof(T) == sizeof(float)) return loops().f;
  else return loops().d;
}

template <class T>
auto codes_of() {
  if constexpr (std::is_same_v<T, float>) return loops().codes_f;
  else if constexpr (std::is_same_v<T, double>) return loops().codes_d;
  else if constexpr (std::is_same_v<T, i32>) return loops().codes_i;
  else return loops().codes_l;
}

// Whether something overflowed or was undefined since the start: numpy would
// have warned. The flags of the thread are left as they were.
class Flags {
 public:
  explicit Flags(int watched) : watched_(watched) {
    std::fegetexceptflag(&before_, FE_ALL_EXCEPT);
    std::feclearexcept(FE_ALL_EXCEPT);
  }
  ~Flags() { std::fesetexceptflag(&before_, FE_ALL_EXCEPT); }
  bool clean() const { return !std::fetestexcept(watched_); }

 private:
  std::fexcept_t before_;
  int watched_;
};
constexpr int kWarned = FE_OVERFLOW | FE_INVALID | FE_DIVBYZERO;

void require(bool fits) {
  if (!fits) throw py::value_error("turbosk: unexpected array");
}

template <class T>
bool holds(const py::array& a) {
  return py::isinstance<py::array_t<T>>(a) && (a.flags() & py::detail::npy_api::NPY_ARRAY_ALIGNED_);
}

// The items of an array in one piece, row after row.
template <class T>
const T* solid(const py::array& a, int ndim) {
  require(holds<T>(a) && a.ndim() == ndim && (a.flags() & py::array::c_style));
  return static_cast<const T*>(a.data());
}

template <class T>
T* writable(const py::array& a, int ndim) {
  static_cast<void>(solid<T>(a, ndim));
  return static_cast<T*>(const_cast<py::array&>(a).mutable_data());
}

template <class T>
struct Table {  // with any layout; steps in items
  const T* data;
  i64 n, m, row, column;
  explicit Table(const py::array& a) {
    require(holds<T>(a) && (a.ndim() == 1 || a.ndim() == 2));
    data = static_cast<const T*>(a.data());
    n = a.shape(0);
    m = a.ndim() == 2 ? a.shape(1) : 1;
    const i64 size = sizeof(T), across = a.ndim() == 2 ? a.strides(1) : 0;
    require(a.strides(0) % size == 0 && across % size == 0);
    row = a.strides(0) / size;
    column = across / size;
  }
};

// Some rows at a time as one piece: a copy where they have gaps between them.
template <class T>
class Rows {
 public:
  explicit Rows(const Table<T>& x) : x_(x) {}
  void hold(i64 rows) {
    if (!solid()) copy_.resize(static_cast<std::size_t>(rows * x_.m));
  }
  bool solid() const { return x_.column == 1 && (x_.row == x_.m || x_.n < 2); }
  const T* at(i64 first, i64 rows) {
    const T* from = x_.data + first * x_.row;
    if (solid()) return from;
    T* to = copy_.data();
    for (i64 i = 0; i < rows; ++i, from += x_.row, to += x_.m) {
      if (x_.column == 1) {
        std::memcpy(to, from, static_cast<std::size_t>(x_.m) * sizeof(T));
      } else {
        for (i64 j = 0; j < x_.m; ++j) to[j] = from[j * x_.column];
      }
    }
    return copy_.data();
  }

 private:
  const Table<T>& x_;
  std::vector<T> copy_;
};

// f(a value of the type of the items)
template <class F>
auto by_float(const py::array& x, F&& f) {
  if (holds<double>(x)) return f(double{});
  require(holds<float>(x));
  return f(float{});
}

template <class F>
auto by_number(const py::array& x, F&& f) {
  if (holds<i64>(x)) return f(i64{});
  if (holds<i32>(x)) return f(i32{});
  return by_float(x, std::forward<F>(f));
}

// ---- Values one by one ------------------------------------------------------

bool each(int kind, const py::array& x, const py::array& a, const py::array& b, const py::array& out, int check, bool stream) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const Table<T> from(x);
    const T *first = solid<T>(a, 1), *second = solid<T>(b, 1);
    T* const to = writable<T>(out, 2);
    const i64 n = from.n, m = from.m;
    require(x.ndim() == 2 && out.shape(0) == n && out.shape(1) == m && a.shape(0) == m && b.shape(0) == m && m > 0);
    py::gil_scoped_release free;
    // Several rows at once, so that short rows fill the registers too.
    const i64 most = 512, rows = std::max<i64>(1, most / m), tile = rows * m;
    std::vector<T> as(static_cast<std::size_t>(tile)), bs(static_cast<std::size_t>(tile));
    for (i64 i = 0; i < tile; ++i) as[i] = first[i % m], bs[i] = second[i % m];
    Out<T> writer(to, static_cast<std::size_t>(most), stream);
    const Flags flags(kWarned);
    Rows<T> source(from);
    source.hold(rows);
    for (i64 at = 0; at < n; at += rows) {
      const i64 items = std::min(rows, n - at) * m;
      const T* const some = source.at(at, std::min(rows, n - at));
      for (i64 k = 0; k < items; k += most) {
        const i64 size = std::min(most, items - k);
        if (!float_loops<T>().each(static_cast<Each>(kind), some + k, as.data() + k, bs.data() + k, writer.take(), size, check))
          return false;
        writer.give(static_cast<std::size_t>(size));
      }
    }
    writer.close();
    return flags.clean();
  });
}

// Rows divided by the roots of `squares`, the sums of their squares.
bool normalize(const py::array& x, const py::array& squares, const py::array& out, bool stream) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const T *from = solid<T>(x, 2), *sums = solid<T>(squares, 1);
    T* const to = writable<T>(out, 2);
    const i64 n = x.shape(0), m = x.shape(1);
    require(out.shape(0) == n && out.shape(1) == m && squares.shape(0) == n && m > 0);
    py::gil_scoped_release free;
    const i64 rows = std::max<i64>(1, 512 / m);
    Out<T> writer(to, static_cast<std::size_t>(rows * m), stream);
    std::vector<T> norms(static_cast<std::size_t>(rows));
    const Flags flags(kWarned);
    for (i64 at = 0; at < n; at += rows) {
      const i64 size = std::min(rows, n - at);
      for (i64 i = 0; i < size; ++i) {
        // Finite only if all of the row is.
        if (!(sums[at + i] <= std::numeric_limits<T>::max())) return false;
        const T norm = std::sqrt(sums[at + i]);
        norms[i] = norm < 10 * std::numeric_limits<T>::epsilon() ? T{1} : norm;
      }
      float_loops<T>().divide_rows(from + at * m, norms.data(), writer.take(), size, m);
      writer.give(static_cast<std::size_t>(size * m));
    }
    writer.close();
    return flags.clean();
  });
}

// Products of columns: `runs` has rows of (to, from, length, feature).
bool products(const py::array& x, const py::array& runs, bool bias, const py::array& out, bool stream) {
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
    Out<T> writer(to, static_cast<std::size_t>(rows * width), stream);
    Rows<T> source(table);
    source.hold(rows);
    const Flags flags(kWarned);
    for (i64 at = 0; at < n; at += rows) {
      T* row = writer.take();
      const i64 size = std::min(rows, n - at);
      const T* from = source.at(at, size);
      for (i64 i = 0; i < size; ++i, from += m, row += width) {
        if (bias) row[0] = T{1};
        std::memcpy(row + lead, from, static_cast<std::size_t>(m) * sizeof(T));
        if (!float_loops<T>().products(from, row, m, list.data(), static_cast<i64>(list.size()))) return false;
      }
      writer.give(static_cast<std::size_t>(size * width));
    }
    writer.close();
    return flags.clean();
  });
}

// ---- Splines ----------------------------------------------------------------

// `knots` has a row per column of x. Values outside of the inner knots give
// the row of `below` or `above`.
bool splines(const py::array& x, const py::array& knots, int degree, const py::array& below, const py::array& above,
             const py::array& out, bool stream) {
  const Table<double> from(x);
  const double* const t = solid<double>(knots, 2);
  const double *low = solid<double>(below, 2), *high = solid<double>(above, 2);
  double* const to = writable<double>(out, 2);
  const i64 n = from.n, m = from.m, count = knots.shape(1), width = count - degree - 1;
  require(x.ndim() == 2 && degree >= 0 && degree <= kMostDegree && width > degree && knots.shape(0) == m && out.shape(0) == n);
  require(out.shape(1) == m * width && below.shape(0) == m && below.shape(1) == width && above.shape(0) == m && above.shape(1) == width);
  py::gil_scoped_release free;
  // A block of the result is put together in the second cache.
  Out<double> writer(to, static_cast<std::size_t>(kStrip * m * width), stream);
  std::vector<double> near(static_cast<std::size_t>(2 * kMostDegree * kStrip)), weight(static_cast<std::size_t>((kMostDegree + 1) * kStrip));
  double values[kStrip];
  i32 places[kStrip];
  const Flags flags(kWarned);
  for (i64 at = 0; at < n; at += kStrip) {
    const i64 size = std::min(kStrip, n - at);
    double* const block = writer.take();
    std::fill_n(block, size * m * width, 0.0);
    for (i64 j = 0; j < m; ++j) {
      const double *const own = t + j * count, first = own[degree], last = own[width];
      const double* const column = from.data + at * from.row + j * from.column;
      for (i64 i = 0; i < kStrip; ++i) {
        const double v = column[std::min(i, size - 1) * from.row];
        if (!(std::fabs(v) <= std::numeric_limits<double>::max())) return false;
        const bool inside = first <= v && v <= last;
        values[i] = inside ? v : first;
        i64 k = degree;  // own[k] <= v < own[k + 1], the last knot included
        if (width - degree <= 16) {
          for (i64 next = degree + 1; next < width; ++next) k += values[i] >= own[next];
        } else {
          k = std::upper_bound(own + degree + 1, own + width, values[i]) - own - 1;
        }
        places[i] = inside ? static_cast<i32>(k) : v < first ? -1 : -2;
        for (i64 p = 0; p < 2 * degree; ++p) near[p * kStrip + i] = own[k - degree + 1 + p];
      }
      loops().basis(values, near.data(), degree, weight.data());
      double* row = block + j * width;
      for (i64 i = 0; i < size; ++i, row += m * width) {
        if (places[i] < 0) {
          std::copy_n((places[i] == -1 ? low : high) + j * width, width, row);
          continue;
        }
        double* const there = row + places[i] - degree;
        for (int p = 0; p <= degree; ++p) there[p] = weight[p * kStrip + i] + 0.0;
      }
    }
    writer.give(static_cast<std::size_t>(size * m * width));
  }
  writer.close();
  return flags.clean();
}

// ---- The Yeo-Johnson transform ----------------------------------------------

// The loop of a numpy function from double to double, to call without the GIL:
// its values depend on the processor, so they have to come from numpy.
class Function {
 public:
  explicit Function(const py::object& ufunc) {
    require(std::strcmp(Py_TYPE(ufunc.ptr())->tp_name, "numpy.ufunc") == 0);
    const auto* u = reinterpret_cast<const PyUFuncObject*>(ufunc.ptr());
    require(u->nin == 1 && u->nout == 1);
    for (int k = 0; k < u->ntypes && !loop_; ++k)
      if (u->types[2 * k] == NPY_DOUBLE && u->types[2 * k + 1] == NPY_DOUBLE) {
        loop_ = u->functions[k];
        data_ = const_cast<void*>(u->data ? u->data[k] : nullptr);
      }
    require(loop_ != nullptr);
  }
  void operator()(const double* x, double* out, i64 n) const {
    char* args[2] = {const_cast<char*>(reinterpret_cast<const char*>(x)), reinterpret_cast<char*>(out)};
    const npy_intp count = n, steps[2] = {sizeof(double), sizeof(double)};
    loop_(args, &count, steps, data_);
  }

 private:
  PyUFuncGenericFunction loop_ = nullptr;
  void* data_ = nullptr;
};

// expm1(p * log1p(|x|)) / p with p = lambda from 0 on, and
// -expm1(p * log1p(|x|)) / p with p = 2 - lambda below.
void power_strip(const double* x, const double* logs, double lambda, const Function& expm1, double* out, i64 n) {
  double inner[kStrip];
  const double other = 2 - lambda;
  for (i64 i = 0; i < n; ++i) inner[i] = (x[i] >= 0 ? lambda : other) * logs[i];
  expm1(inner, inner, n);
  for (i64 i = 0; i < n; ++i) out[i] = (x[i] >= 0 ? inner[i] : -inner[i]) / (x[i] >= 0 ? lambda : other);
}

bool power_line(const py::array& x, const py::array& logs, double lambda, const py::object& expm1, const py::array& out) {
  const double *from = solid<double>(x, 1), *known = solid<double>(logs, 1);
  double* const to = writable<double>(out, 1);
  const i64 n = x.shape(0);
  require(logs.shape(0) == n && out.shape(0) == n);
  const Function function(expm1);
  py::gil_scoped_release free;
  const Flags flags(kWarned);
  for (i64 at = 0; at < n; at += kStrip) power_strip(from + at, known + at, lambda, function, to + at, std::min(kStrip, n - at));
  return flags.clean();
}

// The transform of each column, then (y - center) / scale.
bool power(const py::array& x, const py::array& lambdas, const py::array& center, const py::array& scale, const py::object& log1p,
           const py::object& expm1, const py::array& out, bool stream) {
  const Table<double> from(x);
  const double *lambda = solid<double>(lambdas, 1), *middle = solid<double>(center, 1), *width = solid<double>(scale, 1);
  double* const to = writable<double>(out, 2);
  const i64 n = from.n, m = from.m;
  require(x.ndim() == 2 && out.shape(0) == n && out.shape(1) == m && lambdas.shape(0) == m && center.shape(0) == m && scale.shape(0) == m);
  const Function logarithm(log1p), exponential(expm1);
  py::gil_scoped_release free;
  Out<double> writer(to, static_cast<std::size_t>(kStrip * m), stream);
  double values[kStrip], logs[kStrip];
  const Flags flags(kWarned);
  for (i64 at = 0; at < n; at += kStrip) {
    const i64 size = std::min(kStrip, n - at);
    double* const block = writer.take();
    for (i64 j = 0; j < m; ++j) {
      const double* const column = from.data + at * from.row + j * from.column;
      for (i64 i = 0; i < size; ++i) values[i] = column[i * from.row];
      if (!loops().d.ordinary(values, size, kFinite)) return false;
      for (i64 i = 0; i < size; ++i) logs[i] = values[i] >= 0 ? values[i] : -values[i];
      logarithm(logs, logs, size);
      power_strip(values, logs, lambda[j], exponential, values, size);
      for (i64 i = 0; i < size; ++i) block[i * m + j] = (values[i] - middle[j]) / width[j];
    }
    writer.give(static_cast<std::size_t>(size * m));
  }
  writer.close();
  return flags.clean();
}

// ---- Trees ------------------------------------------------------------------

struct Column {
  const char* at;
  i64 step;
};
template <class T>
Column column_of(const py::array& a, i64 count) {
  require(holds<T>(a) && a.ndim() == 1 && a.shape(0) == count);
  return {static_cast<const char*>(a.data()), a.strides(0)};
}

bool add_tree(Trees& trees, const py::array& left, const py::array& right, const py::array& feature, const py::array& threshold,
              const py::array& missing, const py::array& values, const std::optional<py::array>& features, i64 n_features) {
  const i64 count = left.shape(0);
  const Column l = column_of<i64>(left, count), r = column_of<i64>(right, count), f = column_of<i64>(feature, count);
  const Column t = column_of<double>(threshold, count), gone = column_of<unsigned char>(missing, count);
  const double* const v = solid<double>(values, 2);
  require(values.shape(0) == count && values.shape(1) == trees.width());
  const i64* chosen = nullptr;
  if (features) {
    chosen = solid<i64>(*features, 1);
    require(features->shape(0) == n_features);
  }
  return trees.add({l.at, r.at, f.at, t.at, gone.at, l.step, r.step, f.step, t.step, gone.step, v, chosen, count, n_features});
}

bool predict(const Trees& trees, const py::array& x, int vote, int check, double scale, double divisor,
             const py::array& out) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const Table<T> from(x);
    double* const to = writable<double>(out, 2);
    const i64 n = from.n, m = from.m;
    const Vote how = static_cast<Vote>(vote);
    const i64 outputs = out.shape(1);
    require(out.shape(0) == n && outputs > 0 && trees.columns() <= m && m > 0);
    require(how == Vote::scaled || outputs == (how == Vote::columns ? trees.trees() : trees.width()));
    require((how != Vote::columns && how != Vote::scaled) || trees.width() == 1);
    py::gil_scoped_release free;
    const Flags flags(FE_OVERFLOW);
    Rows<T> source(from);
    if (source.solid()) return trees.predict(loops(), from.data, n, m, how, check, scale, divisor, to, outputs) && flags.clean();
    constexpr i64 kSome = 1024;
    source.hold(kSome);
    for (i64 at = 0; at < n; at += kSome) {
      const i64 size = std::min(kSome, n - at);
      if (!trees.predict(loops(), source.at(at, size), size, m, how, check, scale, divisor, to + at * outputs, outputs)) return false;
    }
    return flags.clean();
  });
}

// ---- Categories -------------------------------------------------------------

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
  // Returns 0, 1 where something was unknown, 2 where that was infinite.
  int values(const py::array& x, const py::array& tables, const py::array& out, std::optional<py::array> known, bool stream) const {
    if (holds<i64>(tables)) return values_as<i64>(x, tables, out, known, stream);
    return values_as<double>(x, tables, out, known, stream);
  }

  // The same with 32-bit places, row by row.
  int places(const py::array& x, const py::array& tables, const py::array& out, bool stream) const {
    return by_number(x, [&](auto type) {
      using T = decltype(type);
      const Table<T> from(x);
      const i32* const table = solid<i32>(tables, 2);
      i32* const to = writable<i32>(out, 1);
      const i64 leap = std::max<i64>(1, tables.shape(1));
      const auto& own = check<T>(from, leap);
      require(out.shape(0) == from.n * from.m && tables.shape(0) == from.m);
      py::gil_scoped_release free;
      Out<i32> writer(to, static_cast<std::size_t>(kStrip * from.m), stream);
      i32 codes[kStrip];
      int state = 0;
      for (i64 at = 0; at < from.n; at += kStrip) {
        const i64 size = std::min(kStrip, from.n - at);
        i32* const block = writer.take();
        for (i64 j = 0; j < from.m; ++j) {
          const T* const column = from.data + at * from.row + j * from.column;
          codes_of<T>()(column, from.row, size, own[static_cast<std::size_t>(j)], codes);
          state |= unknown(column, from.row, size, codes);
          const i32* const mine = table + j * leap + 1;
          for (i64 i = 0; i < size; ++i) block[i * from.m + j] = mine[codes[i]];
        }
        writer.give(static_cast<std::size_t>(size * from.m));
      }
      writer.close();
      return state;
    });
  }

  // How often each category occurs in y, in z, and in both at the same place.
  int agreement(const py::array& y, const py::array& z, const py::array& out) const {
    return by_number(y, [&](auto type) {
      using T = decltype(type);
      const Table<T> a(y), b(z);
      i64* const to = writable<i64>(out, 2);
      const auto& own = check<T>(a, 0)[0];
      const i64 count = own.count + 1;
      require(a.n == b.n && y.ndim() == 1 && z.ndim() == 1 && out.shape(0) == 3 && out.shape(1) == own.count && own.nan < 0);
      py::gil_scoped_release free;
      std::vector<i64> found(static_cast<std::size_t>(3 * count));
      i32 first[kStrip], second[kStrip];
      for (i64 at = 0; at < a.n; at += kStrip) {
        const i64 size = std::min(kStrip, a.n - at);
        codes_of<T>()(a.data + at * a.row, a.row, size, own, first);
        codes_of<T>()(b.data + at * b.row, b.row, size, own, second);
        for (i64 i = 0; i < size; ++i) {
          const i64 k = first[i] + 1, l = second[i] + 1;
          ++found[k];
          ++found[count + l];
          found[2 * count + k] += k == l;
        }
      }
      for (int part = 0; part < 3; ++part) std::copy_n(found.begin() + part * count + 1, own.count, to + part * own.count);
      return found[0] || found[count] ? 1 : 0;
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
    Categories<T> c{values, count, -1, nullptr, 0};
    if (count && values[count - 1] != values[count - 1]) c.nan = static_cast<i32>(--c.count);
    for (i64 k = 1; k < c.count; ++k) require(values[k - 1] < values[k]);
    // Whole numbers close to each other have a table.
    const double width = c.count ? static_cast<double>(values[c.count - 1]) - static_cast<double>(values[0]) : -1;
    if (width >= 0 && width <= 1 << 16) {
      bool whole = std::fabs(static_cast<double>(values[0])) < 1e6;
      for (i64 k = 0; k < c.count && whole; ++k) whole = values[k] == static_cast<T>(static_cast<i64>(values[k]));
      if (whole) {
        c.span = static_cast<i64>(width);
        auto table = std::make_unique<i32[]>(static_cast<std::size_t>(c.span + 1));
        for (i64 k = 0; k < c.count; ++k) table[static_cast<i64>(values[k] - values[0])] = static_cast<i32>(k);
        c.table = table.get();
        tables_.push_back(std::move(table));
      }
    }
    list<T>().push_back(c);
  }

  template <class T>
  static int unknown(const T* x, i64 step, i64 n, const i32* codes) {
    i32 least = 0;
    for (i64 i = 0; i < n; ++i) least = std::min(least, codes[i]);
    if (least == 0) return 0;
    if constexpr (std::is_floating_point_v<T>)
      for (i64 i = 0; i < n; ++i)
        if (std::isinf(x[i * step])) return 3;
    return 1;
  }

  template <class V>
  int values_as(const py::array& x, const py::array& tables, const py::array& out, const std::optional<py::array>& known,
                bool stream) const {
    return by_number(x, [&](auto type) {
      using T = decltype(type);
      const Table<T> from(x);
      const V* const table = solid<V>(tables, 2);
      const i64 leap = std::max<i64>(1, tables.shape(1));
      const auto& own = check<T>(from, leap);
      const Table<V> to(out);
      require(to.n == from.n && to.m == from.m && tables.shape(0) == from.m && (to.row == 1 || to.n < 2) && out.writeable());
      V* const start = const_cast<V*>(to.data);
      bool* mask = nullptr;
      i64 mask_step = 0;
      if (known) {
        const Table<bool> flags(*known);
        require(flags.n == from.n && flags.m == from.m && (flags.row == 1 || flags.n < 2) && known->writeable());
        mask = const_cast<bool*>(flags.data);
        mask_step = flags.column;
      }
      py::gil_scoped_release free;
      std::vector<Out<V>> writers(static_cast<std::size_t>(from.m));
      for (i64 j = 0; j < from.m; ++j) writers[j].open(start + j * to.column, kStrip, stream);
      i32 codes[kStrip];
      int state = 0;
      for (i64 at = 0; at < from.n; at += kStrip) {
        const i64 size = std::min(kStrip, from.n - at);
        for (i64 j = 0; j < from.m; ++j) {
          const T* const column = from.data + at * from.row + j * from.column;
          codes_of<T>()(column, from.row, size, own[static_cast<std::size_t>(j)], codes);
          state |= unknown(column, from.row, size, codes);
          const V* const mine = table + j * leap + 1;
          V* const place = writers[j].take();
          for (i64 i = 0; i < size; ++i) place[i] = mine[codes[i]];
          writers[j].give(static_cast<std::size_t>(size));
          if (mask)
            for (i64 i = 0; i < size; ++i) mask[j * mask_step + at + i] = codes[i] >= 0;
        }
      }
      for (auto& writer : writers) writer.close();
      return state;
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

  // Returns whether all are known; -1 stands for the others.
  bool codes(const py::array& x, const py::array& out) const {
    const char* text;
    i64 step, width;
    read(x, text, step, width);
    i64* const to = writable<i64>(out, 1);
    const i64 n = x.shape(0);
    require(out.shape(0) == n);
    py::gil_scoped_release free;
    const u64 mask = slots_.size() - 1;
    i64 least = 0;
    for (i64 i = 0; i < n; ++i, text += step) {
      u64 at = hash(text, width) & mask;
      while (slots_[at] && !equal(text, width, text_ + (slots_[at] - 1) * step_, width_)) at = (at + 1) & mask;
      to[i] = static_cast<i64>(slots_[at]) - 1;
      least = std::min(least, to[i]);
    }
    return least == 0;
  }

 private:
  static void read(const py::array& a, const char*& text, i64& step, i64& width) {
    require(a.dtype().kind() == 'U' && a.dtype().byteorder() == '=' && a.ndim() == 1);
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

// The different values of each column and how often they occur, as a list of
// pairs. None where a column has many, or some that need care: infinite, NaN
// with a payload, zeros with a sign.
class Counter {
 public:
  void add(u64 key) {
    u64 at = (key * 0x9E3779B97F4A7C15ull) >> 54;
    while (counts_[at] && keys_[at] != key) at = (at + 1) % kSlots;
    if (!counts_[at]) {
      keys_[at] = key;
      ++used_;
    }
    ++counts_[at];
  }
  bool full() const { return used_ > kSlots / 2; }

  static constexpr i64 kFirst = -1024, kWindow = 4096, kSlots = 1024;
  i64 window[kWindow] = {};  // whole numbers from kFirst on
  i64 missing = 0;

  template <class T>
  std::pair<std::vector<T>, std::vector<i64>> result() const {
    std::vector<std::pair<T, i64>> all;
    for (i64 k = 0; k < kWindow; ++k)
      if (window[k]) all.emplace_back(static_cast<T>(k + kFirst), window[k]);
    for (i64 k = 0; k < kSlots; ++k)
      if (counts_[k]) {
        T value;
        std::memcpy(&value, &keys_[k], sizeof value);
        all.emplace_back(value, counts_[k]);
      }
    std::sort(all.begin(), all.end());
    if (missing) {
      if constexpr (std::is_floating_point_v<T>) all.emplace_back(std::numeric_limits<T>::quiet_NaN(), missing);
    }
    std::pair<std::vector<T>, std::vector<i64>> found;
    for (const auto& [value, count] : all) found.first.push_back(value), found.second.push_back(count);
    return found;
  }

 private:
  u64 keys_[kSlots];
  i64 counts_[kSlots] = {};
  i64 used_ = 0;
};

template <class T>
bool count_strip(const T* x, i64 step, i64 n, Counter& counter) {
  for (i64 i = 0; i < n; ++i) {
    const T v = x[i * step];
    if (v >= static_cast<T>(Counter::kFirst) && v < static_cast<T>(Counter::kFirst + Counter::kWindow)) {
      const i64 k = static_cast<i64>(v);
      if (static_cast<T>(k) == v) {
        if constexpr (std::is_floating_point_v<T>)
          if (k == 0 && std::signbit(v)) return false;
        ++counter.window[k - Counter::kFirst];
        continue;
      }
    }
    u64 key = 0;
    std::memcpy(&key, &v, sizeof v);
    if constexpr (std::is_floating_point_v<T>) {
      if (v != v) {
        const T plain = std::numeric_limits<T>::quiet_NaN();
        if (std::memcmp(&v, &plain, sizeof v) != 0) return false;
        ++counter.missing;
        continue;
      }
      if (std::isinf(v)) return false;
    }
    counter.add(key);
    if (counter.full()) return false;
  }
  return true;
}

py::object count_values(const py::array& x) {
  return by_number(x, [&](auto type) -> py::object {
    using T = decltype(type);
    const Table<T> from(x);
    std::vector<std::pair<std::vector<T>, std::vector<i64>>> found;
    {
      py::gil_scoped_release free;
      std::vector<Counter> counters(static_cast<std::size_t>(from.m));
      bool fits = true;
      for (i64 at = 0; at < from.n && fits; at += kStrip)
        for (i64 j = 0; j < from.m && fits; ++j)
          fits = count_strip(from.data + at * from.row + j * from.column, from.row, std::min(kStrip, from.n - at),
                             counters[static_cast<std::size_t>(j)]);
      if (fits)
        for (const Counter& counter : counters) found.push_back(counter.result<T>());
      else
        found.clear();
    }
    if (found.empty()) return py::none();
    py::list columns;
    for (const auto& [values, counts] : found)
      columns.append(py::make_tuple(py::array_t<T>(static_cast<py::ssize_t>(values.size()), values.data()),
                                    py::array_t<i64>(static_cast<py::ssize_t>(counts.size()), counts.data())));
    return columns;
  });
}

// ---- Bins, probabilities, constants -------------------------------------------

// How many of the edges of its column each value of x reaches, as a number of
// the type of x, or, with `first`, as the place first[j] + number.
bool bins(const py::array& x, const std::vector<py::array>& edges, const std::optional<py::array>& first, const py::array& out, bool stream) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const Table<T> from(x);
    const i64 n = from.n, m = from.m;
    require(x.ndim() == 2 && static_cast<i64>(edges.size()) == m && m > 0);
    std::vector<const T*> lists;
    std::vector<i64> counts;
    for (const py::array& e : edges) {
      lists.push_back(solid<T>(e, 1));
      counts.push_back(e.shape(0));
    }
    const auto run = [&](auto* to, const i32* add) {
      using V = std::remove_pointer_t<decltype(to)>;
      Out<V> writer(to, static_cast<std::size_t>(kStrip * m), stream);
      T values[kStrip];
      i32 found[kStrip];
      for (i64 at = 0; at < n; at += kStrip) {
        const i64 size = std::min(kStrip, n - at);
        V* const block = writer.take();
        for (i64 j = 0; j < m; ++j) {
          const T* const column = from.data + at * from.row + j * from.column;
          bool finite = true;
          for (i64 i = 0; i < size; ++i) {
            values[i] = column[i * from.row];
            finite &= std::fabs(values[i]) <= std::numeric_limits<T>::max();
          }
          if (!finite) return false;
          std::fill(values + size, values + kStrip, T{0});
          if (counts[j] <= 24) {
            float_loops<T>().bins(values, lists[j], counts[j], found);
          } else {
            for (i64 i = 0; i < size; ++i)
              found[i] = static_cast<i32>(std::upper_bound(lists[j], lists[j] + counts[j], values[i]) - lists[j]);
          }
          const i32 more = add ? add[j] : 0;
          for (i64 i = 0; i < size; ++i) block[i * m + j] = static_cast<V>(found[i] + more);
        }
        writer.give(static_cast<std::size_t>(size * m));
      }
      writer.close();
      return true;
    };
    if (first) {
      const i32* const add = solid<i32>(*first, 1);
      i32* const to = writable<i32>(out, 1);
      require(first->shape(0) == m && out.shape(0) == n * m);
      py::gil_scoped_release free;
      return run(to, add);
    }
    T* const to = writable<T>(out, 2);
    require(out.shape(0) == n && out.shape(1) == m);
    py::gil_scoped_release free;
    return run(to, nullptr);
  });
}

// out[c, i] = prior[c] + (start[c] - 0.5 * distance from the mean of class c)
bool likelihoods(const py::array& x, const py::array& means, const py::array& variances, const py::array& start,
                 const py::array& prior, const py::array& out) {
  const Table<double> from(x);
  const double *mean = solid<double>(means, 2), *variance = solid<double>(variances, 2);
  const double *begin = solid<double>(start, 1), *known = solid<double>(prior, 1);
  const Table<double> to(out);
  const i64 n = from.n, m = from.m, classes = means.shape(0);
  require(x.ndim() == 2 && means.shape(1) == m && variances.shape(0) == classes && variances.shape(1) == m && start.shape(0) == classes);
  require(prior.shape(0) == classes && to.n == classes && to.m == n && (to.column == 1 || n < 2) && out.writeable());
  double* const place = const_cast<double*>(to.data);
  py::gil_scoped_release free;
  const Flags flags(kWarned);
  Rows<double> source(from);
  source.hold(1);
  for (i64 i = 0; i < n; ++i) {
    const double* const row = source.at(i, 1);
    for (i64 c = 0; c < classes; ++c) {
      const double half = 0.5 * loops().distance(row, mean + c * m, variance + c * m, m);
      const double rest = begin[c] - half;
      place[c * to.row + i] = known[c] + rest;
    }
  }
  return flags.clean();
}

// A copy column by column, to sort. False for values that need care: infinite,
// and zeros with a sign, which have no order among zeros.
bool columns(const py::array& x, const py::array& out, bool stream) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const Table<T> from(x), to(out);
    require(to.n == from.n && to.m == from.m && (to.row == 1 || to.n < 2) && out.writeable());
    T* const start = const_cast<T*>(to.data);
    py::gil_scoped_release free;
    std::vector<Out<T>> writers(static_cast<std::size_t>(from.m));
    for (i64 j = 0; j < from.m; ++j) writers[j].open(start + j * to.column, kStrip, stream);
    for (i64 at = 0; at < from.n; at += kStrip) {
      const i64 size = std::min(kStrip, from.n - at);
      for (i64 j = 0; j < from.m; ++j) {
        const T* const column = from.data + at * from.row + j * from.column;
        T* const place = writers[j].take();
        int odd = 0;
        for (i64 i = 0; i < size; ++i) {
          const T v = column[i * from.row];
          odd |= std::isinf(v) | (v == T{0} && std::signbit(v));
          place[i] = v;
        }
        if (odd) return false;
        writers[j].give(static_cast<std::size_t>(size));
      }
    }
    for (auto& writer : writers) writer.close();
    return true;
  });
}

// Whether all values are finite, or, with `gaps`, finite or NaN.
bool ordinary(const py::array& x, bool gaps) {
  return by_float(x, [&](auto type) {
    using T = decltype(type);
    const Table<T> from(x);
    py::gil_scoped_release free;
    Rows<T> source(from);
    const i64 rows = std::max<i64>(1, 1024 / std::max<i64>(1, from.m));
    source.hold(rows);
    for (i64 at = 0; at < from.n; at += rows) {
      const i64 size = std::min(rows, from.n - at) * from.m;
      const T* const some = source.at(at, std::min(rows, from.n - at));
      if (!float_loops<T>().ordinary(some, size, gaps ? kNoInfinity : kFinite)) return false;
    }
    return true;
  });
}

void ones(const py::array& out, bool stream) {
  by_float(out, [&](auto type) {
    using T = decltype(type);
    T* const to = writable<T>(out, 1);
    const i64 n = out.shape(0);
    py::gil_scoped_release free;
    Out<T> writer(to, 512, stream);
    for (i64 at = 0; at < n; at += 512) {
      const i64 size = std::min<i64>(512, n - at);
      std::fill_n(writer.take(), size, T{1});
      writer.give(static_cast<std::size_t>(size));
    }
    writer.close();
  });
}

}  // namespace
}  // namespace turbosk

PYBIND11_MODULE(_core, m) {
  using namespace turbosk;
  m.def("each", &each);
  m.def("normalize", &normalize);
  m.def("products", &products);
  m.def("splines", &splines);
  m.def("count_values", &count_values);
  m.def("bins", &bins);
  m.def("likelihoods", &likelihoods);
  m.def("power", &power);
  m.def("power_line", &power_line);
  m.def("columns", &columns);
  m.def("ordinary", &ordinary);
  m.def("ones", &ones);
  py::class_<Trees>(m, "Trees").def(py::init<i64>()).def("add", &add_tree).def("predict", &predict);
  py::class_<Encoder>(m, "Encoder")
      .def(py::init<const std::vector<py::array>&>())
      .def("values", &Encoder::values)
      .def("places", &Encoder::places)
      .def("agreement", &Encoder::agreement);
  py::class_<Words>(m, "Words").def(py::init<const py::array&>()).def("codes", &Words::codes);
}
