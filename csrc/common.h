// What the functions that Python calls have in common.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "loops.h"
#include "out.h"
#include "pool.h"

namespace turbosk {

namespace py = pybind11;

const Loops& loops();  // for this processor

template <class T>
const FloatLoops<T>& float_loops() {
  if constexpr (sizeof(T) == sizeof(float)) return loops().f;
  else return loops().d;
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

inline void require(bool fits) {
  if (!fits) throw py::value_error("turbosk: unexpected array");
}

// Room that a thread keeps for the next piece or call. Each use has a slot.
template <class T>
T* scratch(int slot, i64 count) {
  struct Room {
    std::unique_ptr<char[]> memory;
    std::size_t size = 0;
  };
  thread_local Room rooms[4];
  Room& room = rooms[slot];
  const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(T) + 64;
  if (room.size < bytes) {
    room.memory.reset();
    room.memory = std::make_unique_for_overwrite<char[]>(bytes);
    room.size = bytes;
  }
  char* const at = room.memory.get();
  return reinterpret_cast<T*>(at + (64 - reinterpret_cast<std::uintptr_t>(at) % 64) % 64);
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
    column = m == 1 ? 1 : across / size;
  }
  bool solid() const { return column == 1 && (row == m || n < 2); }
  bool upright() const { return row == 1 || n < 2; }  // each column in one piece
};

// n rows of m items, `step` apart, as m rows of n items.
template <class T>
void turn(const T* from, i64 step, i64 n, i64 m, T* out, i64 out_step) {
  if constexpr (sizeof(T) == 4) loops().columns_4(reinterpret_cast<const u32*>(from), step, n, m, reinterpret_cast<u32*>(out), out_step);
  else loops().columns_8(reinterpret_cast<const u64*>(from), step, n, m, reinterpret_cast<u64*>(out), out_step);
}

// Some rows at a time with their items next to each other: a copy where the
// layout is another one. `step` leads from row to row.
template <class T>
class Rows {
 public:
  Rows(const Table<T>& x, i64 rows, bool gaps = false) : x_(x) {
    near_ = x.solid() || (gaps && x.column == 1);
    step = near_ ? (x.n < 2 ? x.m : x.row) : x.m;
    if (!near_) copy_ = scratch<T>(3, rows * x.m);
  }
  const T* at(i64 first, i64 rows) const {
    const T* from = x_.data + first * x_.row;
    if (near_) return from;
    T* to = copy_;
    if (x_.row == 1 && x_.column != 1) {  // the columns are the rows of another table
      turn(from, x_.column, x_.m, rows, to, x_.m);
      return copy_;
    }
    for (i64 i = 0; i < rows; ++i, from += x_.row, to += x_.m) {
      if (x_.column == 1) {
        std::memcpy(to, from, static_cast<std::size_t>(x_.m) * sizeof(T));
      } else {
        for (i64 j = 0; j < x_.m; ++j) to[j] = from[j * x_.column];
      }
    }
    return copy_;
  }
  i64 step;

 private:
  const Table<T>& x_;
  T* copy_ = nullptr;
  bool near_;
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

// Up to kTile rows of a table as columns of kTile items.
template <class T>
void turn(const Table<T>& x, i64 at, i64 n, T* out) {
  const T* const from = x.data + at * x.row;
  if (x.column == 1) return turn(from, x.row, n, x.m, out, kTile);
  if (x.row == 1) {
    for (i64 j = 0; j < x.m; ++j) std::copy_n(from + j * x.column, n, out + j * kTile);
    return;
  }
  for (i64 j = 0; j < x.m; ++j)
    for (i64 i = 0; i < n; ++i) out[j * kTile + i] = from[i * x.row + j * x.column];
}

// A new table with rows or columns in one piece, written from the front in tiles
// of up to kTile rows that are given as columns of kTile items.
template <class T>
class Tiles {
 public:
  Tiles(const Table<T>& to, i64 first, bool stream) : to_(to), by_rows_(to.solid()) {
    T* const start = const_cast<T*>(to.data) + first * to.row;
    writers_.resize(by_rows_ ? 1 : static_cast<std::size_t>(to.m));
    if (by_rows_) writers_[0].open(start, static_cast<std::size_t>(kTile * to.m), stream);
    else
      for (i64 j = 0; j < to.m; ++j) writers_[static_cast<std::size_t>(j)].open(start + j * to.column, kTile, stream);
  }
  void give(const T* columns, i64 rows) {
    if (by_rows_) {
      turn(columns, kTile, to_.m, rows, writers_[0].take(), to_.m);
      writers_[0].give(static_cast<std::size_t>(rows * to_.m));
      return;
    }
    for (i64 j = 0; j < to_.m; ++j) {
      Out<T>& writer = writers_[static_cast<std::size_t>(j)];
      std::copy_n(columns + j * kTile, rows, writer.take());
      writer.give(static_cast<std::size_t>(rows));
    }
  }
  void close() {
    for (Out<T>& writer : writers_) writer.close();
  }

 private:
  const Table<T>& to_;
  bool by_rows_;
  std::vector<Out<T>> writers_;
};

// The result of a loop, a new array of n rows of m items in either order.
template <class T>
Table<T> result(const py::array& out, i64 n, i64 m) {
  const Table<T> to(out);
  require(out.ndim() == 2 && out.writeable() && to.n == n && to.m == m && m > 0 && (to.solid() || (to.upright() && to.column == n)));
  return to;
}

// Whether to go through x column by column, to a result of the same layout.
template <class T>
bool by_columns(const Table<T>& x, const Table<T>& out) {
  const bool upright = x.n > 1 && x.m > 1 && x.upright();
  require(upright ? out.upright() : out.solid());
  return upright;
}

// part(column, first row, rows, place in a result without gaps) for some of all
// items, column after column, no more than `most` at once.
template <class F>
bool down(i64 lo, i64 hi, i64 n, i64 most, F&& part) {
  for (i64 at = lo; at < hi;) {
    const i64 j = at / n, i = at % n, size = std::min({most, hi - at, n - i});
    if (!part(j, i, size, at)) return false;
    at += size;
  }
  return true;
}

// The loop of a numpy function, to call without the GIL: its values depend on
// the processor, so they have to come from numpy.
class Function {
 public:
  Function(const py::object& ufunc, int arguments);
  void operator()(const double* x, double* out, i64 n) const;
  void operator()(double x, const double* y, double* out, i64 n) const;

 private:
  void (*loop_)(char**, const Py_ssize_t*, const Py_ssize_t*, void*) = nullptr;
  void* data_ = nullptr;
};

// Builds the table of a Ladder.
class Steps {
 public:
  // False unless the numbers are finite and in order.
  bool set(const double* values, i64 step, i64 count) {
    at_.resize(static_cast<std::size_t>(count + 1));
    for (i64 k = 0; k < count; ++k) {
      at_[k] = values[k * step];
      if (!(std::fabs(at_[k]) <= std::numeric_limits<double>::max()) || (k && at_[k] < at_[k - 1])) return false;
    }
    at_[count] = std::numeric_limits<double>::infinity();
    ladder = {at_.data(), count, nullptr, 0, 0.0, 0};
    const i64 last = std::min<i64>(4 * count, 1 << 14);
    const double per = static_cast<double>(last) / (at_[count - 1] - at_[0]);
    if (count < 4 || !(per > 0) || per > std::numeric_limits<double>::max()) return true;
    cells_.assign(static_cast<std::size_t>(last + 1), 0);
    const auto cell = [&](double v) {  // never less for a larger v
      const double d = (v - at_[0]) * per;
      return static_cast<i64>(d < static_cast<double>(last) ? d : static_cast<double>(last));
    };
    for (i64 k = 1; k < count; ++k) ++cells_[static_cast<std::size_t>(cell(at_[k]))];
    int most = 0;
    i32 before = 0;
    for (i32& c : cells_) {
      const i32 here = c;
      most = std::max(most, here);
      c = before;
      before += here;
    }
    if (most > 6) return true;  // too crowded in places
    ladder.cells = cells_.data();
    ladder.last = last;
    ladder.per = per;
    ladder.most = most;
    return true;
  }
  Ladder ladder{};

 private:
  std::vector<double> at_;
  std::vector<i32> cells_;
};

// The order in which numpy adds up: its sums differ from others in the last bits.
template <class F>
double sum_in_pairs(i64 lo, i64 n, F&& f) {
  if (n < 8) {
    double sum = -0.0;
    for (i64 i = 0; i < n; ++i) sum += f(lo + i);
    return sum;
  }
  if (n <= 128) {
    double r[8];
    for (int k = 0; k < 8; ++k) r[k] = f(lo + k);
    i64 i = 8;
    for (; i < n - n % 8; i += 8)
      for (int k = 0; k < 8; ++k) r[k] += f(lo + i + k);
    double sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) sum += f(lo + i);
    return sum;
  }
  const i64 half = n / 2 - n / 2 % 8;
  const double first = sum_in_pairs(lo, half, f);
  return first + sum_in_pairs(lo + half, n - half, f);
}

// numpy.var, given numpy.mean.
template <class F>
double spread_around(double mean, i64 n, F&& f) {
  const double sum = sum_in_pairs(0, n, [&](i64 i) {
    const double d = f(i) - mean;
    return d * d;
  });
  return sum / static_cast<double>(n);
}

// The parts of the module.
void add_transforms(py::module_&);
void add_categories(py::module_&);
void add_models(py::module_&);
void add_order(py::module_&);
void add_tables(py::module_&);

}  // namespace turbosk
