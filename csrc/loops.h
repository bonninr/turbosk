// The inner loops of turbosk, on pieces that fit into the first cache.
// loops.inl holds them once; it is compiled for the baseline of the platform
// and, on x86, for AVX2 as well.
//
// The arithmetic is that of scikit-learn, operation by operation, so the bits
// are the same. Loops that return bool say whether the values were ordinary.
#pragma once

#include <cstdint>

namespace turbosk {

using i32 = std::int32_t;
using i64 = std::int64_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

enum Check { kAnything = 0, kNoInfinity = 1, kFinite = 2 };  // what an input may hold

enum class Each {
  center_divide,  // (x - a) / b
  multiply_add,   // x * a + b
  threshold,      // x > a ? 1 : 0
  fill            // a where x is NaN
};

// The categories of a column, in ascending order and without NaN.
template <class T>
struct Categories {
  const T* values;
  i64 count;
  i32 nan;           // the code of NaN, or -1
  const i32* table;  // the code for each distance from the first, or null: search
  i64 span;          // the largest distance
};

struct Run {  // of products: out[to + i] = out[from + i] * x[feature]
  i64 to, from, length, feature;
};

constexpr i64 kStrip = 256;  // values of a column worked on at a time
constexpr int kMostDegree = 7;

template <class T>
struct FloatLoops {
  bool (*each)(Each, const T* x, const T* a, const T* b, T* out, i64 n, int check);
  void (*divide_rows)(const T* x, const T* norms, T* out, i64 n, i64 m);
  bool (*products)(const T* x, T* out, i64 m, const Run*, i64 runs);  // one row
  bool (*to_float)(const T* x, float* out, i64 n, int check);
  bool (*ordinary)(const T* x, i64 n, int check);
  void (*bins)(const T* x, const T* edges, i64 count, i32* out);  // kStrip values
};

struct Loops {
  FloatLoops<float> f;
  FloatLoops<double> d;
  // codes[i] of x[i * step], -1 where it is no category
  void (*codes_f)(const float* x, i64 step, i64 n, const Categories<float>&, i32* codes);
  void (*codes_d)(const double* x, i64 step, i64 n, const Categories<double>&, i32* codes);
  void (*codes_i)(const i32* x, i64 step, i64 n, const Categories<i32>&, i32* codes);
  void (*codes_l)(const i64* x, i64 step, i64 n, const Categories<i64>&, i32* codes);
  // The basis functions of a spline that are not zero: weight[j * kStrip + i].
  // knots[j * kStrip + i] are the 2 * degree knots around x[i].
  void (*basis)(const double* x, const double* knots, int degree, double* weight);
  // sum over j of (x - mean)^2 / variance, for one row
  double (*distance)(const double* x, const double* mean, const double* variance, i64 m);
};

extern const Loops kBaseline;
#ifdef TURBOSK_AVX2
extern const Loops kAvx2;
#endif

}  // namespace turbosk
