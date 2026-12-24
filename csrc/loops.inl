// Included by loops.cpp and loops_avx2.cpp, which name the table TURBOSK_LOOPS.
// Nothing from the standard library with code of its own in here: the linker
// could take the AVX2 version of it for all others.
#include <cstring>

#include "loops.h"

namespace turbosk {
namespace {

template <class T>
struct Bits;
template <>
struct Bits<float> {
  using type = u32;
  static constexpr u32 infinity = 0x7F800000u;
};
template <>
struct Bits<double> {
  using type = u64;
  static constexpr u64 infinity = 0x7FF0000000000000ull;
};

template <class T>
inline typename Bits<T>::type bits(T x) {
  typename Bits<T>::type b;
  std::memcpy(&b, &x, sizeof b);
  return b;
}

// Not zero for a value that `check` does not allow.
template <class T, int check>
inline typename Bits<T>::type odd(T x) {
  using U = typename Bits<T>::type;
  constexpr U infinity = Bits<T>::infinity;
  if constexpr (check == kNoInfinity) return (bits(x) << 1) == (infinity << 1) ? ~U{0} : U{0};
  if constexpr (check == kFinite) return (bits(x) & infinity) == infinity ? ~U{0} : U{0};
  return U{0};
}

template <Each kind, int check, class T>
bool each_loop(const T* x, const T* a, const T* b, T* out, i64 n) {
  typename Bits<T>::type bad = 0;
  for (i64 i = 0; i < n; ++i) {
    const T v = x[i];
    bad |= odd<T, check>(v);
    if constexpr (kind == Each::center_divide) out[i] = (v - a[i]) / b[i];
    if constexpr (kind == Each::multiply_add) {
      const T product = v * a[i];
      out[i] = product + b[i];
    }
    if constexpr (kind == Each::threshold) out[i] = v > a[i] ? T{1} : T{0};
    if constexpr (kind == Each::fill) out[i] = v != v ? a[i] : v;
  }
  return bad == 0;
}

template <Each kind, class T>
bool each_checked(const T* x, const T* a, const T* b, T* out, i64 n, int check) {
  if (check == kFinite) return each_loop<kind, kFinite>(x, a, b, out, n);
  if (check == kNoInfinity) return each_loop<kind, kNoInfinity>(x, a, b, out, n);
  return each_loop<kind, kAnything>(x, a, b, out, n);
}

template <class T>
bool each(Each kind, const T* x, const T* a, const T* b, T* out, i64 n, int check) {
  switch (kind) {
    case Each::center_divide: return each_checked<Each::center_divide>(x, a, b, out, n, check);
    case Each::multiply_add: return each_checked<Each::multiply_add>(x, a, b, out, n, check);
    case Each::threshold: return each_checked<Each::threshold>(x, a, b, out, n, check);
    default: return each_checked<Each::fill>(x, a, b, out, n, check);
  }
}

template <class T>
void divide_rows(const T* x, const T* norms, T* out, i64 n, i64 m) {
  for (i64 i = 0; i < n; ++i, x += m, out += m) {
    const T norm = norms[i];
    for (i64 j = 0; j < m; ++j) out[j] = x[j] / norm;
  }
}

template <class T>
bool products(const T* x, T* out, i64 m, const Run* runs, i64 count) {
  typename Bits<T>::type bad = 0;
  for (i64 j = 0; j < m; ++j) bad |= odd<T, kFinite>(x[j]);
  for (const Run* r = runs; r != runs + count; ++r) {
    const T factor = x[r->feature];
    T* to = out + r->to;
    const T* from = out + r->from;  // `from + length <= to`
    i64 i = 0;
    for (; i + 4 <= r->length; i += 4) {  // no overlap within four
      T part[4];
      for (int k = 0; k < 4; ++k) part[k] = from[i + k] * factor;
      std::memcpy(to + i, part, sizeof part);
    }
    for (; i < r->length; ++i) to[i] = from[i] * factor;
  }
  return bad == 0;
}

template <int check, class T>
bool to_float_loop(const T* x, float* out, i64 n) {
  u32 bad = 0;
  for (i64 i = 0; i < n; ++i) {
    const float v = static_cast<float>(x[i]);
    bad |= odd<float, check>(v);
    out[i] = v;
  }
  return bad == 0;
}

template <class T>
bool to_float(const T* x, float* out, i64 n, int check) {
  if (check == kFinite) return to_float_loop<kFinite>(x, out, n);
  if (check == kNoInfinity) return to_float_loop<kNoInfinity>(x, out, n);
  return to_float_loop<kAnything>(x, out, n);
}

template <int check, class T>
bool ordinary_loop(const T* x, i64 n) {
  typename Bits<T>::type bad = 0;
  for (i64 i = 0; i < n; ++i) bad |= odd<T, check>(x[i]);
  return bad == 0;
}

template <class T>
bool ordinary(const T* x, i64 n, int check) {
  return check == kFinite ? ordinary_loop<kFinite>(x, n) : ordinary_loop<kNoInfinity>(x, n);
}

// How many of the ascending edges are not above x.
template <class T>
void bins(const T* x, const T* edges, i64 count, i32* out) {
  using U = typename Bits<T>::type;
  U found[kStrip] = {};
  for (i64 e = 0; e < count; ++e) {
    const T edge = edges[e];
    for (i64 i = 0; i < kStrip; ++i) found[i] += x[i] >= edge ? U{1} : U{0};
  }
  for (i64 i = 0; i < kStrip; ++i) out[i] = static_cast<i32>(found[i]);
}

template <class T>
inline i64 distance_from(T x, T first, i64 span) {
  if constexpr (static_cast<T>(0.5) != T{0}) {
    const T d = x - first;  // false for NaN
    return static_cast<i64>(d >= T{0} && d <= static_cast<T>(span) ? d : T{0});
  } else {
    const u64 d = static_cast<u64>(static_cast<i64>(x)) - static_cast<u64>(static_cast<i64>(first));
    return d <= static_cast<u64>(span) ? static_cast<i64>(d) : 0;
  }
}

template <class T>
void codes(const T* x, i64 step, i64 n, const Categories<T>& c, i32* out) {
  const T* const values = c.values;
  if (c.count == 0) {
    for (i64 i = 0; i < n; ++i) out[i] = x[i * step] != x[i * step] ? c.nan : -1;
    return;
  }
  if (c.table) {
    const T first = values[0];
    for (i64 i = 0; i < n; ++i) {
      const T v = x[i * step];
      const i32 k = c.table[distance_from(v, first, c.span)];
      out[i] = values[k] == v ? k : v != v ? c.nan : -1;
    }
    return;
  }
  for (i64 i = 0; i < n; ++i) {
    const T v = x[i * step];
    const T* base = values;
    for (i64 left = c.count; left > 1;) {  // the last category that is not above v
      const i64 half = left / 2;
      base = base[half] <= v ? base + half : base;
      left -= half;
    }
    out[i] = *base == v ? static_cast<i32>(base - values) : v != v ? c.nan : -1;
  }
}

// The recurrence of Cox and de Boor. `right` and `left` are the distances from
// x to the knots on either side; each weight of the degree before goes to two.
template <int degree>
void basis_loop(const double* x, const double* knots, double* weight) {
  for (i64 i = 0; i < kStrip; ++i) weight[i] = 1.0;
  double carried[kStrip];
  for (int d = 1; d <= degree; ++d) {
    for (i64 i = 0; i < kStrip; ++i) carried[i] = 0.0;
    for (int k = 0; k < d; ++k) {
      const double* low = knots + (degree + k - d) * kStrip;
      const double* high = knots + (degree + k) * kStrip;
      double* w = weight + k * kStrip;
      for (i64 i = 0; i < kStrip; ++i) {
        const double share = w[i] / (high[i] - low[i]);
        const double stays = share * (high[i] - x[i]);
        const double moves = share * (x[i] - low[i]);
        w[i] = carried[i] + stays;
        carried[i] = moves;
      }
    }
    std::memcpy(weight + d * kStrip, carried, sizeof carried);
  }
}

void basis(const double* x, const double* knots, int degree, double* weight) {
  switch (degree) {
    case 0: return basis_loop<0>(x, knots, weight);
    case 1: return basis_loop<1>(x, knots, weight);
    case 2: return basis_loop<2>(x, knots, weight);
    case 3: return basis_loop<3>(x, knots, weight);
    case 4: return basis_loop<4>(x, knots, weight);
    case 5: return basis_loop<5>(x, knots, weight);
    case 6: return basis_loop<6>(x, knots, weight);
    default: return basis_loop<7>(x, knots, weight);
  }
}

inline double part(const double* x, const double* mean, const double* variance, i64 j) {
  const double d = x[j] - mean[j];
  return d * d / variance[j];
}

// In the order of numpy's sum over a row: eight sums side by side, long rows
// in halves.
double distance(const double* x, const double* mean, const double* variance, i64 m) {
  if (m < 8) {
    double sum = 0.0;
    for (i64 j = 0; j < m; ++j) sum += part(x, mean, variance, j);
    return sum;
  }
  if (m > 128) {
    const i64 half = m / 2 - m / 2 % 8;
    const double low = distance(x, mean, variance, half);
    return low + distance(x + half, mean + half, variance + half, m - half);
  }
  double s[8];
  for (int k = 0; k < 8; ++k) s[k] = part(x, mean, variance, k);
  i64 j = 8;
  for (; j < m - m % 8; j += 8)
    for (int k = 0; k < 8; ++k) s[k] += part(x, mean, variance, j + k);
  double sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
  for (; j < m; ++j) sum += part(x, mean, variance, j);
  return sum;
}

template <class T>
constexpr FloatLoops<T> float_loops() {
  return {each<T>, divide_rows<T>, products<T>, to_float<T>, ordinary<T>, bins<T>};
}

}  // namespace

extern const Loops TURBOSK_LOOPS = {
    float_loops<float>(), float_loops<double>(), codes<float>, codes<double>, codes<i32>, codes<i64>, basis, distance,
};

}  // namespace turbosk
