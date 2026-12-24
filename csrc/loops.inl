// Included by loops.cpp and by a file for each further instruction set, which
// name the table TURBOSK_LOOPS. Nothing from the standard library with code of
// its own in here: the linker could take the version for a newer processor for
// all others.
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE4_1__)
#include <smmintrin.h>
#elif defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#elif defined(TURBOSK_NEON)
#include <arm_neon.h>
#endif

#include "loops.h"

#ifdef _MSC_VER
#define TURBOSK_INLINE __forceinline
#else
#define TURBOSK_INLINE inline __attribute__((always_inline))
#endif

namespace turbosk {
namespace {

#include "simd.inl"

template <class T>
struct std_unsigned;
template <>
struct std_unsigned<i32> {
  using type = u32;
};
template <>
struct std_unsigned<i64> {
  using type = u64;
};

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
bool ordinary_loop(const T* x, i64 n) {
  typename Bits<T>::type bad = 0;
  for (i64 i = 0; i < n; ++i) bad |= odd<T, check>(x[i]);
  return bad == 0;
}

template <class T>
bool ordinary(const T* x, i64 n, int check) {
  return check == kFinite ? ordinary_loop<kFinite>(x, n) : ordinary_loop<kNoInfinity>(x, n);
}

// How many of the edges each x reaches, edge after edge for all x.
template <class T>
bool bins(const T* x, const T* edges, i64 count, T* out, i64 n) {
  typename Bits<T>::type bad = 0;
  for (i64 i = 0; i < n; ++i) {
    bad |= odd<T, kFinite>(x[i]);
    out[i] = T{0};
  }
  for (i64 e = 0; e < count; ++e, edges += n)
    for (i64 i = 0; i < n; ++i) out[i] += x[i] >= edges[i] ? T{1} : T{0};
  return bad == 0;
}

// numpy adds four registers at a time, the last one first, and at the end the
// lanes of its register.
template <int lanes, class T>
void squares_loop(const T* x, i64 n, i64 m, T* sums) {
  for (i64 i = 0; i < n; ++i, x += m) {
    T sum[lanes] = {};
    i64 j = 0;
    for (; j + 4 * lanes <= m; j += 4 * lanes)
      for (int r = 3; r >= 0; --r)
        for (int k = 0; k < lanes; ++k) {
          const T v = x[j + r * lanes + k];
          const T product = v * v;
          sum[k] += product;
        }
    for (; j < m; j += lanes)
      for (int k = 0; k < lanes; ++k) {
        const T v = j + k < m ? x[j + k] : T{0};
        const T product = v * v;
        sum[k] += product;
      }
    if constexpr (lanes == 2) sums[i] = sum[0] + sum[1];
    if constexpr (lanes == 4) sums[i] = (sum[0] + sum[1]) + (sum[2] + sum[3]);
  }
}

template <class T>
void squares(const T* x, i64 n, i64 m, int lanes, T* sums) {
  return lanes == 2 ? squares_loop<2>(x, n, m, sums) : squares_loop<4>(x, n, m, sums);
}

// ---- Rows and columns -------------------------------------------------------

template <class U>
void columns(const U* x, i64 step, i64 n, i64 m, U* out, i64 out_step) {
  i64 j = 0;
  for (; j + 4 <= m; j += 4) {
    i64 i = 0;
    for (; i + 4 <= n; i += 4) turn4(x + i * step + j, step, out + j * out_step + i, out_step);
    for (; i < n; ++i)
      for (i64 k = j; k < j + 4; ++k) out[k * out_step + i] = x[i * step + k];
  }
  for (; j < m; ++j)
    for (i64 i = 0; i < n; ++i) out[j * out_step + i] = x[i * step + j];
}

template <int check>
u32 key_loop(const float* x, u32* out, bool& missing) {
  u32 bad = 0, gone = 0;
  for (i64 i = 0; i < kTile; ++i) {
    const float v = x[i];
    bad |= odd<float, check>(v);
    const u32 b = bits(v + 0.0f);  // one zero
    const u32 none = v != v ? ~0u : 0u;
    gone |= none;
    out[i] = (b ^ (static_cast<u32>(static_cast<i32>(b) >> 31) | 0x80000000u)) | none;
  }
  missing |= gone != 0;
  return bad;
}

template <class T>
bool keys(const T* x, i64 step, i64 n, i64 m, const i32* where, int check, u32* out, bool& missing) {
  float part[4 * kTile];
  u32 bad = 0;
  for (i64 j = 0; j < m; j += 4) {
    const i64 some = m - j < 4 ? m - j : 4;
    i64 i = 0;
    if (some == 4)
      for (; i + 4 <= n; i += 4) turn4_float(x + i * step + j, step, part + i, kTile);
    for (; i < n; ++i)
      for (i64 k = 0; k < some; ++k) part[k * kTile + i] = static_cast<float>(x[i * step + j + k]);
    for (; i < kTile; ++i)
      for (i64 k = 0; k < some; ++k) part[k * kTile + i] = 0.0f;
    for (i64 k = 0; k < some; ++k) {
      const float* const from = part + k * kTile;
      u32* const to = out + where[j + k] * kTile;
      bad |= check == kFinite     ? key_loop<kFinite>(from, to, missing)
             : check == kAnything ? key_loop<kAnything>(from, to, missing)
                                  : key_loop<kNoInfinity>(from, to, missing);
    }
  }
  return bad == 0;
}

// ---- Order ------------------------------------------------------------------

#ifdef __AVX2__
// For each set of four lanes, the 32-bit parts that bring them to the front, and
// the same for each set of eight lanes of a part each, in bytes.
struct Fronts {
  alignas(32) i32 four[16][8];
  alignas(64) u64 eight[256];
  unsigned char count[256];
  constexpr Fronts() : four{}, eight{}, count{} {
    for (int set = 0; set < 16; ++set) {
      int next = 0;
      for (int lane = 0; lane < 4; ++lane)
        if (set >> lane & 1) {
          four[set][next++] = 2 * lane;
          four[set][next++] = 2 * lane + 1;
        }
    }
    for (int set = 0; set < 256; ++set)
      for (int lane = 0; lane < 8; ++lane)
        if (set >> lane & 1) eight[set] |= static_cast<u64>(lane) << 8 * count[set]++;
  }
};
constexpr Fronts kFronts;
#endif

// The values in one of the ranges, to `to`, which has room for eight more.
template <class T>
i64 collect(const T* x, i64 n, i64 ranges, const T* low, const T* high, T* to, i64* below) {
  i64 kept = 0, i = 0;
#ifdef __AVX2__
  constexpr i64 kMost = 32;
  if (ranges <= kMost) {
    if constexpr (sizeof(T) == 8) {
      __m256d l[kMost], h[kMost];
      __m256i under[kMost];
      for (i64 k = 0; k < ranges; ++k) l[k] = _mm256_set1_pd(low[k]), h[k] = _mm256_set1_pd(high[k]), under[k] = _mm256_setzero_si256();
      for (; i + 4 <= n; i += 4) {
        const __m256d v = _mm256_loadu_pd(x + i);
        __m256d in = _mm256_setzero_pd();
        for (i64 k = 0; k < ranges; ++k) {
          const __m256d less = _mm256_cmp_pd(v, l[k], _CMP_LT_OQ);
          under[k] = _mm256_sub_epi64(under[k], _mm256_castpd_si256(less));
          in = _mm256_or_pd(in, _mm256_andnot_pd(less, _mm256_cmp_pd(v, h[k], _CMP_LE_OQ)));
        }
        const int set = _mm256_movemask_pd(in);
        const __m256i order = _mm256_load_si256(reinterpret_cast<const __m256i*>(kFronts.four[set]));
        _mm256_storeu_ps(reinterpret_cast<float*>(to + kept), _mm256_permutevar8x32_ps(_mm256_castpd_ps(v), order));
        kept += kFronts.count[set];
      }
      for (i64 k = 0; k < ranges; ++k) {
        alignas(32) i64 parts[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(parts), under[k]);
        below[k] += parts[0] + parts[1] + parts[2] + parts[3];
      }
    } else {
      __m256 l[kMost], h[kMost];
      __m256i under[kMost];
      for (i64 k = 0; k < ranges; ++k) l[k] = _mm256_set1_ps(low[k]), h[k] = _mm256_set1_ps(high[k]), under[k] = _mm256_setzero_si256();
      for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        __m256 in = _mm256_setzero_ps();
        for (i64 k = 0; k < ranges; ++k) {
          const __m256 less = _mm256_cmp_ps(v, l[k], _CMP_LT_OQ);
          under[k] = _mm256_sub_epi32(under[k], _mm256_castps_si256(less));
          in = _mm256_or_ps(in, _mm256_andnot_ps(less, _mm256_cmp_ps(v, h[k], _CMP_LE_OQ)));
        }
        const int set = _mm256_movemask_ps(in);
        const __m256i order = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(kFronts.eight[set])));
        _mm256_storeu_ps(to + kept, _mm256_permutevar8x32_ps(v, order));
        kept += kFronts.count[set];
      }
      for (i64 k = 0; k < ranges; ++k) {
        alignas(32) i32 parts[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(parts), under[k]);
        for (int p = 0; p < 8; ++p) below[k] += parts[p];
      }
    }
  }
#elif defined(__SSE2__) || defined(_M_X64)
  constexpr i64 kMost = 32;
  if (ranges <= kMost) {
    __m128i under[kMost];
    for (i64 k = 0; k < ranges; ++k) under[k] = _mm_setzero_si128();
    if constexpr (sizeof(T) == 8) {
      __m128d l[kMost], h[kMost];
      for (i64 k = 0; k < ranges; ++k) l[k] = _mm_set1_pd(low[k]), h[k] = _mm_set1_pd(high[k]);
      for (; i + 2 <= n; i += 2) {
        const __m128d v = _mm_loadu_pd(x + i);
        __m128d in = _mm_setzero_pd();
        for (i64 k = 0; k < ranges; ++k) {
          const __m128d less = _mm_cmplt_pd(v, l[k]);
          under[k] = _mm_sub_epi64(under[k], _mm_castpd_si128(less));
          in = _mm_or_pd(in, _mm_andnot_pd(less, _mm_cmple_pd(v, h[k])));
        }
        const int set = _mm_movemask_pd(in);
        _mm_storel_pd(to + kept, v);
        kept += set & 1;
        _mm_storeh_pd(to + kept, v);
        kept += set >> 1;
      }
      for (i64 k = 0; k < ranges; ++k) {
        alignas(16) i64 parts[2];
        _mm_store_si128(reinterpret_cast<__m128i*>(parts), under[k]);
        below[k] += parts[0] + parts[1];
      }
    } else {
      __m128 l[kMost], h[kMost];
      for (i64 k = 0; k < ranges; ++k) l[k] = _mm_set1_ps(low[k]), h[k] = _mm_set1_ps(high[k]);
      for (; i + 4 <= n; i += 4) {
        const __m128 v = _mm_loadu_ps(x + i);
        __m128 in = _mm_setzero_ps();
        for (i64 k = 0; k < ranges; ++k) {
          const __m128 less = _mm_cmplt_ps(v, l[k]);
          under[k] = _mm_sub_epi32(under[k], _mm_castps_si128(less));
          in = _mm_or_ps(in, _mm_andnot_ps(less, _mm_cmple_ps(v, h[k])));
        }
        const int set = _mm_movemask_ps(in);
        _mm_store_ss(to + kept, v);
        kept += set & 1;
        _mm_store_ss(to + kept, _mm_shuffle_ps(v, v, 1));
        kept += set >> 1 & 1;
        _mm_store_ss(to + kept, _mm_movehl_ps(v, v));
        kept += set >> 2 & 1;
        _mm_store_ss(to + kept, _mm_shuffle_ps(v, v, 3));
        kept += set >> 3;
      }
      for (i64 k = 0; k < ranges; ++k) {
        alignas(16) i32 parts[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(parts), under[k]);
        for (int p = 0; p < 4; ++p) below[k] += parts[p];
      }
    }
  }
#endif
  for (; i < n; ++i) {
    const T v = x[i];
    bool in = false;
    for (i64 k = 0; k < ranges; ++k) {
      const bool less = v < low[k];
      below[k] += less;
      in |= !less & (v <= high[k]);
    }
    to[kept] = v;
    kept += in;
  }
  return kept;
}

template <class T>
bool limits(const T* x, i64 n, T& least, T& most, i64& missing) {
  using U = typename Bits<T>::type;
  constexpr int kLanes = 32 / sizeof(T);
  constexpr U kSign = U{1} << (8 * sizeof(U) - 1);
  T low[kLanes], high[kLanes];
  U gone[kLanes] = {}, bad = 0;
  for (int k = 0; k < kLanes; ++k) low[k] = least, high[k] = most;
  i64 i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    U odds[kLanes];
    for (int k = 0; k < kLanes; ++k) {
      const T v = x[i + k];
      low[k] = v < low[k] ? v : low[k];
      high[k] = v > high[k] ? v : high[k];
      gone[k] += v != v ? U{1} : U{0};
      odds[k] = odd<T, kNoInfinity>(v) | (bits(v) == kSign ? ~U{0} : U{0});
    }
    for (int k = 0; k < kLanes; ++k) bad |= odds[k];
  }
  for (int k = 0; k < kLanes; ++k) {
    least = low[k] < least ? low[k] : least;
    most = high[k] > most ? high[k] : most;
    missing += static_cast<i64>(gone[k]);
  }
  for (; i < n; ++i) {
    const T v = x[i];
    least = v < least ? v : least;
    most = v > most ? v : most;
    missing += v != v;
    bad |= odd<T, kNoInfinity>(v) | (bits(v) == kSign ? ~U{0} : U{0});
  }
  return bad == 0;
}

template <int most>
void climb_loop(const double* x, i64 n, const Ladder& ladder, i32* places) {
  const double *const at = ladder.at, first = at[0], last = static_cast<double>(ladder.last);
  for (i64 i = 0; i < n; ++i) {
    const double v = x[i], d = (v - first) * ladder.per;
    i32 k = ladder.cells[static_cast<i64>(d < last ? d : last)];
    for (int s = 0; s < most; ++s) k += at[k + 1] <= v;
    places[i] = k;
  }
}

void climb(const double* x, i64 n, const Ladder& ladder, i32* places) {
  if (ladder.cells) {
    switch (ladder.most) {
      case 0: return climb_loop<0>(x, n, ladder, places);
      case 1: return climb_loop<1>(x, n, ladder, places);
      case 2: return climb_loop<2>(x, n, ladder, places);
      case 3: return climb_loop<3>(x, n, ladder, places);
      case 4: return climb_loop<4>(x, n, ladder, places);
      case 5: return climb_loop<5>(x, n, ladder, places);
      default: return climb_loop<6>(x, n, ladder, places);
    }
  }
  for (i64 i = 0; i < n; ++i) {
    const double v = x[i], *base = ladder.at;
    for (i64 left = ladder.count; left > 1;) {
      const i64 half = left / 2;
      base = base[half] <= v ? base + half : base;
      left -= half;
    }
    places[i] = static_cast<i32>(base - ladder.at);
  }
}

// What numpy.interp makes of x, with `values` for the numbers of the ladder and
// the slopes between them. With `both`, the mean of that and of the same from
// above, which differs where numbers are equal: `lowest` has the value at the
// first of them.
template <bool both>
void interpolate_loop(const double* x, i64 n, const Ladder& ladder, const double* values, const double* slopes, const double* lowest,
                      double* out) {
  const double *const at = ladder.at, first = at[0], last = at[ladder.count - 1];
  const double low = values[0], high = values[ladder.count - 1];
  double held[kTile];
  i32 places[kTile];
  for (i64 i = 0; i < n; ++i) held[i] = x[i] < first ? first : x[i];
  climb(held, n, ladder, places);
  for (i64 i = 0; i < n; ++i) {
    const double v = held[i];
    const i32 k = places[i];
    const double rise = slopes[k] * (v - at[k]), forward = rise + values[k];
    double r = forward, equal = values[k];
    if constexpr (both) {
      const double fall = slopes[k] * (at[k + 1] - v), backward = fall - values[k + 1];
      r = 0.5 * (forward - backward);
      equal = 0.5 * (values[k] + lowest[k]);
    }
    r = v == at[k] ? equal : r;
    r = v >= last ? high : r;
    r = v <= first ? low : r;
    out[i] = v != v ? v : r;
  }
}

void interpolate(const double* x, i64 n, const Ladder& ladder, const double* values, const double* slopes, const double* lowest, bool both,
                 double* out) {
  return both ? interpolate_loop<true>(x, n, ladder, values, slopes, lowest, out)
              : interpolate_loop<false>(x, n, ladder, values, slopes, lowest, out);
}

// ---- Categories -------------------------------------------------------------

// Whole numbers next to each other: the distance from the first is the code.
// Adding `kWhole` leaves it in the last bits of a float.
template <class T>
bool near_codes(const T* x, i64 n, const Categories<T>& c, i32* out) {
  const T first = c.values[0];
  if constexpr (static_cast<T>(0.5) != T{0}) {
    using U = typename Bits<T>::type;
    constexpr T kWhole = sizeof(T) == 8 ? static_cast<T>(4503599627370496.0) : static_cast<T>(8388608.0);
    constexpr U kLast = sizeof(T) == 8 ? static_cast<U>(0xFFFFFFFFu) : static_cast<U>(0x7FFFFFu);
    const T span = static_cast<T>(c.span);
    U missed = 0;
    for (i64 i = 0; i < n; ++i) {
      const T v = x[i], d = v - first;
      const T moved = d + kWhole;
      const T back = (moved - kWhole) + first;
      const U known = ((d >= T{0}) & (d <= span) & (back == v)) ? ~U{0} : U{0};
      missed |= ~known;
      out[i] = static_cast<i32>((bits(moved) & kLast) | ~known);
    }
    return missed == 0;
  } else {
    using U = typename std_unsigned<T>::type;
    U missed = 0;
    for (i64 i = 0; i < n; ++i) {
      const U d = static_cast<U>(x[i]) - static_cast<U>(first);
      const U unknown = d > static_cast<U>(c.span) ? ~U{0} : U{0};
      missed |= unknown;
      out[i] = static_cast<i32>(d | unknown);
    }
    return missed == 0;
  }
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
bool codes(const T* x, i64 n, const Categories<T>& c, i32* out) {
  const T* const values = c.values;
  if (c.count > 0 && c.dense) {
    const bool all = near_codes(x, n, c, out);
    if (!all && c.nan >= 0)
      for (i64 i = 0; i < n; ++i) out[i] = x[i] != x[i] ? c.nan : out[i];
    if (all) return true;
  } else if (c.count == 0) {
    for (i64 i = 0; i < n; ++i) out[i] = x[i] != x[i] ? c.nan : -1;
  } else if (c.table) {
    const T first = values[0];
    for (i64 i = 0; i < n; ++i) {
      const T v = x[i];
      const i32 k = c.table[distance_from(v, first, c.span)];
      out[i] = values[k] == v ? k : v != v ? c.nan : -1;
    }
  } else {
    for (i64 i = 0; i < n; ++i) {
      const T v = x[i];
      const T* base = values;
      for (i64 left = c.count; left > 1;) {  // the last category that is not above v
        const i64 half = left / 2;
        base = base[half] <= v ? base + half : base;
        left -= half;
      }
      out[i] = *base == v ? static_cast<i32>(base - values) : v != v ? c.nan : -1;
    }
  }
  i32 least = 0;
  for (i64 i = 0; i < n; ++i) least = out[i] < least ? out[i] : least;
  return least == 0;
}

// ---- Splines ----------------------------------------------------------------

// The recurrence of Cox and de Boor. `right` and `left` are the distances from
// x to the knots on either side; each weight of the degree before goes to two.
template <int degree>
void basis_loop(const double* x, const double* knots, double* weight) {
  for (i64 i = 0; i < kTile; ++i) weight[i] = 1.0;
  double carried[kTile];
  for (int d = 1; d <= degree; ++d) {
    for (i64 i = 0; i < kTile; ++i) carried[i] = 0.0;
    for (int k = 0; k < d; ++k) {
      const double* low = knots + (degree + k - d) * kTile;
      const double* high = knots + (degree + k) * kTile;
      double* w = weight + k * kTile;
      for (i64 i = 0; i < kTile; ++i) {
        const double share = w[i] / (high[i] - low[i]);
        const double stays = share * (high[i] - x[i]);
        const double moves = share * (x[i] - low[i]);
        w[i] = carried[i] + stays;
        carried[i] = moves;
      }
    }
    std::memcpy(weight + d * kTile, carried, sizeof carried);
  }
  for (i64 i = 0; i < (degree + 1) * kTile; ++i) weight[i] += 0.0;  // no zero with a sign
}

bool basis(const double* x, const double* knots, i64 count, int degree, double* weight, i32* places) {
  const i64 width = count - degree - 1;
  const double first = knots[degree], last = knots[width];
  double values[kTile], near[2 * kMostDegree * kTile];
  u64 bad = 0, at[kTile];
  for (i64 i = 0; i < kTile; ++i) {
    const double v = x[i];
    bad |= odd<double, kFinite>(v);
    values[i] = v < first ? first : v > last ? first : v;
    at[i] = static_cast<u64>(degree);  // knots[at] <= value < knots[at + 1], the last knot included
  }
  if (bad) return false;
  if (width - degree <= 16) {
    for (i64 next = degree + 1; next < width; ++next)
      for (i64 i = 0; i < kTile; ++i) at[i] += values[i] >= knots[next] ? u64{1} : u64{0};
  } else {
    for (i64 i = 0; i < kTile; ++i) {
      const double* base = knots + degree;
      for (i64 left = width - degree; left > 1;) {
        const i64 half = left / 2;
        base = base[half] <= values[i] ? base + half : base;
        left -= half;
      }
      at[i] = static_cast<u64>(base - knots);
    }
  }
  for (int p = 0; p < 2 * degree; ++p) {
    const double* const from = knots - degree + 1 + p;
    double* const to = near + p * kTile;
    for (i64 i = 0; i < kTile; ++i) to[i] = from[at[i]];
  }
  for (i64 i = 0; i < kTile; ++i) places[i] = x[i] < first ? -1 : x[i] > last ? -2 : static_cast<i32>(at[i]);
  switch (degree) {
    case 0: basis_loop<0>(values, near, weight); break;
    case 1: basis_loop<1>(values, near, weight); break;
    case 2: basis_loop<2>(values, near, weight); break;
    case 3: basis_loop<3>(values, near, weight); break;
    case 4: basis_loop<4>(values, near, weight); break;
    case 5: basis_loop<5>(values, near, weight); break;
    case 6: basis_loop<6>(values, near, weight); break;
    default: basis_loop<7>(values, near, weight); break;
  }
  return true;
}

inline double part(const double* x, const double* mean, const double* variance, i64 j) {
  const double d = x[j] - mean[j];
  return d * d / variance[j];
}

void add_distances(const double* x, double mean, double variance, double* sums, i64 n) {
  for (i64 i = 0; i < n; ++i) {
    const double d = x[i] - mean;
    const double square = d * d;
    const double share = square / variance;
    sums[i] += share;
  }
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

// ---- Trees ------------------------------------------------------------------

// The way of eight rows through the first levels: all nodes are compared, and
// the results picked from below. Costs less than to go down as long as the
// levels are few.
template <int levels, int place>
TURBOSK_INLINE U8 under(const Tree& tree, const u32* x) {
  const U8 left = not_above(U8::load(x + tree.starts[place]), U8::all(tree.keys[place]));
  constexpr int kLast = 1 << (levels - 1);
  if constexpr (place >= kLast) {
    return U8::all(tree.below[place - kLast]) + left;
  } else {
    const U8 yes = under<levels, 2 * place>(tree, x);
    return pick(left, yes, under<levels, 2 * place + 1>(tree, x));
  }
}

template <int levels>
void first_levels(const Tree& tree, const u32* x, i64 n, i32* places) {
  for (i64 i = 0; i < n; i += 8) under<levels, 1>(tree, x + i).store(places + i);
}

inline u32 step(const Node* nodes, const u32* x, u32 at) {
  const u32 word = nodes[at].word, key = x[(word & (kFeatures - 1)) * kTile];
  return (word >> 12) + (nodes[at].key < key ? 1u : 0u);
}
inline u32 step(const WideNode* nodes, const u32* x, u32 at) {
  return nodes[at].left + (nodes[at].key < x[static_cast<i64>(nodes[at].feature) * kTile] ? 1u : 0u);
}
inline u32 step_missing(const Node* nodes, const u32* x, u32 at) {
  const u32 word = nodes[at].word, key = x[(word & (kFeatures - 1)) * kTile];
  return (word >> 12) + (key == ~0u ? (word >> 11 & 1) ^ 1 : nodes[at].key < key ? 1u : 0u);
}
inline u32 step_missing(const WideNode* nodes, const u32* x, u32 at) {
  const u32 key = x[static_cast<i64>(nodes[at].feature) * kTile];
  return nodes[at].left + (key == ~0u ? nodes[at].missing_left ^ 1 : nodes[at].key < key ? 1u : 0u);
}

// Eight rows take their steps in turns: while one waits for memory, the
// processor works on the others.
template <bool missing, class N>
void walk(const N* nodes, const Tree& tree, const u32* x, i64 n, i32* places) {
  const auto next = [&](const u32* row, u32 at) {
    if constexpr (missing) return step_missing(nodes, row, at);
    else return step(nodes, row, at);
  };
  const int sure = missing ? 0 : tree.sure;
  for (i64 i = 0; i < n; i += 8) {
    const u32* const r = x + i;
    i32* const to = places + i;
    u32 a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0;
    if (!missing && tree.levels) {
      a = static_cast<u32>(to[0]), b = static_cast<u32>(to[1]), c = static_cast<u32>(to[2]), d = static_cast<u32>(to[3]);
      e = static_cast<u32>(to[4]), f = static_cast<u32>(to[5]), g = static_cast<u32>(to[6]), h = static_cast<u32>(to[7]);
    }
    for (int s = 0; s < sure; ++s) {
      a = next(r, a), b = next(r + 1, b), c = next(r + 2, c), d = next(r + 3, d);
      e = next(r + 4, e), f = next(r + 5, f), g = next(r + 6, g), h = next(r + 7, h);
    }
    if (missing || !tree.flat) {
      for (u32 moved = 1; moved;) {
        const u32 a1 = next(r, a), b1 = next(r + 1, b), c1 = next(r + 2, c), d1 = next(r + 3, d);
        const u32 e1 = next(r + 4, e), f1 = next(r + 5, f), g1 = next(r + 6, g), h1 = next(r + 7, h);
        moved = (a ^ a1) | (b ^ b1) | (c ^ c1) | (d ^ d1) | (e ^ e1) | (f ^ f1) | (g ^ g1) | (h ^ h1);
        a = a1, b = b1, c = c1, d = d1, e = e1, f = f1, g = g1, h = h1;
      }
    }
    to[0] = static_cast<i32>(a), to[1] = static_cast<i32>(b), to[2] = static_cast<i32>(c), to[3] = static_cast<i32>(d);
    to[4] = static_cast<i32>(e), to[5] = static_cast<i32>(f), to[6] = static_cast<i32>(g), to[7] = static_cast<i32>(h);
  }
}

void descend(const Tree& tree, const u32* x, i64 n, bool missing, i32* places) {
  if (missing) return tree.nodes ? walk<true>(tree.nodes, tree, x, n, places) : walk<true>(tree.wide, tree, x, n, places);
  switch (tree.levels) {
    case 0: break;
    case 1: first_levels<1>(tree, x, n, places); break;
    case 2: first_levels<2>(tree, x, n, places); break;
    case 3: first_levels<3>(tree, x, n, places); break;
    case 4: first_levels<4>(tree, x, n, places); break;
    default: first_levels<5>(tree, x, n, places); break;
  }
  if (tree.levels && tree.flat && tree.sure == 0) return;
  tree.nodes ? walk<false>(tree.nodes, tree, x, n, places) : walk<false>(tree.wide, tree, x, n, places);
}

// ---- Neighbours -------------------------------------------------------------

void apart(const double* q, const double* points, i64 step, i64 n, i64 m, double* out) {
#ifdef __AVX2__
  for (i64 i = 0; i < n; i += 4) {
    __m256d sum = _mm256_setzero_pd();
    for (i64 j = 0; j < m; ++j) {
      const __m256d d = _mm256_sub_pd(_mm256_set1_pd(q[j]), _mm256_loadu_pd(points + j * step + i));
      sum = _mm256_add_pd(sum, _mm256_mul_pd(d, d));
    }
    _mm256_storeu_pd(out + i, sum);
  }
#elif defined(__SSE2__) || defined(_M_X64)
  for (i64 i = 0; i < n; i += 4) {
    __m128d a = _mm_setzero_pd(), b = a;
    for (i64 j = 0; j < m; ++j) {
      const __m128d own = _mm_set1_pd(q[j]);
      const double* const p = points + j * step + i;
      const __m128d d = _mm_sub_pd(own, _mm_loadu_pd(p)), e = _mm_sub_pd(own, _mm_loadu_pd(p + 2));
      a = _mm_add_pd(a, _mm_mul_pd(d, d));
      b = _mm_add_pd(b, _mm_mul_pd(e, e));
    }
    _mm_storeu_pd(out + i, a);
    _mm_storeu_pd(out + i + 2, b);
  }
#else
  for (i64 i = 0; i < n; ++i) out[i] = 0.0;
  for (i64 j = 0; j < m; ++j) {
    const double* const p = points + j * step;
    for (i64 i = 0; i < n; ++i) {
      const double d = q[j] - p[i];
      const double square = d * d;
      out[i] += square;
    }
  }
#endif
}

// ---- Targets by category ----------------------------------------------------

#if defined(__SSE2__) || defined(_M_X64)
// All bits set, but for one of eight numbers in each row.
struct Others {
  alignas(32) i64 of[8][8];
  constexpr Others() : of{} {
    for (int k = 0; k < 8; ++k)
      for (int f = 0; f < 8; ++f) of[k][f] = f == k ? 0 : -1;
  }
  const double* but(int fold) const { return reinterpret_cast<const double*>(of[fold]); }
};
constexpr Others kOthers;
#endif

// sums[code][f] of the y in all folds but f, for eight folds, row after row as
// one loop per fold would add them. A zero in place of a y changes no sum: none
// of them is a zero with a sign.
void fold_sums(const u8* codes, const u8* folds, const double* y, i64 n, double* sums) {
#ifdef __AVX2__
  for (i64 i = 0; i < n; ++i) {
    double* const to = sums + 8 * codes[i];
    const double* const mask = kOthers.but(folds[i]);
    const __m256d v = _mm256_set1_pd(y[i]);
    _mm256_store_pd(to, _mm256_add_pd(_mm256_load_pd(to), _mm256_and_pd(v, _mm256_load_pd(mask))));
    _mm256_store_pd(to + 4, _mm256_add_pd(_mm256_load_pd(to + 4), _mm256_and_pd(v, _mm256_load_pd(mask + 4))));
  }
#elif defined(__SSE2__) || defined(_M_X64)
  for (i64 i = 0; i < n; ++i) {
    double* const to = sums + 8 * codes[i];
    const double* const mask = kOthers.but(folds[i]);
    const __m128d v = _mm_set1_pd(y[i]);
    for (int f = 0; f < 8; f += 2) _mm_store_pd(to + f, _mm_add_pd(_mm_load_pd(to + f), _mm_and_pd(v, _mm_load_pd(mask + f))));
  }
#else
  for (i64 i = 0; i < n; ++i) {
    double* const to = sums + 8 * codes[i];
    for (int f = 0; f < 8; ++f) to[f] += f == folds[i] ? 0.0 : y[i];
  }
#endif
}

// The same for the squares of the distances from means[code][f].
void fold_squares(const u8* codes, const u8* folds, const double* y, i64 n, const double* means, double* sums) {
#ifdef __AVX2__
  for (i64 i = 0; i < n; ++i) {
    double* const to = sums + 8 * codes[i];
    const double *const mean = means + 8 * codes[i], *const mask = kOthers.but(folds[i]);
    const __m256d v = _mm256_set1_pd(y[i]);
    const __m256d a = _mm256_sub_pd(v, _mm256_load_pd(mean)), b = _mm256_sub_pd(v, _mm256_load_pd(mean + 4));
    _mm256_store_pd(to, _mm256_add_pd(_mm256_load_pd(to), _mm256_and_pd(_mm256_mul_pd(a, a), _mm256_load_pd(mask))));
    _mm256_store_pd(to + 4, _mm256_add_pd(_mm256_load_pd(to + 4), _mm256_and_pd(_mm256_mul_pd(b, b), _mm256_load_pd(mask + 4))));
  }
#elif defined(__SSE2__) || defined(_M_X64)
  for (i64 i = 0; i < n; ++i) {
    double* const to = sums + 8 * codes[i];
    const double *const mean = means + 8 * codes[i], *const mask = kOthers.but(folds[i]);
    const __m128d v = _mm_set1_pd(y[i]);
    for (int f = 0; f < 8; f += 2) {
      const __m128d d = _mm_sub_pd(v, _mm_load_pd(mean + f));
      _mm_store_pd(to + f, _mm_add_pd(_mm_load_pd(to + f), _mm_and_pd(_mm_mul_pd(d, d), _mm_load_pd(mask + f))));
    }
  }
#else
  for (i64 i = 0; i < n; ++i) {
    double* const to = sums + 8 * codes[i];
    const double* const mean = means + 8 * codes[i];
    for (int f = 0; f < 8; ++f) {
      const double d = y[i] - mean[f];
      const double square = d * d;
      to[f] += f == folds[i] ? 0.0 : square;
    }
  }
#endif
}

// ---- Medians ----------------------------------------------------------------

// Sorts the columns `values` of kTile rows, and the weights with them, in a
// network of comparisons after Batcher: the same steps for all rows.
void sort_rows(double* values, double* weights, i64 m) {
  for (i64 p = 1; p < m; p *= 2)
    for (i64 k = p; k >= 1; k /= 2)
      for (i64 j = k % p; j + k < m; j += 2 * k)
        for (i64 i = 0; i < k && i + j + k < m; ++i) {
          if ((i + j) / (2 * p) != (i + j + k) / (2 * p)) continue;
          double *const a = values + (i + j) * kTile, *const b = values + (i + j + k) * kTile;
          double *const c = weights + (i + j) * kTile, *const d = weights + (i + j + k) * kTile;
          for (i64 r = 0; r < kTile; ++r) {
            const double x = a[r], y = b[r], u = c[r], v = d[r];
            const bool turn = y < x;
            a[r] = turn ? y : x;
            b[r] = turn ? x : y;
            c[r] = turn ? v : u;
            d[r] = turn ? u : v;
          }
        }
}

bool median(double* values, double* weights, i64 m, double margin, double* out, u64* doubtful) {
  sort_rows(values, weights, m);
  double half[kTile], sum[kTile], middle[kTile];
  u64 ties[kTile], near[kTile], open[kTile], any = 0;
  for (i64 r = 0; r < kTile; ++r) half[r] = weights[r];
  for (i64 j = 1; j < m; ++j)
    for (i64 r = 0; r < kTile; ++r) half[r] += weights[j * kTile + r];
  for (i64 r = 0; r < kTile; ++r) half[r] *= 0.5, sum[r] = 0.0, middle[r] = 0.0, ties[r] = 0, near[r] = 0, open[r] = ~u64{0};
  for (i64 j = 0; j < m; ++j) {
    const double *const v = values + j * kTile, *const w = weights + j * kTile;
    const double* const next = j + 1 < m ? v + kTile : v;
    const u64 last = j + 1 == m ? ~u64{0} : 0;
    for (i64 r = 0; r < kTile; ++r) {
      sum[r] = j ? sum[r] + w[r] : w[r];
      const u64 reached = sum[r] >= half[r] ? ~u64{0} : 0;
      middle[r] = (reached & open[r]) != 0 ? v[r] : middle[r];
      open[r] &= ~reached;
      const double off = sum[r] - half[r];
      const u64 close = off <= margin * half[r] && -off <= margin * half[r] ? ~u64{0} : 0;
      const u64 same = v[r] == next[r] ? ~last : 0;
      ties[r] |= same;
      near[r] |= close & ~same;
    }
  }
  for (i64 r = 0; r < kTile; ++r) {
    out[r] = middle[r];
    doubtful[r] = ties[r] & (near[r] | (middle[r] == 0.0 ? ~u64{0} : 0));
    any |= doubtful[r];
  }
  return any == 0;
}

template <class T>
constexpr FloatLoops<T> float_loops() {
  return {each<T>, divide_rows<T>, squares<T>, products<T>, ordinary<T>, bins<T>, keys<T>, collect<T>, limits<T>};
}

}  // namespace

extern const Loops TURBOSK_LOOPS = {
    float_loops<float>(), float_loops<double>(), codes<float>, codes<double>,       codes<i32>, codes<i64>,
    columns<u32>,         columns<u64>,          turn4,        basis,               distance,   add_distances,
    climb,    interpolate,          descend,               apart,        median,
    fold_sums,            fold_squares,
};

}  // namespace turbosk
