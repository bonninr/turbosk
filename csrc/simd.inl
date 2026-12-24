// Registers under one set of names for each instruction set. Included by
// loops.inl inside of its unnamed namespace: every build of the loops has types
// of its own.

// Eight 32-bit numbers without a sign.
#if defined(__AVX2__)
struct U8 {
  __m256i v;
  static U8 load(const u32* from) { return {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(from))}; }
  static U8 all(u32 x) { return {_mm256_set1_epi32(static_cast<int>(x))}; }
  void store(void* to) const { _mm256_storeu_si256(static_cast<__m256i*>(to), v); }
  friend U8 operator+(U8 a, U8 b) { return {_mm256_add_epi32(a.v, b.v)}; }
  // All bits set where a <= b.
  friend U8 not_above(U8 a, U8 b) { return {_mm256_cmpeq_epi32(_mm256_max_epu32(a.v, b.v), b.v)}; }
  friend U8 pick(U8 mask, U8 yes, U8 no) { return {_mm256_blendv_epi8(no.v, yes.v, mask.v)}; }
};
#elif defined(__SSE2__) || defined(_M_X64)
struct U8 {
  __m128i a, b;
  static U8 load(const u32* from) {
    const auto* at = reinterpret_cast<const __m128i*>(from);
    return {_mm_loadu_si128(at), _mm_loadu_si128(at + 1)};
  }
  static U8 all(u32 x) {
    const __m128i one = _mm_set1_epi32(static_cast<int>(x));
    return {one, one};
  }
  void store(void* to) const {
    auto* at = static_cast<__m128i*>(to);
    _mm_storeu_si128(at, a);
    _mm_storeu_si128(at + 1, b);
  }
  friend U8 operator+(U8 x, U8 y) { return {_mm_add_epi32(x.a, y.a), _mm_add_epi32(x.b, y.b)}; }
#ifdef __SSE4_1__
  friend U8 not_above(U8 x, U8 y) {
    return {_mm_cmpeq_epi32(_mm_max_epu32(x.a, y.a), y.a), _mm_cmpeq_epi32(_mm_max_epu32(x.b, y.b), y.b)};
  }
  friend U8 pick(U8 mask, U8 yes, U8 no) {
    return {_mm_blendv_epi8(no.a, yes.a, mask.a), _mm_blendv_epi8(no.b, yes.b, mask.b)};
  }
#else
  static __m128i least(__m128i x, __m128i y) {  // comparisons have a sign here
    const __m128i top = _mm_set1_epi32(static_cast<int>(0x80000000u)), ones = _mm_set1_epi32(-1);
    return _mm_xor_si128(_mm_cmpgt_epi32(_mm_xor_si128(x, top), _mm_xor_si128(y, top)), ones);
  }
  friend U8 not_above(U8 x, U8 y) { return {least(x.a, y.a), least(x.b, y.b)}; }
  static __m128i one_of(__m128i mask, __m128i yes, __m128i no) {
    return _mm_or_si128(_mm_and_si128(mask, yes), _mm_andnot_si128(mask, no));
  }
  friend U8 pick(U8 mask, U8 yes, U8 no) { return {one_of(mask.a, yes.a, no.a), one_of(mask.b, yes.b, no.b)}; }
#endif
};
#elif defined(TURBOSK_NEON)
struct U8 {
  uint32x4_t a, b;
  static U8 load(const u32* from) { return {vld1q_u32(from), vld1q_u32(from + 4)}; }
  static U8 all(u32 x) { return {vdupq_n_u32(x), vdupq_n_u32(x)}; }
  void store(void* to) const {
    vst1q_u32(static_cast<u32*>(to), a);
    vst1q_u32(static_cast<u32*>(to) + 4, b);
  }
  friend U8 operator+(U8 x, U8 y) { return {vaddq_u32(x.a, y.a), vaddq_u32(x.b, y.b)}; }
  friend U8 not_above(U8 x, U8 y) { return {vcleq_u32(x.a, y.a), vcleq_u32(x.b, y.b)}; }
  friend U8 pick(U8 mask, U8 yes, U8 no) { return {vbslq_u32(mask.a, yes.a, no.a), vbslq_u32(mask.b, yes.b, no.b)}; }
};
#else
struct U8 {
  u32 v[8];
  template <class F>
  static U8 each(F&& f) {
    U8 r;
    for (int k = 0; k < 8; ++k) r.v[k] = f(k);
    return r;
  }
  static U8 load(const u32* from) {
    return each([&](int k) { return from[k]; });
  }
  static U8 all(u32 x) {
    return each([&](int) { return x; });
  }
  void store(void* to) const { std::memcpy(to, v, sizeof v); }
  friend U8 operator+(U8 a, U8 b) {
    return each([&](int k) { return a.v[k] + b.v[k]; });
  }
  friend U8 not_above(U8 a, U8 b) {
    return each([&](int k) { return a.v[k] <= b.v[k] ? ~0u : 0u; });
  }
  friend U8 pick(U8 mask, U8 yes, U8 no) {
    return each([&](int k) { return mask.v[k] ? yes.v[k] : no.v[k]; });
  }
};
#endif

// ---- Rows and columns -------------------------------------------------------

// 4 x 4 numbers of 4 or 8 bytes, from rows `from_step` items apart to rows that
// were columns. The bits stay as they are, whatever the type.
#if defined(__AVX2__)
inline void turn4(const u64* from, i64 from_step, u64* to, i64 to_step) {
  const auto row = [&](i64 k) { return _mm256_loadu_pd(reinterpret_cast<const double*>(from + k * from_step)); };
  const auto put = [&](i64 k, __m256d v) { _mm256_storeu_pd(reinterpret_cast<double*>(to + k * to_step), v); };
  const __m256d a = row(0), b = row(1), c = row(2), d = row(3);
  const __m256d ab = _mm256_unpacklo_pd(a, b), ab1 = _mm256_unpackhi_pd(a, b);
  const __m256d cd = _mm256_unpacklo_pd(c, d), cd1 = _mm256_unpackhi_pd(c, d);
  put(0, _mm256_permute2f128_pd(ab, cd, 0x20));
  put(1, _mm256_permute2f128_pd(ab1, cd1, 0x20));
  put(2, _mm256_permute2f128_pd(ab, cd, 0x31));
  put(3, _mm256_permute2f128_pd(ab1, cd1, 0x31));
}
#elif defined(__SSE2__) || defined(_M_X64)
inline void turn4(const u64* from, i64 from_step, u64* to, i64 to_step) {
  for (i64 i = 0; i < 4; i += 2)
    for (i64 j = 0; j < 4; j += 2) {
      const __m128d a = _mm_loadu_pd(reinterpret_cast<const double*>(from + i * from_step + j));
      const __m128d b = _mm_loadu_pd(reinterpret_cast<const double*>(from + (i + 1) * from_step + j));
      _mm_storeu_pd(reinterpret_cast<double*>(to + j * to_step + i), _mm_unpacklo_pd(a, b));
      _mm_storeu_pd(reinterpret_cast<double*>(to + (j + 1) * to_step + i), _mm_unpackhi_pd(a, b));
    }
}
#elif defined(TURBOSK_NEON)
inline void turn4(const u64* from, i64 from_step, u64* to, i64 to_step) {
  for (i64 i = 0; i < 4; i += 2)
    for (i64 j = 0; j < 4; j += 2) {
      const uint64x2_t a = vld1q_u64(from + i * from_step + j), b = vld1q_u64(from + (i + 1) * from_step + j);
      vst1q_u64(to + j * to_step + i, vzip1q_u64(a, b));
      vst1q_u64(to + (j + 1) * to_step + i, vzip2q_u64(a, b));
    }
}
#else
inline void turn4(const u64* from, i64 from_step, u64* to, i64 to_step) {
  for (i64 i = 0; i < 4; ++i)
    for (i64 j = 0; j < 4; ++j) to[j * to_step + i] = from[i * from_step + j];
}
#endif

#if defined(__SSE2__) || defined(_M_X64)
inline void turn(__m128 a, __m128 b, __m128 c, __m128 d, float* to, i64 to_step) {
  const __m128 ab = _mm_unpacklo_ps(a, b), ab1 = _mm_unpackhi_ps(a, b);
  const __m128 cd = _mm_unpacklo_ps(c, d), cd1 = _mm_unpackhi_ps(c, d);
  _mm_storeu_ps(to, _mm_movelh_ps(ab, cd));
  _mm_storeu_ps(to + to_step, _mm_movehl_ps(cd, ab));
  _mm_storeu_ps(to + 2 * to_step, _mm_movelh_ps(ab1, cd1));
  _mm_storeu_ps(to + 3 * to_step, _mm_movehl_ps(cd1, ab1));
}
inline __m128 four(const float* from) { return _mm_loadu_ps(from); }
inline __m128 four(const double* from) {
#ifdef __AVX2__
  return _mm256_cvtpd_ps(_mm256_loadu_pd(from));
#else
  return _mm_movelh_ps(_mm_cvtpd_ps(_mm_loadu_pd(from)), _mm_cvtpd_ps(_mm_loadu_pd(from + 2)));
#endif
}
// The same, from numbers of either type to float.
template <class T>
inline void turn4_float(const T* from, i64 from_step, float* to, i64 to_step) {
  turn(four(from), four(from + from_step), four(from + 2 * from_step), four(from + 3 * from_step), to, to_step);
}
#elif defined(TURBOSK_NEON)
inline float32x4_t four(const float* from) { return vld1q_f32(from); }
inline float32x4_t four(const double* from) {
  return vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(from)), vld1q_f64(from + 2));
}
template <class T>
inline void turn4_float(const T* from, i64 from_step, float* to, i64 to_step) {
  const float32x4_t a = four(from), b = four(from + from_step), c = four(from + 2 * from_step), d = four(from + 3 * from_step);
  const float32x4x2_t ab = vtrnq_f32(a, b), cd = vtrnq_f32(c, d);
  vst1q_f32(to, vcombine_f32(vget_low_f32(ab.val[0]), vget_low_f32(cd.val[0])));
  vst1q_f32(to + to_step, vcombine_f32(vget_low_f32(ab.val[1]), vget_low_f32(cd.val[1])));
  vst1q_f32(to + 2 * to_step, vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0])));
  vst1q_f32(to + 3 * to_step, vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1])));
}
#else
template <class T>
inline void turn4_float(const T* from, i64 from_step, float* to, i64 to_step) {
  for (i64 i = 0; i < 4; ++i)
    for (i64 j = 0; j < 4; ++j) to[j * to_step + i] = static_cast<float>(from[i * from_step + j]);
}
#endif

inline void turn4(const u32* from, i64 from_step, u32* to, i64 to_step) {
  turn4_float(reinterpret_cast<const float*>(from), from_step, reinterpret_cast<float*>(to), to_step);
}
