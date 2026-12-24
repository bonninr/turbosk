// The inner loops of turbosk, on pieces that fit into the first cache.
// loops.inl holds them once; it is compiled for the baseline of the platform
// and for the instruction sets listed at the end.
//
// The arithmetic is that of scikit-learn, operation by operation, so the bits
// are the same. Loops that return bool say whether the values were ordinary.
#pragma once

#include <cstdint>

namespace turbosk {

using i32 = std::int32_t;
using i64 = std::int64_t;
using u8 = std::uint8_t;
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
  bool dense;        // whole numbers without gaps: the distance is the code
};

struct Run {  // of products: out[to + i] = out[from + i] * x[feature]
  i64 to, from, length, feature;
};

// Numbers in ascending order, with a table that leads close to the last one not
// above a value: `cells` has the place for each step of 1 / `per` from the
// first on, which is at most `most` too low.
struct Ladder {
  const double* at;  // `count` numbers, then infinity
  i64 count;
  const i32* cells;
  i64 last;  // cell
  double per;
  int most;
};

constexpr i64 kTile = 128;  // rows that are turned into columns at a time
constexpr int kMostDegree = 7;

// A node takes half as much memory as a double and its place: more of a forest
// stays in the first caches. A key is a float with its bits arranged so that
// they compare as whole numbers; NaN comes last.
struct Node {
  u32 key;   // of the threshold; for a leaf the largest, which nothing exceeds
  u32 word;  // left child << 12 | NaN goes left << 11 | feature; the right child comes next
};
struct WideNode {  // where the numbers do not fit
  u32 key, left, feature;
  u32 missing_left;
};
constexpr i64 kFeatures = 1 << 11, kPlaces = 1 << 20;
constexpr int kTop = 5;  // levels, at most, that are looked up in all branches at once

// A tree in one piece. The first levels are repeated as a full tree, in the
// order of a heap: the children of k are 2 * k and 2 * k + 1. A leaf above its
// end leads left to itself.
struct Tree {
  const Node* nodes;      // or null
  const WideNode* wide;
  const u32* keys;        // of 2 ^ levels places in the heap
  const i32* starts;      // feature * kTile for each of them
  const u32* below;       // the place after the left child, for the 2 ^ (levels - 1) last ones
  int levels;
  int sure;               // steps after them that need no look at whether they lead on
  bool flat;              // whether these are all
};

template <class T>
struct FloatLoops {
  bool (*each)(Each, const T* x, const T* a, const T* b, T* out, i64 n, int check);
  void (*divide_rows)(const T* x, const T* norms, T* out, i64 n, i64 m);
  // Sums of the squares of each row, `lanes` numbers side by side as numpy adds them up.
  void (*squares)(const T* x, i64 n, i64 m, int lanes, T* sums);
  bool (*products)(const T* x, T* out, i64 m, const Run*, i64 runs);  // one row
  bool (*ordinary)(const T* x, i64 n, int check);
  // How many of `count` edges each finite x reaches; edges[e * n + i] are for x[i].
  bool (*bins)(const T* x, const T* edges, i64 count, T* out, i64 n);
  // Up to kTile rows, `step` items apart, as columns of kTile keys of floats,
  // with column j in place where[j].
  // `missing`: whether there is NaN.
  bool (*keys)(const T* x, i64 step, i64 n, i64 m, const i32* where, int check, u32* out, bool& missing);
  // Writes the x in one of the ranges [low, high] to `to` and counts those below
  // each of them. Returns how many it wrote; there has to be room for 8 more.
  i64 (*collect)(const T* x, i64 n, i64 ranges, const T* low, const T* high, T* to, i64* below);
  // Least and largest value and the number of NaN; whether a zero has a sign or a value is infinite.
  bool (*limits)(const T* x, i64 n, T& least, T& most, i64& missing);
};

struct Loops {
  FloatLoops<float> f;
  FloatLoops<double> d;
  // The code of each x, -1 where it is no category. Returns whether all were found.
  bool (*codes_f)(const float* x, i64 n, const Categories<float>&, i32* codes);
  bool (*codes_d)(const double* x, i64 n, const Categories<double>&, i32* codes);
  bool (*codes_i)(const i32* x, i64 n, const Categories<i32>&, i32* codes);
  bool (*codes_l)(const i64* x, i64 n, const Categories<i64>&, i32* codes);
  // n rows of m items, `step` apart, as m rows of n items, `out_step` apart.
  void (*columns_4)(const u32* x, i64 step, i64 n, i64 m, u32* out, i64 out_step);
  void (*columns_8)(const u64* x, i64 step, i64 n, i64 m, u64* out, i64 out_step);
  void (*turn_8)(const u64* x, i64 step, u64* out, i64 out_step);  // 4 rows of 4
  // The basis functions of a spline that are not zero for kTile values,
  // weight[j * kTile + i], and the last knot not above x[i]: -1 or -2 for x
  // below or above the inner knots.
  bool (*basis)(const double* x, const double* knots, i64 count, int degree, double* weight, i32* places);
  // sum over j of (x - mean)^2 / variance, for one row
  double (*distance)(const double* x, const double* mean, const double* variance, i64 m);
  // The part of one column for n rows, added to `sums`.
  void (*add_distances)(const double* x, double mean, double variance, double* sums, i64 n);
  // The place in the ladder of each x, which is not below its first number.
  void (*climb)(const double* x, i64 n, const Ladder&, i32* places);
  // numpy.interp for up to kTile values, or with `both` the mean from both sides.
  void (*interpolate)(const double* x, i64 n, const Ladder&, const double* values, const double* slopes, const double* lowest, bool both,
                      double* out);
  // The leaf of each of n rows of keys in columns. n is rounded up to 8.
  void (*descend)(const Tree&, const u32* keys, i64 n, bool missing, i32* places);
  // Squared distances of q from `n` points in columns that are `step` apart, a multiple of 4.
  void (*apart)(const double* q, const double* points, i64 step, i64 n, i64 m, double* out);
  // The first of m values in ascending order, in columns of kTile rows, where
  // the sum of the weights so far reaches half of it all. The arrays are sorted
  // on the way. Returns false with some rows marked where equal values, whose
  // order is open, could lead elsewhere.
  bool (*median)(double* values, double* weights, i64 m, double margin, double* out, u64* doubtful);
  // By code and for eight folds, all y but those of the fold added up, and the
  // squares of their distances from `means`. The tables start a cache line.
  void (*fold_sums)(const u8* codes, const u8* folds, const double* y, i64 n, double* sums);
  void (*fold_squares)(const u8* codes, const u8* folds, const double* y, i64 n, const double* means, double* sums);
};

extern const Loops kBaseline;
#ifdef TURBOSK_AVX2
extern const Loops kAvx2;
#endif
#ifdef TURBOSK_SSE4
extern const Loops kSse4;
#endif
#ifdef TURBOSK_NEON_LOOPS
extern const Loops kNeon;
#endif

}  // namespace turbosk
