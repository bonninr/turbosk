#include "trees.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "pool.h"

namespace turbosk {
namespace {

// Levels beyond the first ones that are gone through without a look at whether
// the rows still move.
constexpr int kFlat = 8;
constexpr int kFirst = 4;  // levels to look up in all branches, if there are more than kTop

template <class T>
T item(const char* at) {
  T value;
  std::memcpy(&value, at, sizeof value);
  return value;
}

// The key of the largest float that is not above x: a float is above both or
// above none.
u32 key_not_above(double x) {
  float near = static_cast<float>(x);
  if (near > x) near = std::nextafter(near, -std::numeric_limits<float>::infinity());
  near += 0.0f;  // one zero
  u32 bits;
  std::memcpy(&bits, &near, sizeof bits);
  return bits ^ (static_cast<u32>(static_cast<i32>(bits) >> 31) | 0x80000000u);
}

void put(Node& node, u32 key, i64 left, i64 feature, bool missing_left) {
  node = {key, static_cast<u32>(left) << 12 | (missing_left ? 1u << 11 : 0u) | static_cast<u32>(feature)};
}
void put(WideNode& node, u32 key, i64 left, i64 feature, bool missing_left) {
  node = {key, static_cast<u32>(left), static_cast<u32>(feature), missing_left ? 1u : 0u};
}
i64 left_of(const Node& node) { return node.word >> 12; }
i64 left_of(const WideNode& node) { return node.left; }
i64 feature_of(const Node& node) { return node.word & (kFeatures - 1); }
i64 feature_of(const WideNode& node) { return node.feature; }

}  // namespace

template <class N>
bool Trees::build(const Source& tree, One& one, std::vector<N>& nodes) const {
  nodes.resize(static_cast<std::size_t>(tree.count));
  one.values.resize(static_cast<std::size_t>(tree.count * width_));
  // From the top, brothers side by side and what is below the left one next.
  struct Open {
    i64 from, to;
    int depth;
  };
  std::vector<Open> open{{0, 0, 0}};
  int farthest = 0;
  i64 end = 1, leaves = 0, depths = 0;
  while (!open.empty()) {
    const auto [from, to, depth] = open.back();
    open.pop_back();
    if (from < 0 || from >= tree.count) return false;
    const i64 left = item<i64>(tree.left + from * tree.step), right = item<i64>(tree.right + from * tree.step);
    N& node = nodes[static_cast<std::size_t>(to)];
    if (left < 0) {  // the way never leaves a leaf again
      std::copy_n(tree.values + from * width_, width_, one.values.begin() + to * width_);
      farthest = std::max(farthest, depth);
      depths += depth;
      ++leaves;
      put(node, ~0u, to, 0, true);
      continue;
    }
    i64 feature = item<i64>(tree.feature + from * tree.step);
    if (feature < 0 || feature >= tree.n_features || end + 2 > tree.count) return false;
    if (tree.features) feature = tree.features[feature];
    if (feature < 0 || feature >= columns_) return false;
    put(node, key_not_above(item<double>(tree.threshold + from * tree.step)), end, place_[static_cast<std::size_t>(feature)],
        item<unsigned char>(tree.missing + from * tree.step));
    open.push_back({right, end + 1, depth + 1});
    open.push_back({left, end, depth + 1});
    end += 2;
  }

  // The first levels once more, for all branches.
  const int levels = farthest <= kTop ? farthest : kFirst;
  if (levels) {
    const std::size_t size = std::size_t{1} << levels;
    std::vector<i64> places(size);
    one.keys.assign(size, ~0u);
    one.starts.assign(size, 0);
    one.below.assign(size / 2, 0);
    for (std::size_t k = 1; k < size; ++k) {
      const i64 at = places[k];
      const N& node = nodes[static_cast<std::size_t>(at)];
      const bool leaf = left_of(node) == at;
      one.keys[k] = node.key;
      one.starts[k] = static_cast<i32>(feature_of(node) * kTile);
      if (k < size / 2) {
        places[2 * k] = left_of(node);
        places[2 * k + 1] = leaf ? at : left_of(node) + 1;
      } else {
        one.below[k - size / 2] = static_cast<u32>(left_of(node)) + 1;
      }
    }
  }
  const int rest = farthest - levels;
  one.tree.levels = levels;
  one.tree.flat = rest <= kFlat;
  one.tree.sure = one.tree.flat ? rest : std::max(0, static_cast<int>(depths / leaves) - levels);
  return true;
}

bool Trees::build(const Source& source, One& one) const {
  if (source.count < 1 || source.count > std::numeric_limits<i32>::max()) return false;
  const bool narrow = source.count <= kPlaces && static_cast<i64>(used_.size()) <= kFeatures;
  const bool built = narrow ? build(source, one, one.nodes) : build(source, one, one.wide);
  one.tree.nodes = narrow ? one.nodes.data() : nullptr;
  one.tree.wide = narrow ? nullptr : one.wide.data();
  one.tree.keys = one.keys.data();
  one.tree.starts = one.starts.data();
  one.tree.below = one.below.data();
  return built;
}

bool Trees::arrange(int threads) {
  // The features in use get numbers without gaps.
  std::vector<char> seen;
  for (const Source& tree : sources_) {
    for (i64 k = 0; k < tree.count; ++k) {
      i64 feature = item<i64>(tree.feature + k * tree.step);
      if (feature < 0) continue;  // a leaf
      if (feature >= tree.n_features) return false;
      if (tree.features) feature = tree.features[feature];
      if (feature < 0) return false;
      if (feature >= static_cast<i64>(seen.size())) seen.resize(static_cast<std::size_t>(feature + 1));
      seen[static_cast<std::size_t>(feature)] = 1;
    }
  }
  columns_ = static_cast<i64>(seen.size());
  place_.assign(seen.size(), -1);
  for (std::size_t j = 0; j < seen.size(); ++j)
    if (seen[j]) {
      place_[j] = static_cast<i32>(used_.size());
      used_.push_back(static_cast<i64>(j));
    }
  all_.resize(sources_.size());
  const bool built = share(static_cast<i64>(sources_.size()), 1, threads, [&](i64 lo, i64 hi) {
    for (i64 k = lo; k < hi; ++k)
      if (!build(sources_[static_cast<std::size_t>(k)], all_[static_cast<std::size_t>(k)])) return false;
    return true;
  });
  sources_.clear();
  return built;
}

// The leaves of n rows of m floats, some rows at a time: while the memory
// looks for the node of one, the others go on.
bool Trees::walk(const Source& tree, const float* x, i64 n, i64 m, i32* places) {
  constexpr i64 kSome = 8;
  for (i64 at = 0; at < n; at += kSome) {
    const i64 size = std::min(kSome, n - at);
    i64 place[kSome] = {};
    bool moved = true;
    for (i64 depth = 0; moved; ++depth) {
      if (depth > tree.count) return false;  // in a circle
      moved = false;
      for (i64 k = 0; k < size; ++k) {
        const i64 down = place[k] * tree.step, left = item<i64>(tree.left + down);
        if (left < 0) continue;
        i64 feature = item<i64>(tree.feature + down);
        if (feature < 0 || feature >= tree.n_features) return false;
        if (tree.features) feature = tree.features[feature];
        if (feature < 0 || feature >= m) return false;
        const float v = x[(at + k) * m + feature];
        const i64 right = item<i64>(tree.right + down);
        i64 next = v <= item<double>(tree.threshold + down) ? left : right;
        if (v != v) next = item<unsigned char>(tree.missing + down) ? left : right;
        if (next < 0 || next >= tree.count) return false;
        place[k] = next;
        moved = true;
      }
    }
    for (i64 k = 0; k < size; ++k) places[at + k] = static_cast<i32>(place[k]);
  }
  return true;
}

template <class T>
bool Trees::predict(const Loops& loops, const T* x, i64 step, i64 n, i64 m, Vote vote, int check, double scale, double divisor,
                    u32* keys, double* out, i64 outputs) const {
  const auto& own = [&]() -> const FloatLoops<T>& {
    if constexpr (sizeof(T) == sizeof(float)) return loops.f;
    else return loops.d;
  }();
  bool missing = false;
  const bool arranged = !all_.empty();
  float* const floats = reinterpret_cast<float*>(keys);
  if (arranged) {
    // Unused features end up in the last column: they still have to be ordinary.
    i32* const where = reinterpret_cast<i32*>(keys + (used_.size() + 1) * kTile);
    for (i64 j = 0; j < m; ++j) {
      const i32 place = j < columns_ ? place_[static_cast<std::size_t>(j)] : -1;
      where[j] = place < 0 ? static_cast<i32>(used_.size()) : place;
    }
    if (!own.keys(x, step, n, m, where, check, keys, missing)) return false;
  } else {
    for (i64 i = 0; i < n; ++i) {
      if (!own.ordinary(x + i * step, m, check)) return false;
      for (i64 j = 0; j < m; ++j) floats[i * m + j] = static_cast<float>(x[i * step + j]);
    }
  }
  if (vote == Vote::add) std::fill_n(out, n * outputs, 0.0);
  const i64 width = width_, count = trees();
  alignas(64) i32 found[kTile];
  double* const whole = out;
  std::vector<double> apart(vote == Vote::add && !parts_.empty() ? static_cast<std::size_t>(n * outputs) : 0);
  std::size_t next = 0;
  const auto join = [&] {
    if (out != whole)
      for (i64 i = 0; i < n * outputs; ++i) whole[i] += out[i];
  };
  for (i64 t = 0; t < count; ++t) {
    if (!apart.empty() && next < parts_.size() && parts_[next] == t) {
      join();
      out = apart.data();
      std::fill_n(out, n * outputs, 0.0);
      ++next;
    }
    const double* values;
    if (arranged) {
      const One& one = all_[static_cast<std::size_t>(t)];
      loops.descend(one.tree, keys, n, missing, found);
      values = one.values.data();
    } else {
      const Source& tree = sources_[static_cast<std::size_t>(t)];
      if (!walk(tree, floats, n, m, found)) return false;
      values = tree.values;
    }
    switch (vote) {
      case Vote::assign:
        for (i64 i = 0; i < n; ++i) std::copy_n(values + found[i] * width, width, out + i * width);
        break;
      case Vote::add:
        if (width == 1) {
          for (i64 i = 0; i < n; ++i) out[i] += values[found[i]];
        } else if (width == 2) {
          for (i64 i = 0; i < n; ++i) {
            const double* const more = values + 2 * static_cast<i64>(found[i]);
            out[2 * i] += more[0];
            out[2 * i + 1] += more[1];
          }
        } else {
          for (i64 i = 0; i < n; ++i)
            for (i64 k = 0; k < width; ++k) out[i * width + k] += values[found[i] * width + k];
        }
        break;
      case Vote::scaled: {
        double* const to = out + t % outputs;
        for (i64 i = 0; i < n; ++i) {
          const double share = scale * values[found[i]];
          to[i * outputs] += share;
        }
        break;
      }
      case Vote::columns:
        for (i64 i = 0; i < n; ++i) out[i * count + t] = values[found[i]];
        break;
    }
  }
  join();
  out = whole;
  if (divisor != 0.0)
    for (i64 i = 0; i < n * outputs; ++i) out[i] /= divisor;
  return true;
}

template bool Trees::predict(const Loops&, const float*, i64, i64, i64, Vote, int, double, double, u32*, double*, i64) const;
template bool Trees::predict(const Loops&, const double*, i64, i64, i64, Vote, int, double, double, u32*, double*, i64) const;

}  // namespace turbosk
