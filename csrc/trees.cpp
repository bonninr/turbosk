#include "trees.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace turbosk {
namespace {

constexpr i64 kRows = 64, kTogether = 8;
constexpr int kFlat = 6;

template <class T>
T item(const char* at) {
  T value;
  std::memcpy(&value, at, sizeof value);
  return value;
}

float not_above(double x) {
  const float near = static_cast<float>(x);
  return near > x ? std::nextafter(near, -std::numeric_limits<float>::infinity()) : near;
}

}  // namespace

bool Trees::add(const Source& tree) {
  const i64 root = static_cast<i64>(nodes_.size());
  if (tree.count < 1 || root + tree.count > std::numeric_limits<i32>::max()) return false;
  nodes_.resize(static_cast<std::size_t>(root + tree.count));
  values_.resize(static_cast<std::size_t>((root + tree.count) * width_));
  roots_.push_back(root);
  // From the top, brothers side by side and what is below the left one next.
  struct Open {
    i64 from, to;
    int depth;
  };
  std::vector<Open> open{{0, root, 0}};
  int nearest = std::numeric_limits<int>::max(), farthest = 0;
  i64 end = root + 1;
  while (!open.empty()) {
    const auto [from, to, depth] = open.back();
    open.pop_back();
    if (from < 0 || from >= tree.count) return false;
    const i64 left = item<i64>(tree.left + from * tree.left_step), right = item<i64>(tree.right + from * tree.right_step);
    Node& node = nodes_[static_cast<std::size_t>(to)];
    std::copy_n(tree.values + from * width_, width_, values_.begin() + to * width_);
    if (left < 0) {  // the way never leaves a leaf again
      nearest = std::min(nearest, depth);
      farthest = std::max(farthest, depth);
      node = {std::numeric_limits<float>::infinity(), 0, static_cast<i32>(to), 1};
      continue;
    }
    i64 feature = item<i64>(tree.feature + from * tree.feature_step);
    if (feature < 0 || feature >= tree.n_features || end + 2 > root + tree.count) return false;
    if (tree.features) feature = tree.features[feature];
    if (feature < 0) return false;
    columns_ = std::max(columns_, feature + 1);
    node = {not_above(item<double>(tree.threshold + from * tree.threshold_step)), static_cast<i32>(feature),
            static_cast<i32>(end), tree.missing && item<unsigned char>(tree.missing + from * tree.missing_step) ? 1 : 0};
    open.push_back({right, end + 1, depth + 1});
    open.push_back({left, end, depth + 1});
    end += 2;
  }
  flat_.push_back(farthest <= kFlat);
  sure_.push_back(farthest <= kFlat ? farthest : nearest);
  return true;
}

// Some rows take their steps in turns: while one waits for memory, the
// processor works on the others.
void Trees::leaves(const float* x, i64 n, i64 m, bool missing, std::size_t tree, i32* found) const {
  const Node* const nodes = nodes_.data();
  const i64 root = roots_[tree];
  const int sure = sure_[tree];
  const bool flat = flat_[tree] != 0;
  for (i64 at = 0; at < n; at += kTogether) {
    const float* rows = x + at * m;
    const i64 count = std::min(kTogether, n - at);
    i32 places[kTogether];
    std::fill_n(places, kTogether, static_cast<i32>(root));
    i32 moved;
    if (count == kTogether && !missing) {
      for (int step = 0; step < sure; ++step) {
        for (i64 i = 0; i < kTogether; ++i) {
          const Node& node = nodes[places[i]];
          places[i] = node.left + (rows[i * m + node.feature] > node.threshold);
        }
      }
      if (!flat) do {
        moved = 0;
        for (i64 i = 0; i < kTogether; ++i) {
          const Node& node = nodes[places[i]];
          const i32 next = node.left + (rows[i * m + node.feature] > node.threshold);
          moved |= next ^ places[i];
          places[i] = next;
        }
      } while (moved);
    } else {
      do {
        moved = 0;
        for (i64 i = 0; i < count; ++i) {
          const Node& node = nodes[places[i]];
          const float v = rows[i * m + node.feature];
          const i32 next = node.left + (v != v ? !node.missing_left : v > node.threshold);
          moved |= next ^ places[i];
          places[i] = next;
        }
      } while (moved);
    }
    std::copy_n(places, count, found + at);
  }
}

template <class T>
bool Trees::predict(const Loops& loops, const T* x, i64 n, i64 m, Vote vote, int check, double scale, double divisor,
                    double* out, i64 outputs) const {
  const auto& own = [&]() -> const FloatLoops<T>& {
    if constexpr (sizeof(T) == sizeof(float)) return loops.f;
    else return loops.d;
  }();
  const i64 count = trees(), width = width_;
  std::vector<float> rows(static_cast<std::size_t>(kRows * m));
  i32 found[kRows];
  for (i64 at = 0; at < n; at += kRows, x += kRows * m, out += kRows * outputs) {
    const i64 size = std::min(kRows, n - at);
    if (!own.to_float(x, rows.data(), size * m, check)) return false;
    // Without NaN the shorter loop will do. The second look costs little: the
    // rows are in the first cache.
    const bool missing = check != kFinite && !loops.f.to_float(rows.data(), rows.data(), size * m, kFinite);
    if (vote == Vote::add) std::fill_n(out, size * outputs, 0.0);
    for (i64 t = 0; t < count; ++t) {
      leaves(rows.data(), size, m, missing, static_cast<std::size_t>(t), found);
      const double* const values = values_.data();
      switch (vote) {
        case Vote::assign:
          for (i64 i = 0; i < size; ++i) std::copy_n(values + found[i] * width, width, out + i * width);
          break;
        case Vote::add:
          for (i64 i = 0; i < size; ++i)
            for (i64 k = 0; k < width; ++k) out[i * width + k] += values[found[i] * width + k];
          break;
        case Vote::scaled:
          for (i64 i = 0; i < size; ++i) {
            const double share = scale * values[found[i]];
            out[i * outputs + t % outputs] += share;
          }
          break;
        case Vote::columns:
          for (i64 i = 0; i < size; ++i) out[i * count + t] = values[found[i]];
          break;
      }
    }
    if (divisor != 0.0)
      for (i64 i = 0; i < size * outputs; ++i) out[i] /= divisor;
  }
  return true;
}

template bool Trees::predict(const Loops&, const float*, i64, i64, Vote, int, double, double, double*, i64) const;
template bool Trees::predict(const Loops&, const double*, i64, i64, Vote, int, double, double, double*, i64) const;

}  // namespace turbosk
