// Predictions of many decision trees at once.
#pragma once

#include <vector>

#include "loops.h"

namespace turbosk {

enum class Vote {
  assign,  // the values of the only tree
  add,     // all values of each tree, added up
  scaled,  // one value times `scale`, added to what is there in the column of the tree
  columns  // one value per tree, side by side
};

class Trees {
 public:
  explicit Trees(i64 width) : width_(width) {}

  // The arrays of a tree as scikit-learn keeps them, with steps in bytes.
  struct Source {
    const char *left, *right, *feature, *threshold, *missing;
    i64 left_step, right_step, feature_step, threshold_step, missing_step;
    const double* values;  // `width` for each node
    const i64* features;   // the columns the tree was given, or null for all
    i64 count, n_features;
  };
  void add(const Source& source) { sources_.push_back(source); }
  // Arranges the trees added so far. The sources are of no use afterwards.
  bool arrange(int threads);

  i64 width() const { return width_; }
  i64 trees() const { return static_cast<i64>(all_.size()); }
  i64 columns() const { return columns_; }

  // Up to kTile rows, `step` items apart. `keys` has room for `room(m)` numbers.
  // `out` has a row of `outputs` per row of x. A divisor of 0 stands for no
  // division.
  template <class T>
  bool predict(const Loops&, const T* x, i64 step, i64 n, i64 m, Vote, int check, double scale, double divisor, u32* keys,
               double* out, i64 outputs) const;
  std::size_t room(i64 m) const { return static_cast<std::size_t>((static_cast<i64>(used_.size()) + 1) * kTile + m); }

 private:
  struct One {
    std::vector<Node> nodes;
    std::vector<WideNode> wide;
    std::vector<double> values;
    std::vector<u32> keys, below;
    std::vector<i32> starts;
    Tree tree{};
    i64 columns = 0;
  };
  bool build(const Source&, One&) const;
  template <class N>
  bool build(const Source&, One&, std::vector<N>&) const;

  i64 width_, columns_ = 0;
  std::vector<Source> sources_;
  std::vector<One> all_;
  std::vector<i64> used_;   // the features that occur in the trees
  std::vector<i32> place_;  // of each feature among them, or -1
};

}  // namespace turbosk
