// Predictions of many decision trees at once.
#pragma once

#include <vector>

#include "loops.h"

namespace turbosk {

struct Node {
  float threshold;  // the largest float that is not above the original
  i32 feature;
  i32 left;          // the right child comes next; a leaf points to itself
  i32 missing_left;  // where NaN goes
};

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
  bool add(const Source&);

  i64 width() const { return width_; }
  i64 trees() const { return static_cast<i64>(roots_.size()); }
  i64 columns() const { return columns_; }

  // `out` has a row of `outputs` per row of x. A divisor of 0 stands for no
  // division.
  template <class T>
  bool predict(const Loops&, const T* x, i64 n, i64 m, Vote, int check, double scale, double divisor,
               double* out, i64 outputs) const;

 private:
  void leaves(const float* x, i64 n, i64 m, bool missing, std::size_t tree, i32* found) const;

  i64 width_, columns_ = 0;
  std::vector<Node> nodes_;
  std::vector<double> values_;
  std::vector<i64> roots_;
  std::vector<int> sure_;  // steps in each tree that need no look at whether they still lead on
  std::vector<char> flat_;  // whether no way in the tree is longer than that
};

}  // namespace turbosk
