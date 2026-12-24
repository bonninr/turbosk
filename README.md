# turbosk

Runs scikit-learn preprocessing and tree predictions in fast loops on all cores. Programs stay as they are, and results are the same bit for bit.

```python
import turbosk
turbosk.install()
```

Status: draft. Tested on Linux x64 with Python 3.13 and scikit-learn 1.10. Needs turbonum.

## What is faster

- **Preprocessing**: `transform` of the encoders (`OrdinalEncoder`, `TargetEncoder`, `OneHotEncoder` with sparse output), the scalers, `KBinsDiscretizer`, `QuantileTransformer`, `PowerTransformer`, `PolynomialFeatures`, `SplineTransformer`, `SimpleImputer`, `Normalizer` and `Binarizer`.
- **Fitting**: `RobustScaler`, `QuantileTransformer`, `PowerTransformer`, `KBinsDiscretizer` (not k-means), `SimpleImputer` (median, most frequent) and the encoders.
- **Predictions**: decision trees, forests, bagging and AdaBoost of trees, gradient boosting, `IsolationForest`, `GaussianNB` and nearest neighbours found in a tree.
- **Labels and scores**: `OrdinalEncoder` and `OneHotEncoder` on arrays of strings, `LabelEncoder`, `classification_report`, and `roc_auc_score` and `average_precision_score` with several classes.

Speed-up over scikit-learn 1.10.0, 200,000 rows of 20 columns, 8 threads on a 4-core Xeon E3-1240 v3 under Linux, median of 5 rounds (`python bench/bench.py`). Geometric mean of all 41 cases: **9.64x**.

| `transform` | Faster |
|---|---|
| QuantileTransformer | 4.53x |
| KBinsDiscretizer | 21.39x |
| KBinsDiscretizer, one-hot | 46.81x |
| OrdinalEncoder | 31.67x |
| OneHotEncoder | 26.34x |
| TargetEncoder | 31.90x |
| PowerTransformer | 12.22x |
| SplineTransformer | 18.60x |
| PolynomialFeatures | 16.62x |
| SimpleImputer | 8.21x |
| StandardScaler | 5.69x |
| MinMaxScaler | 4.30x |
| MaxAbsScaler | 4.34x |
| RobustScaler | 5.68x |
| Normalizer | 5.24x |
| Binarizer | 14.31x |
| geometric mean | **11.93x** |

| `predict` | Faster |
|---|---|
| DecisionTreeRegressor | 5.67x |
| ExtraTreeRegressor | 7.41x |
| RandomForestRegressor | 9.80x |
| RandomForestClassifier | 10.40x |
| ExtraTreesClassifier | 10.48x |
| BaggingRegressor | 44.42x |
| AdaBoostRegressor | 8.07x |
| GradientBoostingRegressor | 6.06x |
| IsolationForest | 9.97x |
| GaussianNB | 8.46x |
| KNeighborsClassifier, tree | 3.63x |
| geometric mean | **8.96x** |

| `fit` | Faster |
|---|---|
| RobustScaler | 8.27x |
| QuantileTransformer | 4.08x |
| KBinsDiscretizer | 5.78x |
| PowerTransformer | 12.10x |
| SimpleImputer, median | 19.95x |
| SimpleImputer, most frequent | 5.83x |
| OrdinalEncoder | 5.95x |
| OneHotEncoder | 6.00x |
| TargetEncoder | 13.99x |
| geometric mean | **8.02x** |

| Other calls | Faster |
|---|---|
| TargetEncoder, fit_transform | 4.40x |
| OrdinalEncoder, strings | 29.07x |
| LabelEncoder, transform | 7.51x |
| classification_report | 13.06x |
| roc_auc_score, 5 classes | 2.60x |
| geometric mean | **8.00x** |

## How it works

Common cases run in C++ loops that do the arithmetic of scikit-learn in the same order, in one pass over `X` that also looks for infinite and missing values. A loop that meets something out of the ordinary hands the call back, so errors and warnings are scikit-learn's own.

- Transforms work on blocks that fit into the first cache. Results larger than 8 MB are written past the caches.
- Trees are arranged with brothers side by side for each call, and eight rows go down a tree together.
- Encoders ask scikit-learn what it makes of each category, then look the values up. A fit sees the different values of each column only.
- Fits that need quantiles sort each column once and leave the formula to numpy.
- `PowerTransformer` takes the logarithms of a column once for the whole search. All logarithms and powers come from numpy's own loops.
- On x86 the loops exist for AVX2 as well, chosen at run time.

All other cases run scikit-learn's own code on threads: transforms and predictions treat the rows of `X` one by one, fits treat the columns one by one.

- Sparse and pandas inputs, subclasses and `copy=False` go to scikit-learn in one piece, and so do small arrays without a loop of their own.
- The configuration of the calling thread (`config_context`) applies to all parts.
- Random numbers are drawn as in one call, and the generator ends in the same state.
- Calls from other threads run in one piece: with `n_jobs` the cores are already taken.
- When a part raises or warns, the call runs again in one piece.
- `StandardScaler.fit`, `SimpleImputer` with the mean, linear models and naive Bayes on counts stay in one piece: the last bits of their sums depend on the shape of the array.
- Text features stay as they are: Python tokenises in one thread.

Random forests with `n_jobs` differ in the last bits from call to call in scikit-learn itself, and still do.

## Test

```
pip install <path to turbonum> .[test]
python -m pytest
```

Building needs a C++20 compiler. `TURBOSK_BASELINE=1` turns the AVX2 loops off.

## Roadmap

- Dense one-hot output and text features with kernels of their own.
