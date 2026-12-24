# turbosk

Runs scikit-learn preprocessing and tree predictions on all cores. Programs stay as they are, and results are the same bit for bit.

```python
import turbosk
turbosk.install()
```

Status: draft. Tested on Windows x64 with Python 3.13 and scikit-learn 1.10. Needs turbonum.

## What is faster

- **Preprocessing**: `transform` of the encoders (`OrdinalEncoder`, `TargetEncoder`, `OneHotEncoder` with sparse output), the scalers, `KBinsDiscretizer`, `QuantileTransformer`, `PowerTransformer`, `PolynomialFeatures`, `SplineTransformer`, `SimpleImputer`, `Normalizer` and `Binarizer`.
- **Fitting**: `RobustScaler`, `QuantileTransformer`, `PowerTransformer`, `KBinsDiscretizer` (not k-means), `SimpleImputer` (median, most frequent) and the encoders.
- **Predictions**: decision trees, forests, bagging and AdaBoost of trees, gradient boosting, `IsolationForest`, `GaussianNB` and nearest neighbours found in a tree.
- **Labels and scores**: `OrdinalEncoder` and `OneHotEncoder` on arrays of strings, `LabelEncoder`, `classification_report`, and `roc_auc_score` and `average_precision_score` with several classes.

Speed-up over scikit-learn 1.10.0, 200,000 rows of 20 columns, 8 threads on 8 cores, median of 5 rounds (`python bench/bench.py`). CPU load of other programs before the run: 7% for `transform`, 20% for `predict`, 100% for `fit` and the other calls.

| `transform` | Faster |
|---|---|
| QuantileTransformer | 4.13x |
| KBinsDiscretizer | 2.95x |
| KBinsDiscretizer, one-hot | 2.46x |
| OrdinalEncoder | 3.43x |
| OneHotEncoder | 2.32x |
| TargetEncoder | 3.67x |
| PowerTransformer | 3.07x |
| SplineTransformer | 1.54x |
| PolynomialFeatures | 1.63x |
| SimpleImputer | 1.72x |
| StandardScaler | 1.76x |
| MinMaxScaler | 1.61x |
| MaxAbsScaler | 1.71x |
| RobustScaler | 1.48x |
| Normalizer | 1.52x |
| Binarizer | 2.81x |
| geometric mean | **2.22x** |

| `predict` | Faster |
|---|---|
| DecisionTreeRegressor | 2.17x |
| ExtraTreeRegressor | 2.43x |
| RandomForestRegressor | 4.05x |
| RandomForestClassifier | 4.05x |
| ExtraTreesClassifier | 4.47x |
| BaggingRegressor | 4.80x |
| AdaBoostRegressor | 3.12x |
| GradientBoostingRegressor | 3.70x |
| IsolationForest | 4.85x |
| GaussianNB | 2.44x |
| KNeighborsClassifier, tree | 3.82x |
| geometric mean | **3.50x** |

| `fit` | Faster |
|---|---|
| RobustScaler | 2.64x |
| QuantileTransformer | 1.31x |
| KBinsDiscretizer | 2.45x |
| PowerTransformer | 2.60x |
| SimpleImputer, median | 3.96x |
| SimpleImputer, most frequent | 2.99x |
| OrdinalEncoder | 2.91x |
| OneHotEncoder | 2.79x |
| TargetEncoder | 3.69x |
| geometric mean | **2.71x** |

| Other calls | Faster |
|---|---|
| TargetEncoder, fit_transform | 2.14x |
| OrdinalEncoder, strings | 1.90x |
| LabelEncoder, transform | 2.07x |
| classification_report | 1.44x |
| roc_auc_score, 5 classes | 2.16x |
| geometric mean | **1.92x** |

## How it works

Transforms and predictions treat the rows of `X` one by one, fits treat the columns one by one. Each thread runs scikit-learn's own code on some of them.

- Sparse and pandas inputs, subclasses, `copy=False` and small arrays go to scikit-learn in one piece.
- The configuration of the calling thread (`config_context`) applies to all parts.
- Random numbers are drawn as in one call, and the generator ends in the same state.
- Calls from other threads run in one piece: with `n_jobs` the cores are already taken.
- When a part raises or warns, the call runs again in one piece.
- Scalers go through `X` in pieces that fit into the cache.
- Gradient boosting adds its trees up through `tree_.predict`, which lets the threads run side by side.
- `StandardScaler.fit`, `SimpleImputer` with the mean, linear models and naive Bayes on counts stay in one piece: the last bits of their sums depend on the shape of the array.
- Text features stay as they are: Python tokenises in one thread.

Random forests with `n_jobs` differ in the last bits from call to call in scikit-learn itself, and still do.

## Test

```
pip install <path to turbonum> .[test]
python -m pytest
```

## Roadmap

- Dense one-hot output and text features with kernels of their own.
