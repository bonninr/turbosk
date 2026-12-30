# turbosk

[![Wheels](https://github.com/bonninr/turbosk/actions/workflows/wheels.yml/badge.svg)](https://github.com/bonninr/turbosk/actions/workflows/wheels.yml) [![Release](https://img.shields.io/github/v/release/bonninr/turbosk)](https://github.com/bonninr/turbosk/releases) [![BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

turbosk runs scikit-learn preprocessing and tree predictions in fast loops on all cores. Programs stay as they are, and results are the same bit for bit. Training of models is scikit-learn's own code.

| Measured on 12 cores | Against scikit-learn |
|---|---|
| 41 single calls on 200,000 rows, geometric mean | **37.71x** |

A whole program that trains a forest gains less, **1.51x** to **3.82x** with 24 threads: see [Speed](#speed).

## Install

```
pip install --find-links https://github.com/bonninr/turbosk/releases/expanded_assets/v0.1.0 \
    --find-links https://github.com/bonninr/turbonum/releases/expanded_assets/v0.1.0 \
    turbosk==0.1.0 turbonum==0.1.0
```

Wheels for Python 3.12 to 3.15 on Linux (x86-64, ARM64), Windows (x86-64, ARM64) and macOS (Intel, Apple silicon). Needs scikit-learn 1.10 and [turbonum](https://github.com/bonninr/turbonum). From source, with a C++20 compiler: `pip install git+https://github.com/bonninr/turbosk`, after the same for turbonum.

## Use

```python
import turbosk
turbosk.install()
```

## What is faster

- **Preprocessing**: `transform` of the encoders (`OrdinalEncoder`, `TargetEncoder`, `OneHotEncoder`), the scalers, `KBinsDiscretizer`, `QuantileTransformer`, `PowerTransformer`, `PolynomialFeatures`, `SplineTransformer`, `SimpleImputer`, `Normalizer` and `Binarizer`.
- **Fitting**: `StandardScaler`, `RobustScaler`, `QuantileTransformer`, `PowerTransformer`, `KBinsDiscretizer` (not k-means), `SimpleImputer` (mean, median, most frequent) and the encoders, with `TargetEncoder.fit_transform`.
- **Predictions**: decision trees, forests, bagging and AdaBoost of trees, gradient boosting, `IsolationForest`, `GaussianNB` and nearest neighbours found in a tree.
- **Data frames**: all of these, for frames of numbers. The encoders take frames with columns of any kind: text, numbers, categories, booleans, with missing values. `ColumnTransformer` takes the columns out of a frame once and puts the results together on all cores.
- **Labels and scores**: `OrdinalEncoder` and `OneHotEncoder` on arrays of strings, `LabelEncoder`, `classification_report`, and `roc_auc_score` and `average_precision_score` with several classes.

## Speed

Speed-up over scikit-learn 1.10.0, 200,000 rows of 20 columns, 23 threads on a 12-core AMD Ryzen 9 3900X under Linux, median of 5 rounds (`python bench/bench.py`). Geometric mean of all 41 cases: **37.71x**.

<details>
<summary>16 transforms</summary>

| `transform` | scikit-learn, ms | turbosk, ms | Faster |
|---|---|---|---|
| QuantileTransformer | 536.22 | 2.71 | 197.72x |
| KBinsDiscretizer | 90.03 | 0.88 | 102.22x |
| KBinsDiscretizer, one-hot | 233.32 | 1.72 | 135.78x |
| OrdinalEncoder | 174.82 | 1.36 | 128.61x |
| OneHotEncoder | 198.53 | 1.85 | 107.53x |
| TargetEncoder | 177.24 | 1.20 | 147.41x |
| PowerTransformer | 251.51 | 6.40 | 39.27x |
| SplineTransformer | 115.95 | 2.04 | 56.92x |
| PolynomialFeatures | 77.65 | 1.99 | 39.12x |
| SimpleImputer | 19.41 | 1.18 | 16.39x |
| StandardScaler | 9.98 | 1.19 | 8.36x |
| MinMaxScaler | 10.05 | 0.98 | 10.23x |
| MaxAbsScaler | 6.77 | 1.00 | 6.74x |
| RobustScaler | 9.99 | 0.98 | 10.19x |
| Normalizer | 10.48 | 0.91 | 11.55x |
| Binarizer | 40.17 | 0.92 | 43.79x |
| geometric mean | | | **38.57x** |

</details>

<details>
<summary>11 predictions</summary>

| `predict` | scikit-learn, ms | turbosk, ms | Faster |
|---|---|---|---|
| DecisionTreeRegressor | 8.01 | 0.34 | 23.25x |
| ExtraTreeRegressor | 13.79 | 0.36 | 37.78x |
| RandomForestRegressor | 79.39 | 1.30 | 60.85x |
| RandomForestClassifier | 82.50 | 1.56 | 52.95x |
| ExtraTreesClassifier | 72.09 | 1.55 | 46.44x |
| BaggingRegressor | 217.74 | 1.32 | 165.09x |
| AdaBoostRegressor | 91.65 | 1.06 | 86.18x |
| GradientBoostingRegressor | 38.23 | 0.92 | 41.62x |
| IsolationForest | 68.00 | 1.40 | 48.71x |
| GaussianNB | 36.28 | 0.86 | 42.16x |
| KNeighborsClassifier, tree | 112.26 | 3.38 | 33.17x |
| geometric mean | | | **50.52x** |

</details>

<details>
<summary>9 fits</summary>

| `fit` | scikit-learn, ms | turbosk, ms | Faster |
|---|---|---|---|
| RobustScaler | 121.23 | 3.33 | 36.38x |
| QuantileTransformer | 20.13 | 1.57 | 12.81x |
| KBinsDiscretizer | 103.58 | 4.52 | 22.90x |
| PowerTransformer | 649.81 | 22.83 | 28.46x |
| SimpleImputer, median | 97.63 | 1.43 | 68.20x |
| SimpleImputer, most frequent | 49.74 | 1.81 | 27.50x |
| OrdinalEncoder | 25.70 | 1.40 | 18.30x |
| OneHotEncoder | 25.73 | 1.41 | 18.31x |
| TargetEncoder | 214.96 | 3.73 | 57.55x |
| geometric mean | | | **28.13x** |

</details>

<details>
<summary>5 other calls</summary>

| Other calls | scikit-learn, ms | turbosk, ms | Faster |
|---|---|---|---|
| TargetEncoder, fit_transform | 305.20 | 12.32 | 24.78x |
| OrdinalEncoder, strings | 95.48 | 1.21 | 79.04x |
| LabelEncoder, transform | 6.89 | 0.30 | 22.75x |
| classification_report | 126.96 | 2.48 | 51.26x |
| roc_auc_score, 5 classes | 221.46 | 16.23 | 13.64x |
| geometric mean | | | **31.57x** |

</details>

On an Intel Core i3-3220 (2012: 2 cores, 4 threads, SSE4.2 without AVX2) the same 41 cases with 100,000 rows reach **10.06x**. Highest: `transform` of `TargetEncoder` 34.2x, `OrdinalEncoder` 33.4x, `OneHotEncoder` 31.1x. Lowest: `MaxAbsScaler` 3.07x, `Normalizer` 3.21x, `DecisionTreeRegressor` 3.39x.

The steps of a program that learns from a data frame of numbers and words: a `ColumnTransformer` with six encoders and scalers, a forest and boosted trees that learned from 20,000 rows. AMD EPYC 7R13 under Linux, median of 7 rounds with 24 threads and of 5 with 2 threads (`python bench/program.py`).

| 24 threads | 1,300 rows | 50,000 rows | 200,000 rows |
|---|---|---|---|
| `ColumnTransformer`, fit | 1.99x | 6.03x | 12.55x |
| `ColumnTransformer`, transform | 1.86x | 13.46x | 20.02x |
| `RandomForestClassifier`, predict | 10.33x | 31.34x | 73.37x |
| the same with `n_jobs=-1` | 19.95x | 2.97x | 5.71x |
| `GradientBoostingClassifier`, predict | 1.02x | 33.59x | 56.90x |
| `classification_report` | 4.74x | 3.91x | 13.19x |
| the whole program | 1.51x | 2.03x | 3.82x |

| 2 threads | 1,300 rows | 50,000 rows | 200,000 rows |
|---|---|---|---|
| `ColumnTransformer`, fit | 1.98x | 4.78x | 8.62x |
| `ColumnTransformer`, transform | 1.85x | 8.19x | 9.62x |
| `RandomForestClassifier`, predict | 8.32x | 6.03x | 10.32x |
| the same with `n_jobs=-1` | 14.53x | 3.25x | 6.03x |
| `GradientBoostingClassifier`, predict | 1.02x | 14.52x | 20.85x |
| `classification_report` | 4.84x | 3.73x | 14.37x |
| the whole program | 1.46x | 1.27x | 1.97x |

The whole program fits, trains a forest and predicts. The training is scikit-learn's own code.

## How it works

Common cases run in C++ loops that do the arithmetic of scikit-learn in the same order, in one pass over `X` that also looks for infinite and missing values. A loop that meets something out of the ordinary hands the call back, so errors and warnings are scikit-learn's own.

- **Threads**: the loops have threads of their own, which take the same rows in every call and help each other at the end. Loops bound by memory use one thread per core.
- **Memory**: work goes in blocks that fit into the first cache. Input and output that together pass half of the last-level cache are written past the caches.
- **Trees**: nodes are packed into half the space with brothers side by side, thresholds become whole numbers, and many rows go down a tree together.
- **Neighbours**: the tree of scikit-learn is searched with the points of each leaf in columns.
- **Encoders**: categories become codes of one byte that point into small tables. `fit` sees the different values of each column only, and `TargetEncoder.fit_transform` adds up all folds in one pass.
- **Columns of a frame**: the encoders number the different values of a column, once for all steps of a `ColumnTransformer`. scikit-learn's own code encodes these few values, and the result is written out by number.
- **Quantiles**: a sample of the rows says between which values each quantile lies, one pass collects these, and numpy applies its formula to them.
- **`PowerTransformer`**: one search per column on threads of its own, with the logarithms taken once. All logarithms and powers come from numpy's own loops.
- **Sums of columns** (`StandardScaler.fit`, the mean in `SimpleImputer`): several columns at once, row after row as in numpy.
- **Rounding**: compilers for ARM may round a product and a sum once. Loops that stand in for compiled code are compared with it once in a process, as soon as there is enough to do for them. Before that, and where a bit differs, scikit-learn does the work. On ARM64 numpy's sort writes a NaN with other bits, and leaves 0.0 and -0.0 in an order that varies from call to call; among the categories of an encoder turbosk keeps the usual NaN, and either zero may stand for both.
- **Small calls**: most of their time goes to checks. The names of features and parameters, signatures and the counts of a report are found out once.
- **ROC areas**: scores are put in order digit by digit, for all classes at once.

All other cases run scikit-learn's own code on threads: transforms and predictions treat the rows of `X` one by one, fits treat the columns one by one. The number of threads follows the size of the work, and small arrays go through in one piece.

- Sparse inputs, frames of other libraries, subclasses and `copy=False` go to scikit-learn in one piece. So do frames whose names differ from those of the fit, and frames where only some columns are plain numbers, unless an encoder gets them.
- Columns with few repeated values, fewer than four rows for each, go to scikit-learn: numbering them would not pay.
- The configuration of the calling thread (`config_context`) applies to all parts.
- Random numbers are drawn as in one call, and the generator ends in the same state.
- Calls from other threads run in one piece: those of joblib share the cores already.
- `n_jobs` stays as it is for scikit-learn's own code. Forests, bagging, `IsolationForest` and nearest neighbours take the loops with any `n_jobs`. The parts that bagging adds up depend on it, and the loops add up the same parts.
- Where the system refuses a thread, those that there are do the work.
- When a part raises or warns, the call runs again in one piece.
- Linear models and naive Bayes on counts stay in one piece: the last bits of their sums depend on the shape of the array.
- Text features stay as they are: Python tokenises in one thread.

Random forests with `n_jobs` add up their trees in the order in which the jobs finish, so scikit-learn's own results differ in the last bits from call to call. With turbosk they are those of `n_jobs=1`, each time.

## Instruction sets

On x86-64 the loops exist for the baseline, for SSE4 and for AVX2, chosen at run time. `TURBOSK_SIMD` names a set to use instead, where the processor has it:

| `TURBOSK_SIMD` | Loops | State |
|---|---|---|
| `avx2` | AVX2, BMI2, POPCNT | tested, default where it is there |
| `sse4` | x86-64-v2: SSE4.2, SSSE3, POPCNT | tested, default without AVX2 |
| `baseline` | what every processor of the platform has | tested, default for the rest |
| `neon` | ARM64 with NEON | experimental, off unless named |

`TURBOSK_BASELINE=1` does the same as `TURBOSK_SIMD=baseline`.

## Test

```
pip install git+https://github.com/bonninr/turbonum .[test]
python -m pytest
```

## Roadmap

- Text features and `inverse_transform` with kernels of their own.

Same family: [turbopan](https://github.com/bonninr/turbopan) for pandas, [turbonum](https://github.com/bonninr/turbonum) for numpy, [turbosci](https://github.com/bonninr/turbosci) for scipy.

## Licence

BSD 3-Clause, the licence of scikit-learn itself: see `LICENSE`. `NOTICE` names the works whose formulas and order of operations the code follows, with their licences.

turbosk is an independent project, not affiliated with or endorsed by the scikit-learn project.
