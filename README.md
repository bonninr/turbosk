# turbosk

Runs scikit-learn preprocessing and tree predictions on all cores. Programs stay as they are, and results are the same bit for bit.

```python
import turbosk
turbosk.install()
```

Status: draft. Tested on Windows x64 with Python 3.13 and scikit-learn 1.10. Needs turbonum.

## What is faster

- **Preprocessing**: `transform` of `QuantileTransformer`, `KBinsDiscretizer` (ordinal), `OrdinalEncoder`, `SimpleImputer`, `Normalizer` and `Binarizer`.
- **Predictions**: decision trees, random forests, gradient boosting and `GaussianNB`.

Training is unchanged. Speed-up over scikit-learn 1.10.0, 200,000 rows of 20 columns, 8 cores (`python bench/bench.py`):

| Case | Faster |
|---|---|
| QuantileTransformer | 4.00x |
| OrdinalEncoder | 3.60x |
| KBinsDiscretizer | 3.18x |
| RandomForestRegressor, predict | 2.64x |
| DecisionTreeRegressor, predict | 2.37x |
| Binarizer | 1.99x |
| SimpleImputer | 1.61x |
| GaussianNB, predict | 1.54x |
| GradientBoostingRegressor, predict | 1.38x |
| Normalizer | 1.12x |
| geometric mean | **2.16x** |

## How it works

These methods treat the rows of `X` one by one, so each thread runs scikit-learn's own method on some of the rows.

- Sparse and pandas inputs, subclasses, `copy=False` and small arrays go to scikit-learn untouched.
- The configuration of the calling thread (`config_context`) applies to all parts.
- Calls from other threads run in one piece: with `n_jobs` the cores are already taken.
- When a part raises or warns, the call runs again in one piece.

Random forests with `n_jobs` differ in the last bits from call to call in scikit-learn itself, and still do.

## Test

```
pip install <path to turbonum> .[test]
python -m pytest
```

## Roadmap

- `fit` of `RobustScaler`, `PowerTransformer` and `KBinsDiscretizer`, which spend their time on independent columns.
- One-hot encoding and text features with kernels of their own; splitting rows does not make them faster.
