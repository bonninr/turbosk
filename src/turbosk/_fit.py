"""Fitting where every column is on its own: each thread fits some of the
columns with scikit-learn's own code, and the attributes are put together."""
from __future__ import annotations

import copy
import functools
import warnings
from numbers import Integral

import numpy as np
from scipy import stats
from scipy.special import boxcox
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, PowerTransformer, QuantileTransformer, RobustScaler, StandardScaler
from sklearn.preprocessing._data import _is_constant_feature
from sklearn.utils import check_random_state

from . import _kernels
from ._calls import MIN_ITEMS, first, is_table, ours, pieces

# The attributes with an entry per column, and the axis of the columns.
JOINED = {
    KBinsDiscretizer: {"bin_edges_": 0, "n_bins_": 0},
    QuantileTransformer: {"quantiles_": 1},
    RobustScaler: {"center_": 0, "scale_": 0},
    SimpleImputer: {"statistics_": 0},
}


def splits(estimator, X, kinds="biuf") -> bool:
    fits = is_table(X, kinds) and X.size >= MIN_ITEMS and X.shape[1] > 1 and ours()
    return fits and getattr(estimator, "copy", True) is True and not hasattr(estimator, "_skl_callbacks")


def fresh(estimator, **changed):
    """An estimator with the same parameters, not fitted."""
    return type(estimator)(**{**estimator.get_params(deep=False), **changed})


def assume(estimator, parts, n_features, joined):
    """Gives estimator the attributes fitted in parts."""
    if hasattr(estimator, "feature_names_in_"):
        del estimator.feature_names_in_  # of an earlier fit
    parameters = parts[0].get_params(deep=False)
    for name, value in vars(parts[0]).items():
        if name in parameters:
            continue
        if name == "n_features_in_":
            value = n_features
        elif name in joined and value is not None:
            values = [getattr(part, name) for part in parts]
            if type(value) is list:
                value = sum(values, [])
            else:  # by columns, which keeps the layout also of single ones
                value = np.concatenate(values) if joined[name] == 0 else np.concatenate([v.T for v in values]).T
        setattr(estimator, name, value)


def _separate(estimator) -> bool:
    if type(estimator) is KBinsDiscretizer:
        # KMeans adds up over threads of its own and draws random numbers.
        return estimator.strategy != "kmeans" and isinstance(estimator.n_bins, Integral)
    if type(estimator) is SimpleImputer:
        # The mean is a sum whose order depends on the shape of the array.
        return estimator.strategy in ("median", "most_frequent") and not estimator.add_indicator
    return True


def by_columns(cls, original):
    @functools.wraps(original)
    def fit(self, *args, **kwargs):
        X, args, kwargs = first(args, kwargs)
        if type(self) is cls and splits(self, X) and _separate(self) and _fit(self, original, X, args[1:], kwargs):
            return self
        return original(self, *args, **kwargs)

    return fit


def _most_frequent(self, X):
    """A row with the most frequent value of each column, which leads to the
    same statistics, or None."""
    gap = self.missing_values
    if self.strategy != "most_frequent" or type(gap) not in (int, float):
        return None
    found = _kernels.count_values(X)
    if found is None:
        return None
    row = np.empty((1, X.shape[1]), X.dtype)
    for j, (values, counts) in enumerate(found):
        if gap == gap and values[-1] != values[-1]:
            return None  # NaN is an error then
        real = (values == values) & (values != gap)
        # The first of the largest is the smallest value, as in scikit-learn.
        row[0, j] = values[real][np.argmax(counts[real])] if real.any() else gap
    return row


def _fit(self, original, X, args, kwargs) -> bool:
    row = _most_frequent(self, X) if type(self) is SimpleImputer else None
    if row is not None:
        original(self, row, *args, **kwargs)
        return True
    changed, seed, encode = {}, getattr(self, "random_state", 0), getattr(self, "encode", None)
    generator = check_random_state(seed) if seed is None or isinstance(seed, np.random.RandomState) else None
    if encode in ("onehot", "onehot-dense"):
        changed["encode"] = "ordinal"  # the encoder is for all columns

    def job(lo, hi):
        # All parts draw the same numbers, as one call would for all columns.
        own = {} if generator is None else {"random_state": copy.deepcopy(generator)}
        return original(fresh(self, **changed, **own), X[:, lo:hi], *args, **kwargs)

    parts = pieces(job, X.shape[1])
    if parts is None:
        return False
    if generator is not None:
        generator.set_state(parts[0].random_state.get_state(legacy=False))
    assume(self, parts, X.shape[1], JOINED[type(self)])
    if changed:
        self._encoder = OneHotEncoder(
            categories=[np.arange(i) for i in self.n_bins_],
            sparse_output=encode == "onehot",
            dtype=self.dtype if self.dtype in (np.float64, np.float32) else X.dtype,
        )
        self._encoder.fit(np.zeros((1, len(self.n_bins_))))
    return True


def power_fit(original):
    """PowerTransformer._fit with the search for the lambdas on threads. Mean,
    variance and scaler see all columns: their sums depend on the shape."""

    @functools.wraps(original)
    def _fit(self, X, y=None, force_transform=False):
        if type(self) is PowerTransformer and splits(self, X):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                try:
                    found = _power(self, X, force_transform)
                except Exception:
                    found = None  # scikit-learn has its own words for it
            if found is not None:
                return found
        return original(self, X, y, force_transform=force_transform)

    return _fit


def _power(self, X, force_transform):
    X = self._check_input(X, in_fit=True, check_positive=True)
    mean = np.mean(X, axis=0, dtype=np.float64)
    var = np.var(X, axis=0, dtype=np.float64)
    box_cox = self.method == "box-cox"
    optimize = self._box_cox_optimize if box_cox else self._yeo_johnson_optimize
    transform = boxcox if box_cox else stats.yeojohnson
    lambdas = np.empty(X.shape[1], dtype=X.dtype)

    def job(lo, hi):
        with np.errstate(invalid="ignore"):
            for i in range(lo, hi):
                if not box_cox and _is_constant_feature(var[i], mean[i], X.shape[0]):
                    lambdas[i] = 1.0
                    continue
                lambdas[i] = optimize(X[:, i])
                if self.standardize or force_transform:
                    X[:, i] = transform(X[:, i], lambdas[i])

    if pieces(job, X.shape[1]) is None:
        return None
    self.lambdas_ = lambdas
    if self.standardize:
        self._scaler = StandardScaler(copy=False).set_output(transform="default")
        if force_transform:
            return self._scaler.fit_transform(X)
        self._scaler.fit(X)
    return X
