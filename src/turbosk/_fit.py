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
from sklearn.preprocessing._data import _handle_zeros_in_scale, _is_constant_feature
from sklearn.utils import check_random_state, resample

from . import _core, _kernels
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


class Sorted(np.ndarray):
    """A line in ascending order. The functions of numpy that look for order
    statistics partition a copy first: here both are done already."""

    def partition(self, kth, axis=-1, kind="introselect", order=None):
        pass

    def flatten(self, order="C"):
        return self

    def copy(self, order="C"):
        return self


def _sorted(X, job, gaps):
    """[job(column number, its values in ascending order, NaN left out)], or
    None. Without `gaps`, NaN is not allowed."""
    if X.dtype not in (np.float64, np.float32):
        return None
    lines = np.empty(X.shape, X.dtype, order="F")
    stream = lines.nbytes >= _kernels.LARGE
    copied = pieces(lambda lo, hi: _core.columns(X[lo:hi], lines[lo:hi], stream), len(X))
    if copied is None or not all(copied):
        return None

    def some(lo, hi):
        found = []
        for j in range(lo, hi):
            line = lines[:, j]
            line.sort()
            if line[-1] != line[-1]:
                if not gaps:
                    return None
                line = line[: np.searchsorted(line, np.nan)]
            found.append(job(j, line.view(Sorted)))
        return found

    found = pieces(some, X.shape[1])
    return None if found is None or any(part is None for part in found) else sum(found, [])


def _frequent(X, gap):
    """A row with the most frequent value of each column, which leads to the
    same statistics."""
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


def _middle(X, gap):
    """Two rows with the values around the median of each column."""

    def around(j, line):
        n = len(line)
        return (line[(n - 1) // 2], line[n // 2]) if n else (np.nan, np.nan)

    found = _sorted(X, around, True) if gap != gap else None
    return None if found is None else np.array(found, X.dtype).T


def fit_imputer(self, original, X):
    gap = self.missing_values
    if type(gap) not in (int, float):
        return None
    small = _middle(X, gap) if self.strategy == "median" else _frequent(X, gap)
    return None if small is None else original(self, small)


def fit_robust(self, original, X):
    def job(j, line):
        return np.median(line), np.percentile(line, self.quantile_range)

    if len(X) < MIN_ROWS:
        return None
    part = original(fresh(self), np.zeros((1, X.shape[1]), X.dtype))  # for the checks and the other attributes
    found = _sorted(X, job, True)
    if found is None:
        return None
    centers, ranges = zip(*found)
    if self.with_centering:
        part.center_ = np.array(centers)
    if self.with_scaling:
        ranges = np.transpose([np.asarray(r) for r in ranges])
        part.scale_ = _handle_zeros_in_scale(ranges[1] - ranges[0], copy=False)
        if self.unit_variance:
            high, low = self.quantile_range[1] / 100.0, self.quantile_range[0] / 100.0
            part.scale_ = part.scale_ / (stats.norm.ppf(high) - stats.norm.ppf(low))
    assume(self, [part], X.shape[1], {})
    return self


def _drawn(self, X):
    """The rows that a fit draws from X, as resample does, or X itself."""
    if self.subsample is None or self.subsample >= len(X):
        return X
    chosen = resample(np.arange(len(X)), replace=True, n_samples=self.subsample, random_state=self.random_state)
    parts = pieces(lambda lo, hi: X[chosen[lo:hi]], len(chosen)) if self.subsample * X.shape[1] >= MIN_ITEMS else None
    return X[chosen] if parts is None else np.concatenate(parts)


def _ordinary(X, gaps) -> bool:
    found = pieces(lambda lo, hi: _core.ordinary(X[lo:hi], gaps), len(X))
    return found is not None and all(found)


@functools.lru_cache(16)
def _places(count, quantiles):
    """Where QuantileTransformer finds its quantiles among `count` sorted
    values: the lower place, and whether it takes the middle to the next."""
    at = np.percentile(np.arange(count, dtype=np.float64), np.linspace(0, 1, quantiles) * 100, method="averaged_inverted_cdf")
    low = np.floor(at)
    return low.astype(np.intp), low != at


def fit_quantiles(self, original, X):
    if self.ignore_implicit_zeros or X.dtype != np.float64 or not _ordinary(X, True):
        return None
    part = original(fresh(self, random_state=0), np.zeros((1, 1)))

    def job(j, line):
        low, between = _places(len(line), self.n_quantiles)
        values = np.asarray(line)
        found, next_ = values[low], values[np.minimum(low + 1, len(line) - 1)]
        return np.where(between, next_ - (next_ - found) * 0.5, found)

    found = _sorted(_drawn(self, X), job, True)
    if found is None:
        return None
    part.quantiles_ = np.array(found).T
    assume(self, [part], X.shape[1], {})
    return self


def fit_bins(self, original, X):
    if self.strategy not in ("quantile", "uniform") or X.dtype not in (np.float64, np.float32) or not _ordinary(X, False):
        return None
    counts = self._validate_n_bins(X.shape[1])
    method = {} if self.quantile_method == "linear" else {"method": self.quantile_method}

    def job(j, line):
        if line[0] == line[-1]:
            raise ValueError  # scikit-learn warns
        if self.strategy == "uniform":
            return np.linspace(line[0], line[-1], counts[j] + 1)
        edges = np.asarray(np.percentile(line, np.linspace(0, 100, counts[j] + 1), **method), dtype=np.float64)
        if not (np.diff(edges[:-1]) > 1e-8).all():
            raise ValueError
        return edges

    found = _sorted(_drawn(self, X), job, False)
    if found is None:
        return None
    part = fresh(self)
    part.n_features_in_ = X.shape[1]
    part.bin_edges_ = np.zeros(X.shape[1], dtype=object)
    part.bin_edges_[:] = found
    part.n_bins_ = counts
    assume(self, [part], X.shape[1], {})
    if self.encode != "ordinal":
        _add_encoder(self, X)
    return self


MIN_ROWS = 1000  # numpy has another way for the median of short columns
KERNELS = {SimpleImputer: fit_imputer, RobustScaler: fit_robust, QuantileTransformer: fit_quantiles, KBinsDiscretizer: fit_bins}


def _add_encoder(self, X):
    self._encoder = OneHotEncoder(
        categories=[np.arange(i) for i in self.n_bins_],
        sparse_output=self.encode == "onehot",
        dtype=self.dtype if self.dtype in (np.float64, np.float32) else X.dtype,
    )
    self._encoder.fit(np.zeros((1, len(self.n_bins_))))


def _in_one(self, original, X) -> bool:
    """The fit from the sorted or counted values of each column."""
    seed = getattr(self, "random_state", 0)
    generator = check_random_state(seed) if seed is None or isinstance(seed, np.random.RandomState) else None
    state = generator and generator.get_state(legacy=False)
    try:
        found = KERNELS[type(self)](self, original, X)
    except Exception:
        found = None
    if found is None and generator:
        generator.set_state(state)
    return found is not None


def _fit(self, original, X, args, kwargs) -> bool:
    if len(args) < 2 and kwargs.get("sample_weight") is None and _in_one(self, original, X):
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
        _add_encoder(self, X)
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
