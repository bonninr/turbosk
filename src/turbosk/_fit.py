"""Fitting where every column is on its own: each thread fits some of the
columns with scikit-learn's own code, and the attributes are put together."""
from __future__ import annotations

import copy
import functools
import mmap
from numbers import Integral

import numpy as np
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, QuantileTransformer, RobustScaler
from sklearn.preprocessing._data import _handle_zeros_in_scale
from sklearn.utils import check_random_state, resample

from . import _core, _kernels
from ._calls import MIN_ITEMS, first, is_table, ours, pieces
from ._kernels import workers

FEW = 1 << 14  # items, for loops that need no other threads

# The attributes with an entry per column, and the axis of the columns.
JOINED = {
    KBinsDiscretizer: {"bin_edges_": 0, "n_bins_": 0},
    QuantileTransformer: {"quantiles_": 1},
    RobustScaler: {"center_": 0, "scale_": 0},
    SimpleImputer: {"statistics_": 0},
}


def splits(estimator, X, kinds="biuf", least=MIN_ITEMS) -> bool:
    fits = is_table(X, kinds) and X.size >= least and X.shape[1] > 1 and ours()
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


def _separate(estimator, X) -> bool:
    if type(estimator) is KBinsDiscretizer:
        if estimator.strategy == "uniform" and X.size < 2 * MIN_ITEMS:
            return False  # scikit-learn takes no longer, also below
        if estimator.quantile_method == "linear" and estimator.subsample is not None and estimator.subsample < MIN_ROWS:
            return False
        # KMeans adds up over threads of its own and draws random numbers.
        return estimator.strategy != "kmeans" and isinstance(estimator.n_bins, Integral)
    if type(estimator) is RobustScaler:
        return estimator.with_scaling or len(X) >= 5 * MIN_ROWS  # the median alone takes little
    if type(estimator) is SimpleImputer:
        if estimator.strategy == "median" and len(X) < 2 * MIN_ROWS:
            return False
        # The mean is a sum whose order depends on the shape of the array.
        return estimator.strategy in ("mean", "median", "most_frequent") and not estimator.add_indicator
    return True


def by_columns(cls, original):
    @functools.wraps(original)
    def fit(self, *args, **kwargs):
        X, args, kwargs = first(args, kwargs)
        if type(self) is cls and splits(self, X, least=FEW) and _separate(self, X) and _fit(self, original, X, args[1:], kwargs):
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


def _around(X, fractions, gaps):
    """[(some columns, their lines)]: lines in ascending order as far as numpy
    looks at them for its quantiles at `fractions`, the least and the largest
    value; or None. Without `gaps`, NaN is not allowed."""
    if X.dtype not in (np.float64, np.float32) or len(X) < MIN_ROWS or len(fractions) > MOST_FRACTIONS:
        return None
    found = _core.windows(X, [float(f) for f in fractions], workers((2 + len(fractions)) * X.size))
    if found is None:
        return None
    counts, least, most, ranks, values = found
    if not gaps and (counts < len(X)).any():
        return None
    lines = []
    for count in np.unique(counts).tolist():
        columns = np.flatnonzero(counts == count)
        # Nearly all of this memory is never touched, so it costs nothing.
        whole = np.frombuffer(mmap.mmap(-1, len(columns) * count * X.itemsize), X.dtype).reshape(len(columns), count)
        whole[:, :2], whole[:, -2:] = least[columns, None], most[columns, None]
        whole[np.arange(len(columns))[:, None, None], ranks[columns]] = values[columns]
        whole[:, 0], whole[:, -1] = least[columns], most[columns]
        lines.append((columns, whole.view(Sorted)))
    return lines


def _sorted(X, chosen, job, gaps):
    """[job(column number, its values in ascending order, NaN left out)], or
    None. `chosen` are rows of X, or None for all."""
    if X.dtype not in (np.float64, np.float32):
        return None
    lines = np.empty((len(X) if chosen is None else len(chosen), X.shape[1]), X.dtype, order="F")
    if not _core.lines(X, chosen, lines, workers(2 * lines.size)):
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

    found = pieces(some, X.shape[1], work=16 * lines.size)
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
    if gap == gap:
        return None
    rows, around = np.empty((2, X.shape[1]), X.dtype), _around(X, [0.5], True)
    if around is not None:
        for columns, lines in around:
            n = lines.shape[1]
            rows[:, columns] = np.asarray(lines[:, [(n - 1) // 2, n // 2]]).T
        return rows

    def middle(j, line):
        n = len(line)
        return (line[(n - 1) // 2], line[n // 2]) if n else (np.nan, np.nan)

    found = _sorted(X, None, middle, True)
    return None if found is None else np.array(found, X.dtype).T


def _means(X, gap):
    """A row with the mean of each column."""
    found = None if gap == gap else _kernels.moments(X, False)
    if found is None or not found[0].all():
        return None  # a zero may have a sign
    return (found[0] / found[1])[None]


def fit_imputer(self, original, X):
    gap = self.missing_values
    if type(gap) not in (int, float):
        return None
    small = {"mean": _means, "median": _middle, "most_frequent": _frequent}[self.strategy](X, gap)
    if small is None:
        return None
    if self.strategy == "median" or (small != small).any() or (small == gap).any():
        return original(self, small)
    original(self, small[:, :1])  # for the checks and the other attributes
    self.n_features_in_, self.statistics_ = X.shape[1], small[0].astype(np.float64)
    return self


def fit_robust(self, original, X):
    if len(X) < MIN_ROWS:
        return None
    part = original(fresh(self), np.zeros((1, 1), X.dtype))  # for the checks and the other attributes
    centers, ranges = np.empty(X.shape[1], X.dtype), None
    wide = self.quantile_range if self.with_scaling else ()

    def job(j, line):
        return np.median(line), np.percentile(line, wide) if wide else ()

    around = _around(X, sorted({0.5, *(q / 100 for q in wide)}), True)
    if around is not None:
        for columns, lines in around:
            centers[columns] = np.median(lines, axis=1)
            if not wide:
                continue
            found = np.asarray(np.percentile(lines, wide, axis=1))
            ranges = np.empty((2, X.shape[1]), found.dtype) if ranges is None else ranges
            ranges[:, columns] = found
    else:
        found = _sorted(X, None, job, True)
        if found is None:
            return None
        centers, ranges = (np.array([np.asarray(x) for x in part]).T for part in zip(*found))
    if self.with_centering:
        part.center_ = centers
    if self.with_scaling:
        part.scale_ = _handle_zeros_in_scale(ranges[1] - ranges[0], copy=False)
        if self.unit_variance:
            high, low = self.quantile_range[1] / 100.0, self.quantile_range[0] / 100.0
            part.scale_ = part.scale_ / (stats.norm.ppf(high) - stats.norm.ppf(low))
    assume(self, [part], X.shape[1], {})
    return self


def _drawn(self, X):
    """The rows that a fit draws from X, as resample does, or None for all."""
    if self.subsample is None or self.subsample >= len(X):
        return None
    return resample(np.arange(len(X)), replace=True, n_samples=self.subsample, random_state=self.random_state)


def _take(X, chosen):
    """X[chosen], as a new array."""
    parts = pieces(lambda lo, hi: X[chosen[lo:hi]], len(chosen)) if len(chosen) * X.shape[1] >= MIN_ITEMS else None
    return X[chosen] if parts is None else np.concatenate(parts)


@functools.lru_cache(16)
def _places(count, quantiles):
    """Where QuantileTransformer finds its quantiles among `count` sorted
    values: the lower place, and whether it takes the middle to the next."""
    at = np.percentile(np.arange(count, dtype=np.float64), np.linspace(0, 1, quantiles) * 100, method="averaged_inverted_cdf")
    low = np.floor(at)
    return low.astype(np.int64), low != at


def fit_quantiles(self, original, X):
    if self.ignore_implicit_zeros or X.dtype != np.float64 or not _core.ordinary(X, True, workers(X.size)):
        return None
    part, chosen = original(fresh(self, random_state=0), np.zeros((1, 1))), _drawn(self, X)
    found = None
    if chosen is not None:
        places = _places(len(chosen), self.n_quantiles)
        found = _core.drawn_quantiles(X, np.ascontiguousarray(chosen, np.int64), *places, workers(16 * len(chosen) * X.shape[1]))
    if found is None:

        def job(j, line):
            low, between = _places(len(line), self.n_quantiles)
            values = np.asarray(line)
            found, next_ = values[low], values[np.minimum(low + 1, len(line) - 1)]
            return np.where(between, next_ - (next_ - found) * 0.5, found)

        found = _sorted(X, chosen, job, True)
    if found is None:
        return None
    part.quantiles_ = np.array(found).T
    assume(self, [part], X.shape[1], {})
    return self


def _checked(edges):
    """Edges of bins, a row per column, if scikit-learn has nothing to say."""
    if not (np.diff(edges[:, :-1], axis=1) > 1e-8).all():
        raise ValueError
    return edges


def _edges_around(X, counts, strategy, method):
    """bin_edges_ of KBinsDiscretizer without sorting, or None."""
    edges, wanted = [None] * X.shape[1], np.unique(counts).tolist()
    fractions = np.unique(np.concatenate([np.linspace(0, 1, n + 1)[1:-1] for n in wanted] if strategy == "quantile" else [[0.5]]))
    around = _around(X, fractions, False) if len(fractions) else None
    if around is None:
        return None
    ((_, lines),) = around  # all of a length: there are no gaps
    if (lines[:, 0] == lines[:, -1]).any():
        raise ValueError  # scikit-learn warns
    for n in wanted:
        columns = np.flatnonzero(counts == n)
        if strategy == "uniform":
            for j in columns:
                edges[j] = np.linspace(lines[j, 0], lines[j, -1], n + 1)
            continue
        some = lines if len(columns) == len(lines) else None
        for k, j in enumerate(columns):
            if some is None:
                edges[j] = np.asarray(np.percentile(lines[j], np.linspace(0, 100, n + 1), **method), dtype=np.float64)
                _checked(edges[j][None])
        if some is not None:
            found = np.asarray(np.percentile(some, np.linspace(0, 100, n + 1), axis=1, **method), dtype=np.float64).T
            edges = [row.copy() for row in _checked(found)]
    return edges


def fit_bins(self, original, X):
    if self.strategy not in ("quantile", "uniform") or X.dtype not in (np.float64, np.float32):
        return None
    if not _core.ordinary(X, False, workers(X.size)):
        return None
    counts = self._validate_n_bins(X.shape[1])
    method = {} if self.quantile_method == "linear" else {"method": self.quantile_method}

    def job(j, line):
        if line[0] == line[-1]:
            raise ValueError  # scikit-learn warns
        if self.strategy == "uniform":
            return np.linspace(line[0], line[-1], counts[j] + 1)
        edges = np.asarray(np.percentile(line, np.linspace(0, 100, counts[j] + 1), **method), dtype=np.float64)
        return _checked(edges[None])[0]

    chosen = _drawn(self, X)
    drawn = X if chosen is None else _take(X, chosen)
    found = _edges_around(drawn, counts, self.strategy, method)
    if found is None:
        found = _sorted(drawn, None, job, False)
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


MOST_FRACTIONS = 24  # each costs a look at all values
MIN_ROWS = 1000  # numpy has another way for the median of short columns
KERNELS = {SimpleImputer: fit_imputer, RobustScaler: fit_robust, QuantileTransformer: fit_quantiles, KBinsDiscretizer: fit_bins}


def _add_encoder(self, X):
    names = [np.arange(count) for count in self.n_bins_]
    encoder = OneHotEncoder(
        categories=names[:1],
        sparse_output=self.encode == "onehot",
        dtype=self.dtype if self.dtype in (np.float64, np.float32) else X.dtype,
    )
    # One column for the checks and the other attributes.
    encoder.fit(np.zeros((1, 1)))
    encoder.categories, encoder.n_features_in_ = names, len(names)
    encoder.categories_ = [own.astype(np.float64) for own in names]
    encoder._n_features_outs = [len(own) for own in names]
    self._encoder = encoder


def _in_one(self, original, X) -> bool:
    """The fit from the sorted or counted values of each column."""
    seed = getattr(self, "random_state", 0)
    generator = check_random_state(seed) if seed is None or isinstance(seed, np.random.RandomState) else None
    state = generator and generator.get_state(legacy=False)
    try:
        self._validate_params()
        found = KERNELS[type(self)](self, original, X)
    except Exception:
        found = None
    if found is None and generator:
        generator.set_state(state)
    return found is not None


def _fit(self, original, X, args, kwargs) -> bool:
    if len(args) < 2 and kwargs.get("sample_weight") is None and _in_one(self, original, X):
        return True
    if getattr(self, "strategy", None) == "mean":
        return False
    changed, seed, encode = {}, getattr(self, "random_state", 0), getattr(self, "encode", None)
    generator = check_random_state(seed) if seed is None or isinstance(seed, np.random.RandomState) else None
    if encode in ("onehot", "onehot-dense"):
        changed["encode"] = "ordinal"  # the encoder is for all columns

    def job(lo, hi):
        # All parts draw the same numbers, as one call would for all columns.
        own = {} if generator is None else {"random_state": copy.deepcopy(generator)}
        return original(fresh(self, **changed, **own), X[:, lo:hi], *args, **kwargs)

    parts = pieces(job, X.shape[1], work=X.size)
    if parts is None:
        return False
    if generator is not None:
        generator.set_state(parts[0].random_state.get_state(legacy=False))
    assume(self, parts, X.shape[1], JOINED[type(self)])
    if changed:
        _add_encoder(self, X)
    return True
