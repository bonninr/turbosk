"""Transforms and predictions in loops of turbosk's own.

Each function here takes a fitted estimator and X, and returns the result, or
None for a case that is scikit-learn's. An exception means the same: the
original then runs and reports what is wrong itself. The loops do the same
arithmetic in the same order as scikit-learn, in one pass over X that also
looks for values it does not accept. They share the rows out over threads of
their own, without the lock of the interpreter.
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sparse
from sklearn import ensemble, tree
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble._base import _partition_estimators
from sklearn.ensemble._gb import _init_raw_predictions
from sklearn.ensemble._iforest import _average_path_length
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KDTree, KNeighborsClassifier
from sklearn.preprocessing import (
    Binarizer,
    KBinsDiscretizer,
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    QuantileTransformer,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)
from sklearn.preprocessing._encoders import _align_api_if_sparse
from sklearn.utils._encode import _unique
from turbonum import split, threads

from . import _core
from ._calls import MIN_ITEMS, MIN_QUERIES, TREES, first, ours, plain, shell
from ._rounding import rounds_alike, too_early

ANYTHING, NO_INFINITY, FINITE = 0, 1, 2
CENTER_DIVIDE, MULTIPLY_ADD, THRESHOLD, FILL = range(4)
ASSIGN, ADD, SCALED, COLUMNS = range(4)
NODES = 4  # per row and tree: with more it does not pay to arrange them anew


def workers(work) -> int:
    """The threads for a loop that costs as much as `work` simple items: one
    where the caller is itself one of several."""
    if work < MIN_ITEMS or split.in_worker():
        return 1
    return max(1, min(threads(), int(work) >> 14))


def by_kernel(cls, kernel, slower):
    """`kernel` for the inputs it takes, `slower` for all others."""

    pays = PAYS.get(cls, _always)

    @functools.wraps(slower)
    def method(self, *args, **kwargs):
        X, args, kwargs = first(args, kwargs)
        if len(args) == 1 and not kwargs and type(X) is np.ndarray:
            try:
                fits = pays(self, X) and plain(self, cls, X) and _readable(X) and X.shape[1] == self.n_features_in_
                found = kernel(self, X) if fits else None
            except Exception:
                found = None
            if found is not None:
                return found
        return slower(self, *args, **kwargs)

    return method


def _always(self, X) -> bool:
    return True


def _rows(least):
    return lambda self, X: len(X) >= least


def _readable(X) -> bool:
    kinds = X.dtype.type in (np.float64, np.float32, np.int64, np.int32) and X.dtype.isnative and X.flags.aligned
    # Results too small to be ordinary numbers go unnoticed, as in numpy.
    return kinds and X.ndim == 2 and len(X) > 0 and _layout(X) is not None and np.geterr()["under"] == "ignore"


def _layout(X):
    """The order of a copy of X: "C" where row lies behind row, if with gaps,
    "F" where column does behind column, None for any other."""
    if X.flags.c_contiguous:
        return "C"
    (down, across), (n, m) = X.strides, X.shape
    return "C" if down >= across * m > 0 else "F" if across >= down * n > 0 else None


# ---- Values one by one ---------------------------------------------------------


def _each(kind, X, a, b, check):
    if X.dtype.kind != "f" or not a.dtype == b.dtype == X.dtype:
        return None
    out = np.empty(X.shape, X.dtype, order=_layout(X))
    done = _core.each(kind, X, np.ascontiguousarray(a), np.ascontiguousarray(b), out, check, workers(X.size))
    return out if done else None


def _scale(X, center, scale):
    m = X.shape[1]
    center = np.zeros(m, X.dtype) if center is None else center
    return _each(CENTER_DIVIDE, X, center, np.ones(m, X.dtype) if scale is None else scale, NO_INFINITY)


def standard(self, X):
    center = self.mean_.astype(X.dtype) if self.with_mean else None
    return _scale(X, center, self.scale_.astype(X.dtype) if self.with_std else None)


def robust(self, X):
    return _scale(X, self.center_ if self.with_centering else None, self.scale_ if self.with_scaling else None)


def max_abs(self, X):
    return None if self.clip else _scale(X, None, self.scale_)


def min_max(self, X):
    return None if self.clip else _each(MULTIPLY_ADD, X, self.scale_, self.min_, NO_INFINITY)


def binarize(self, X):
    if X.dtype != np.float64 or type(self.threshold) not in (int, float):
        return None
    limit = np.full(X.shape[1], self.threshold, X.dtype)
    return _each(THRESHOLD, X, limit, limit, FINITE)


def _is_nan(x) -> bool:
    return isinstance(x, float) and x != x


def impute(self, X):
    if not _is_nan(self.missing_values) or self.add_indicator or self._fill_dtype != X.dtype or self._fit_dtype.kind != "f":
        return None
    known = self.statistics_
    if known.dtype.kind != "f" or len(known) != X.shape[1] or np.isnan(known).any():
        return None
    known = known.astype(X.dtype)
    return _each(FILL, X, known, known, NO_INFINITY)


@functools.lru_cache(256)
def _lanes(m, dtype):
    """How many sums numpy keeps side by side for rows of m items, or None if it
    adds up in some other way: that depends on its build."""
    some = np.random.default_rng(0).lognormal(sigma=3, size=(64, m)).astype(dtype)
    wanted, found = np.einsum("ij,ij->i", some, some), np.empty(len(some), dtype)
    for lanes in (2, 4):
        _core.squares(some, lanes, found)
        if np.array_equal(found, wanted):
            return lanes
    return None


def normalize(self, X):
    if self.norm != "l2" or X.dtype.kind != "f" or _layout(X) != "C":
        return None
    lanes, out = _lanes(X.shape[1], X.dtype), np.empty(X.shape, X.dtype)
    return out if lanes and _core.normalize(X, lanes, out, workers(X.size)) else None


def _runs(m, degree, interaction_only, column):
    """The products of PolynomialFeatures in its order: each column from an
    earlier one, as rows of (to, from, length, feature)."""
    starts, runs = [*range(column, column + m + 1)], []
    column += m
    for _ in range(2, degree + 1):
        new, end = [], starts[-1]
        for feature in range(m):
            start = starts[feature]
            new.append(column)
            if interaction_only:
                start += starts[feature + 1] - starts[feature]
            if end <= start:
                break
            runs.append((column, start, end - start, feature))
            column += end - start
        new.append(column)
        starts = new
    return np.array(runs, np.int64).reshape(-1, 4), column


def polynomial(self, X):
    if X.dtype.kind != "f" or self.order != "C" or self._min_degree > 1 or self._max_degree < 1:
        return None
    runs, width = _runs(X.shape[1], self._max_degree, self.interaction_only, int(self.include_bias))
    if width != self._n_out_full:
        return None
    out = np.empty((len(X), width), X.dtype)
    return out if _core.products(X, runs, bool(self.include_bias), out, workers(out.size)) else None


def spline(self, X):
    known = self.extrapolation == "constant" and self.include_bias and not self.sparse_output and self.order == "C"
    if not known or X.dtype != np.float64 or self.handle_missing != "error" or self._unique_knot_mask.any():
        return None
    degree, splines = self.degree, self.bsplines_
    knots = np.array([s.t for s in splines], np.float64)
    if not 1 <= degree <= 7 or not (np.diff(knots) > 0).all():
        return None
    width = knots.shape[1] - degree - 1
    if any(s.k != degree or not np.array_equal(s.c, np.eye(width)) for s in splines):
        return None
    below, above = np.zeros((2, len(splines), width))
    for j, s in enumerate(splines):
        below[j, :degree] = s(s.t[degree])[:degree]
        above[j, -degree:] = s(s.t[-degree - 1])[-degree:]
    out = np.empty((len(X), len(splines) * width))
    return out if _core.splines(X, knots, degree, below, above, out, workers(out.size)) else None


def _to_uniform(self, X, inverse):
    known = self.quantiles_
    if self.output_distribution != "uniform" or X.dtype != np.float64 or known.dtype != X.dtype or self.references_.dtype != X.dtype:
        return None
    if len(known) < 2 or known.shape[1] != X.shape[1] or len(self.references_) != len(known):
        return None
    out = np.empty(X.shape, order=_layout(X))
    done = _core.quantiles(X, known, np.ascontiguousarray(self.references_), inverse, out, workers(4 * X.size))
    return out if done else None


def to_uniform(self, X):
    """QuantileTransformer.transform."""
    return _to_uniform(self, X, False)


def from_uniform(self, X):
    """QuantileTransformer.inverse_transform."""
    return _to_uniform(self, X, True)


# ---- Categories ------------------------------------------------------------------


def _sparse(X, width, dtype, write):
    """The sparse matrix with a one in each of the places that write(places)
    finds, a row of X after the other."""
    n, m = X.shape
    if X.size >= 1 << 31:
        return None
    places, data = np.empty(X.size, np.int32), np.empty(X.size, dtype)
    if not write(places):
        return None
    _core.ones(data, workers(X.size))
    indptr = np.arange(0, X.size + 1, m, dtype=np.int32)
    return _align_api_if_sparse(sparse.csr_array((data, places, indptr), shape=(n, width)))


def _dense(X, width, dtype, write):
    """The same as a table."""
    places, out = np.empty(X.size, np.int32), np.empty((len(X), width), dtype)
    return out if write(places) and _core.dense(places, out, workers(X.size + out.size // 4)) else None


def discretize(self, X):
    if X.dtype != np.float64 or self.dtype not in (None, np.float64):
        return None
    edges = [np.ascontiguousarray(e[1:-1]) for e in self.bin_edges_]
    if self.encode == "ordinal":
        out = np.empty(X.shape, X.dtype, order=_layout(X))
        return out if _core.bins(X, edges, None, out, workers(2 * X.size)) else None
    encoder = self._encoder
    if encoder._drop_idx_after_grouping is not None or encoder._infrequent_enabled:
        return None
    if [len(c) for c in encoder.categories_] != [len(e) + 1 for e in edges]:
        return None
    begin = np.cumsum([0, *encoder._n_features_outs]).astype(np.int32)
    make = _sparse if encoder.sparse_output else _dense
    return make(X, int(begin[-1]), X.dtype, lambda places: _core.bins(X, edges, begin[:-1], places, workers(2 * X.size)))


def _numbers(categories, dtype) -> bool:
    return all(c.dtype == dtype and len(c) and (dtype.kind != "f" or not np.isinf(c).any()) for c in categories)


def probe(categories):
    """A small table with every category in it, for scikit-learn to transform."""
    rows = max(map(len, categories))
    return np.stack([np.concatenate([c, np.full(rows - len(c), c[0], c.dtype)]) for c in categories], axis=1)


def _worth(X, categories, direct=True) -> bool:
    """Whether to look values up. Tables that are not made `direct` take
    scikit-learn, and each category is a row for it."""
    items = max(map(len, categories)) * len(categories)
    return items <= max(X.size, 1 << 13) if direct else X.size >= max(MIN_ITEMS, 8 * items)


def _plain_categories(self) -> bool:
    """Whether each category stands for itself: none dropped or joined."""
    whole = getattr(self, "_drop_idx_after_grouping", None) is None and not self._infrequent_enabled
    return whole and np.dtype(self.dtype) == np.float64


def one_hot(original):
    def transform(self, X):
        cats, m = self.categories_, X.shape[1]
        if self._drop_idx_after_grouping is not None:
            return None
        counts = [len(c) for c in cats]
        direct = _plain_categories(self) and self._n_features_outs == counts
        if not _worth(X, cats, direct) or not _numbers(cats, X.dtype) or not (direct or self.sparse_output):
            return None
        most, make = 0, _sparse  # the worst that `places` may find
        if direct:
            begin = np.cumsum([0, *counts], dtype=np.int32)
            tables, dtype = np.arange(-1, max(counts), dtype=np.int32) + begin[:-1, None], np.dtype(np.float64)
            if not self.sparse_output:
                tables[:, 0] = -1
                most, make = int(self.handle_unknown == "ignore"), _dense
        else:
            known = probe(cats)
            small = original(self, known)
            if small.nnz != known.size or small.indices.dtype != np.int32:
                return None
            tables, begin, dtype = np.zeros((m, len(known) + 1), np.int32), small.shape, small.data.dtype
            tables[:, 1:] = small.indices.reshape(known.shape).T
        encoder = _core.Encoder([np.ascontiguousarray(c) for c in cats])
        return make(X, int(begin[-1]), dtype, lambda places: encoder.places(X, tables, places, workers(2 * X.size)) <= most)

    return transform


def _values(X, cats, tables, unknown_is_fine):
    """tables[j, code + 1] for the categories of X, in Fortran order, and
    whether some were unknown; or None."""
    out = np.empty(X.shape, tables.dtype, order="F")
    encoder = _core.Encoder([np.ascontiguousarray(c) for c in cats])
    state = encoder.values(X, tables, out, None, workers(2 * X.size))
    return None if state > (1 if unknown_is_fine else 0) else (out, bool(state))


def _tables(cats, unknown):
    """What `_values` looks up, with a row per column and still to be filled in."""
    tables = np.empty((len(cats), max(map(len, cats)) + 1))
    tables[:, 0] = unknown
    return tables


def ordinal(original):
    def transform(self, X):
        cats, coded = self.categories_, self.handle_unknown == "use_encoded_value"
        direct = _plain_categories(self)
        if not _worth(X, cats, direct) or not _numbers(cats, X.dtype):
            return None
        tables = _tables(cats, self.unknown_value if coded else 0)
        if direct:
            tables[:, 1:] = np.arange(tables.shape[1] - 1)
            for j, gap in self._missing_indices.items():
                tables[j, gap + 1] = self.encoded_missing_value
        else:
            known = probe(cats)
            small = original(self, known)
            if small.dtype != np.float64 or small.shape != known.shape:
                return None
            tables[:, 1:] = small.T
        found = _values(X, cats, tables, coded)
        return found and found[0]

    return transform


def target(self, X):
    cats, means = self.categories_, self.encodings_
    if self.target_type_ == "multiclass" or self._infrequent_enabled or not _worth(X, cats) or not _numbers(cats, X.dtype):
        return None
    if [len(own) for own in means] != [len(own) for own in cats]:
        return None
    tables = _tables(cats, self.target_mean_)
    for row, own in zip(tables, means):
        row[1 : len(own) + 1] = own
    found = _values(X, cats, tables, True)
    return found and found[0]


UNKNOWN = 255  # among codes of one byte


def codes(self, X):
    """The codes of TargetEncoder in one byte each, and which are known."""
    cats = self.categories_
    if self._infrequent_enabled or max(map(len, cats)) >= UNKNOWN or not _worth(X, cats) or not _numbers(cats, X.dtype):
        return None
    row = np.arange(-1, max(map(len, cats))).astype(np.uint8)  # -1 becomes UNKNOWN
    found = _values(X, cats, np.tile(row, (len(cats), 1)), True)
    if found is None:
        return None
    out, gaps = found
    return out, out != UNKNOWN if gaps else np.broadcast_to(np.True_, out.shape)


def words(self, X):
    """The codes of an encoder for a table of fixed-width text where all are known."""
    cats = self.categories_
    if self._infrequent_enabled or not X.dtype.isnative or any(c.dtype.kind != "U" for c in cats):
        return None
    out = np.empty(X.shape, np.int64, order="F")
    known = _core.text_codes([_core.Words(own) for own in cats], X, out, workers(8 * X.size))
    return (out, np.ones(X.shape, bool, order="F")) if known else None


def encode(values, uniques, return_diff):
    """The codes of a long line of numbers or fixed-width text."""
    out = np.empty(len(values), np.int64)
    if values.dtype.kind == "U":
        gaps = not _core.text_codes([_core.Words(uniques)], values[:, None], out[:, None], workers(8 * len(values)))
    else:
        if uniques.dtype != values.dtype:
            return None
        encoder = _core.Encoder([np.ascontiguousarray(uniques)])
        table = np.arange(-1, len(uniques), dtype=np.int64)[None]
        gaps = encoder.values(values, table, out, None, workers(len(values)))
    return (out, _unique(values[out == -1] if gaps else values[:0])) if return_diff else out


def moments(X, spread=True):
    """Of each column of X without NaN: the sum, how many values, and with
    `spread` the sums of their distances from the mean and of the squares of
    these, in the order of numpy; or None."""
    solid = type(X) is np.ndarray and X.ndim == 2 and X.dtype == np.float64 and X.flags.forc and _readable(X)
    found = _core.moments(X, spread, workers(4 * X.size)) if solid and min(X.shape) > 1 else None
    return found if found is not None and found[1].all() else None


def first_moments(original):
    """_incremental_mean_and_var where nothing went before, as in a fit."""

    @functools.wraps(original)
    def _incremental_mean_and_var(X, last_mean, last_variance, last_sample_count, sample_weight=None):
        found, spread = None, last_variance is not None
        new = type(last_mean) is float and last_mean == 0 and (not spread or (type(last_variance) is float and last_variance == 0))
        if new and sample_weight is None and type(last_sample_count) is np.ndarray and not last_sample_count.any() and ours():
            try:
                found = moments(X, spread)
            except Exception:
                pass
        if found is None or last_sample_count.shape != X.shape[1:]:
            return original(X, last_mean, last_variance, last_sample_count, sample_weight)
        sums, count, off, squares = found
        return sums / count, (squares - off**2 / count) / count if spread else None, count

    return _incremental_mean_and_var


def count_values(X):
    """[(different values, how often)] of the columns of X, or None."""
    if X.dtype.type not in (np.float64, np.float32, np.int64, np.int32) or not X.dtype.isnative or not X.flags.aligned:
        return None
    # Each thread has a table of its own for each column, to be joined later.
    return _core.count_values(X, min(workers(2 * X.size), max(1, X.size >> 16)))


def confusion(y, z, labels):
    """How often each label is in y, in z, and in both at the same place."""
    found = np.empty((3, len(labels)), np.int64)
    unknown = _core.Encoder([np.ascontiguousarray(labels)]).agreement(y, z, found, workers(2 * len(y)))
    return None if unknown else found


# ---- Trees -----------------------------------------------------------------------


def arrange(estimators, rows, width=1, features=None, values=None, starts=()):
    """The trees of some estimators in one piece of memory, or None. At `starts`
    new sums begin, which join the others when they are complete."""
    held, members = [e.tree_ for e in estimators], []
    nodes = sum(t.node_count for t in held)
    for k, (e, t) in enumerate(zip(estimators, held)):
        if type(e) not in TREES or e.is_categorical_ is not None or t.n_outputs != 1:
            return None
        if k in starts:
            members.append(None)
        state = t.__getstate__()  # quicker than the attributes, each of which is a new array
        chosen = None if features is None else np.ascontiguousarray(features[k], np.int64)
        members.append((state["nodes"], state["values"] if values is None else values[k], chosen, t.n_features))
    few = nodes > NODES * rows * len(held)
    return _core.Forest(width, members, _offsets(state["nodes"].dtype), few, workers(16 * nodes))


@functools.lru_cache(4)
def _offsets(node):
    """Where the numbers of a node are that a prediction needs, in bytes."""
    kinds = {"left_child": "i8", "right_child": "i8", "feature": "i8", "threshold": "f8", "missing_go_to_left": "u1"}
    if any(node[name] != kind for name, kind in kinds.items()):
        raise TypeError
    return [node.fields[name][1] for name in kinds]


def votes(trees, X, vote, check, outputs, count, divisor=0.0, scale=1.0, begin=None):
    """The result of `count` trees for X."""
    out = np.empty((len(X), outputs))
    return out if trees.predict(X, vote, check, scale, divisor, begin, out, workers(X.size * count)) else None


def _in_line(classes):
    """The labels as whole numbers of 8 bytes, to copy, or None."""
    fits = type(classes) is np.ndarray and classes.dtype in (np.int64, np.float64) and classes.dtype.isnative
    return np.ascontiguousarray(classes).view(np.int64) if fits and classes.ndim == 1 else None


def _labels(self, X, write):
    """The classes that write(names, out) finds."""
    names, out = _in_line(self.classes_), np.empty(len(X), np.int64)
    if not write(names, out):
        return None
    return self.classes_.take(out, axis=0) if names is None else out.view(self.classes_.dtype)


def _first_column(kernel):
    def predict(self, X):
        found = kernel(self, X)
        return None if found is None else found[:, 0]

    return predict


def forest(classes, labels=False, bagged=False):
    """The mean over the trees, for forests and bagging."""

    def predict(self, X):
        if getattr(self, "n_outputs_", 1) != 1:
            return None
        width = self.n_classes_ if classes else 1
        members = self.estimators_
        if classes and any(len(e.classes_) != width for e in members):
            return None
        features, starts = None, ()
        if bagged:  # each job adds up its share, one after the other the sums
            features, starts = self.estimators_features_, _partition_estimators(len(members), self.n_jobs)[2][1:-1]
        trees, count = arrange(members, len(X), width, features, starts=starts), len(members)
        if trees is None or not labels:
            return trees and votes(trees, X, ADD, NO_INFINITY, width, count, float(count))
        threads = workers(X.size * count)
        return _labels(self, X, lambda names, out: trees.labels(X, ADD, NO_INFINITY, float(count), names, out, threads))

    return predict


def _probabilities(self, X):
    if self.n_outputs_ != 1:
        return None
    trees = arrange([self], len(X), self.n_classes_)
    return trees and votes(trees, X, ASSIGN, NO_INFINITY, self.n_classes_, 1)


def _tree_labels(self, X):
    trees = arrange([self], len(X), self.n_classes_) if self.n_outputs_ == 1 else None
    if trees is None:
        return None
    return _labels(self, X, lambda names, out: trees.labels(X, ASSIGN, NO_INFINITY, 0.0, names, out, workers(X.size)))


def _tree_values(self, X):
    trees = arrange([self], len(X)) if self.n_outputs_ == 1 else None
    return trees and votes(trees, X, ASSIGN, NO_INFINITY, 1, 1)


def boosted(self, X):
    """GradientBoostingRegressor.predict, as a column."""
    zero, members = self.init_ == "zero" if isinstance(self.init_, str) else False, self.estimators_.ravel()
    if not zero and type(self.init_) is not DummyRegressor:
        return None
    # The start is the same for all rows: the model does not look at them.
    begin = 0.0 if zero else float(_init_raw_predictions(X[:1], self.init_, self._loss, False)[0, 0])
    trees = arrange(members, len(X))
    return trees and votes(trees, X, SCALED, FINITE, 1, len(members), 0.0, float(self.learning_rate), begin)


def _by_weight(guesses, weights):
    """AdaBoostRegressor._get_median_predict"""
    rows, order = np.arange(len(guesses)), np.argsort(guesses, axis=1)
    total = np.cumsum(weights[order], axis=1)
    middle = (total >= 0.5 * total[:, -1][:, np.newaxis]).argmax(axis=1)
    return guesses[rows, order[rows, middle]]


def weighted_median(self, X):
    """AdaBoostRegressor.predict."""
    members, out = self.estimators_, np.empty(len(X))
    trees, weights = arrange(members, len(X)), np.ascontiguousarray(self.estimator_weights_[: len(members)])
    if trees is None:
        return None
    open_ = trees.medians(X, weights, FINITE, out, workers(X.size * len(members)))
    if open_ is None:
        return None
    if len(open_):  # equal guesses: their order, which is up to numpy, could matter
        guesses = votes(trees, X[open_], COLUMNS, FINITE, len(members), len(members))
        if guesses is None:
            return None
        out[open_] = _by_weight(guesses, weights)
    return out


def _of_all_classes(original):
    """AdaBoostClassifier.decision_function, and the methods that ask for it."""

    def method(self, X):
        members, count = self.estimators_, self.n_classes_
        weights = np.asarray(self.estimator_weights_[: len(members)], np.float64)
        if count < 2 or len(weights) != len(members) or not all(np.array_equal(e.classes_, self.classes_) for e in members):
            return None
        # What a tree adds for a row, by node: its weight for the class that it
        # finds, and less than nothing for the others.
        values = []
        for e, weight in zip(members, weights):
            found = e.tree_.value[:, 0].argmax(axis=1)
            own = np.full((len(found), count), -1 / (count - 1) * weight)
            own[np.arange(len(found)), found] = weight
            values.append(own)
        trees = arrange(members, len(X), count, values=values)
        votes_ = trees and votes(trees, X, ADD, FINITE, count, len(members), float(self.estimator_weights_.sum()))
        if votes_ is None:
            return None
        if count == 2:
            votes_[:, 0] *= -1
            votes_ = votes_.sum(axis=1)
        else:
            votes_ = np.asfortranarray(votes_)
        if original.__name__ == "decision_function":
            return votes_
        return original(shell(self, decision_function=lambda X: votes_), X)

    return method


def isolation(self, X):
    """IsolationForest.score_samples."""
    if self.verbose:
        return None
    members, paths = self.estimators_, zip(self._decision_path_lengths, self._average_path_length_per_tree)
    values = [np.asarray(steps + rest - 1.0, np.float64) for steps, rest in paths]
    features = None if self._max_features == X.shape[1] else self.estimators_features_
    least = float((len(members) * _average_path_length([self._max_samples]))[0])
    trees = arrange(members, len(X), 1, features, values) if least else None
    if trees is None:
        return None
    out = np.empty(len(X))
    return out if trees.scores(X, least, POWER, out, workers(X.size * len(members))) else None


def decision(self, X):
    """GradientBoostingClassifier._raw_predict."""
    zero, count = self.init_ == "zero" if isinstance(self.init_, str) else False, self.estimators_.shape[1]
    if not zero and type(self.init_) is not DummyClassifier:
        return None
    trees = arrange(self.estimators_.ravel(), len(X))
    if trees is None:
        return None
    out = np.empty((len(X), count))
    out[:] = 0.0 if zero else _init_raw_predictions(X[:1], self.init_, self._loss, True)
    done = trees.predict(X, SCALED, FINITE, float(self.learning_rate), 0.0, None, out, workers(X.size * self.estimators_.size))
    return out if done else None


def _scores(self, X):
    found = decision(self, X)
    return found.ravel() if found is not None and found.shape[1] == 1 else found


def _chances(self, X):
    found = _scores(self, X)
    return None if found is None else self._loss.predict_proba(found)


def _choices(self, X):
    found = _scores(self, X)
    if found is None:
        return None
    return self.classes_[(found >= 0).astype(int) if found.ndim == 1 else np.argmax(found, axis=1)]


def _likelihoods(self, X, classes, out):
    start = np.array([-0.5 * np.sum(np.log(2.0 * np.pi * self.var_[i, :])) for i in range(len(self.classes_))])
    prior = np.array([np.log(p) for p in self.class_prior_])
    return _core.likelihoods(X, self.theta_, self.var_, start, prior, classes, out, workers(2 * X.size * len(start)))


def likelihood(original):
    """GaussianNB._joint_log_likelihood"""

    @functools.wraps(original)
    def _joint_log_likelihood(self, X):
        free = ours() or split.in_worker()
        if free and type(self) is GaussianNB and type(X) is np.ndarray and X.ndim == 2 and _readable(X):
            try:
                out = np.empty((len(self.classes_), len(X)))
                if _likelihoods(self, X, None, out):
                    return out.T
            except Exception:
                pass  # scikit-learn has its own words for it
        return original(self, X)

    return _joint_log_likelihood


def most_likely(self, X):
    """GaussianNB.predict."""
    if X.dtype != np.float64:
        return None
    return _labels(self, X, lambda names, out: _likelihoods(self, X, names, out))


# ---- Neighbours ------------------------------------------------------------------


def points(self, X, k):
    """The points of a fitted KD tree, read anew: the arrays of the tree are
    within reach of the program. None where the search is not ours."""
    if self._fit_method != "kd_tree" or self.effective_metric_ != "euclidean" or type(self._tree) is not KDTree:
        return None
    if type(X) is not np.ndarray or X.dtype != np.float64 or not _readable(X) or not 0 < k <= MOST_NEAR:
        return None
    data, order, nodes, bounds = self._tree.get_arrays()
    if data.dtype != np.float64 or X.shape[1] != data.shape[1] or k > len(data) or len(data) > 64 * len(X):
        return None
    parts = [np.ascontiguousarray(nodes[name], np.int64) for name in ("idx_start", "idx_end", "is_leaf")]
    return _core.Points(data, order, *parts, bounds)


class Found:
    """In place of the tree of an estimator: what is nearest to the rows of X,
    looked up. The tree itself answers for others."""

    def __init__(self, tree, X, distances, places):
        self.tree, self.X, self.distances, self.places = tree, X, distances, places

    def query(self, X, k, return_distance=True):
        whole = self.X
        at, rest = divmod(X.ctypes.data - whole.ctypes.data, whole.strides[0])
        alike = type(X) is np.ndarray and X.dtype == whole.dtype and X.strides == whole.strides and X.shape[1:] == whole.shape[1:]
        if rest or at < 0 or at + len(X) > len(whole) or not alike or k != self.places.shape[1]:
            return self.tree.query(X, k, return_distance)
        places = self.places[at : at + len(X)]
        return (self.distances[at : at + len(X)], places) if return_distance else places


def nearest(estimator, X, n_neighbors=None, **_):
    """The attributes for the threads that go on from the nearest points."""
    try:
        k = estimator.n_neighbors if n_neighbors is None else n_neighbors
        near = points(estimator, X, k) if rounds_alike("distances") else None
        if near is None:
            return {}
        places, distances = np.empty((len(X), k), np.int64), np.empty((len(X), k))
        open_ = near.nearest(X, k, places, distances, None, None, workers(NEAR * X.size))
        if open_ is None:
            return {}
        if len(open_):  # equal distances: the order is that of the search
            distances[open_], places[open_] = estimator._tree.query(np.ascontiguousarray(X[open_]), k)
        return {"_tree": Found(estimator._tree, X, distances, places)}
    except Exception:
        return {}


def nearest_labels(original):
    """KNeighborsClassifier.predict where each neighbour counts the same."""

    def predict(self, X):
        k = self.n_neighbors
        if self.weights != "uniform" or self.outputs_2d_ or self._y.dtype != np.int64 or self._y.ndim != 1:
            return None
        near = points(self, X, k) if rounds_alike("distances") else None
        if near is None:
            return None
        out = np.empty(len(X), np.int64)
        open_ = near.nearest(X, k, None, None, np.ascontiguousarray(self._y), out, workers(NEAR * X.size))
        if open_ is None:
            return None
        found = self.classes_.take(out)
        if len(open_):
            found[open_] = original(self, np.ascontiguousarray(X[open_]))
        return found

    return predict


def _checked(name, kernel, inner=False):
    """`kernel` where it rounds as the compiled code that it stands in for.
    `inner`: the original calls another method that is checked as well."""

    def make(original):
        def found(self, X):
            if too_early(name, len(X) * self.estimators_.size if name == "boosting" else X.size, inner):
                return original(self, X)
            return kernel(self, X) if rounds_alike(name) else None

        return found

    return make


MOST_NEAR = 64
NEAR = 64  # the work for a query, in items per number
POWER = np._core.umath.power  # not one that a program put in its place

KERNELS = {
    StandardScaler: {"transform": standard},
    RobustScaler: {"transform": robust},
    MaxAbsScaler: {"transform": max_abs},
    MinMaxScaler: {"transform": min_max},
    Binarizer: {"transform": binarize},
    Normalizer: {"transform": normalize},
    SimpleImputer: {"transform": impute},
    PolynomialFeatures: {"transform": polynomial},
    KBinsDiscretizer: {"transform": discretize},
    TargetEncoder: {"transform": target},
    GaussianNB: {"predict": most_likely},
    tree.DecisionTreeRegressor: {"predict": _first_column(_tree_values)},
    tree.ExtraTreeRegressor: {"predict": _first_column(_tree_values)},
    tree.DecisionTreeClassifier: {"predict": _tree_labels, "predict_proba": _probabilities},
    tree.ExtraTreeClassifier: {"predict": _tree_labels, "predict_proba": _probabilities},
    ensemble.RandomForestRegressor: {"predict": _first_column(forest(False))},
    ensemble.ExtraTreesRegressor: {"predict": _first_column(forest(False))},
    ensemble.RandomForestClassifier: {"predict": forest(True, True), "predict_proba": forest(True)},
    ensemble.ExtraTreesClassifier: {"predict": forest(True, True), "predict_proba": forest(True)},
    ensemble.BaggingRegressor: {"predict": _first_column(forest(False, bagged=True))},
    ensemble.BaggingClassifier: {"predict": forest(True, True, True), "predict_proba": forest(True, bagged=True)},
    ensemble.AdaBoostRegressor: {"predict": weighted_median},
    ensemble.IsolationForest: {"score_samples": isolation},
}
# These may have to ask scikit-learn what it makes of each category.
ENCODERS = {OneHotEncoder: one_hot, OrdinalEncoder: ordinal}
# Those that need the original for some of the rows or calls, by method.
MAKERS = {
    (SplineTransformer, "transform"): _checked("splines", spline),
    (QuantileTransformer, "transform"): _checked("interpolation", to_uniform),
    (QuantileTransformer, "inverse_transform"): _checked("interpolation", from_uniform),
    (ensemble.GradientBoostingRegressor, "predict"): _checked("boosting", _first_column(boosted)),
    (ensemble.GradientBoostingClassifier, "predict"): _checked("boosting", _choices, inner=True),
    (ensemble.GradientBoostingClassifier, "predict_proba"): _checked("boosting", _chances, inner=True),
    (ensemble.GradientBoostingClassifier, "decision_function"): _checked("boosting", _scores),
    **{(cls, "transform"): make for cls, make in ENCODERS.items()},
    **{(ensemble.AdaBoostClassifier, name): _of_all_classes for name in ("predict", "predict_proba", "decision_function")},
    (KNeighborsClassifier, "predict"): nearest_labels,
}
# From where on it pays.
PAYS = {KNeighborsClassifier: _rows(MIN_QUERIES)}
