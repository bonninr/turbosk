"""Transforms and predictions in loops of turbosk's own.

Each function here takes a fitted estimator and X, and returns the result, or
None for a case that is scikit-learn's. An exception means the same: the
original then runs and reports what is wrong itself. The loops do the same
arithmetic in the same order as scikit-learn, in one pass over X that also
looks for values it does not accept.
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sparse
from sklearn import ensemble, tree
from sklearn.dummy import DummyRegressor
from sklearn.ensemble._gb import _init_raw_predictions
from sklearn.ensemble._iforest import _average_path_length
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import (
    Binarizer,
    KBinsDiscretizer,
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)
from sklearn.preprocessing._encoders import _align_api_if_sparse
from sklearn.utils._encode import _unique
from turbonum import split

from . import _core
from ._calls import MIN_ITEMS, TREES, first, ours, plain

LARGE = 1 << 23  # bytes of a result that is written past the caches
ANYTHING, NO_INFINITY, FINITE = 0, 1, 2
CENTER_DIVIDE, MULTIPLY_ADD, THRESHOLD, FILL = range(4)
ASSIGN, ADD, SCALED, COLUMNS = range(4)
BLOCK = 2048  # rows, for steps that numpy does
NODES = 4  # per row and tree, at most: more are not worth arranging anew


def share(job, count, work):
    """[job(lo, hi) for ranges of count], on threads where that pays."""
    if work < MIN_ITEMS or split.in_worker() or len(split.bounds(count)) == 1:
        return [job(0, count)]
    return split.pieces(job, split.bounds(count))


def _done(found) -> bool:
    return found is not None and all(found)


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


def _many_items(self, X) -> bool:
    return X.size >= MIN_ITEMS


def _rows(least):
    return lambda self, X: len(X) >= least


def _few_nodes(self, X) -> bool:
    return self.tree_.node_count <= NODES * len(X)


def _readable(X) -> bool:
    kinds = X.dtype.type in (np.float64, np.float32, np.int64, np.int32) and X.dtype.isnative and X.flags.aligned
    # Rows lie one after the other, if with gaps: copies of X keep that order.
    ordered = X.flags.c_contiguous or (X.ndim == 2 and X.strides[0] >= X.strides[1] * X.shape[1] > 0)
    # Results too small to be ordinary numbers go unnoticed, as in numpy.
    return kinds and ordered and len(X) > 0 and np.geterr()["under"] == "ignore"


# ---- Values one by one ---------------------------------------------------------


def _each(kind, X, a, b, check):
    if X.dtype.kind != "f" or not a.dtype == b.dtype == X.dtype:
        return None
    out = np.empty(X.shape, X.dtype)
    stream, a, b = out.nbytes >= LARGE, np.ascontiguousarray(a), np.ascontiguousarray(b)
    job = lambda lo, hi: _core.each(kind, X[lo:hi], a, b, out[lo:hi], check, stream)
    return out if _done(share(job, len(X), X.size)) else None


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


def normalize(self, X):
    if self.norm != "l2" or X.dtype.kind != "f":
        return None
    out = np.empty(X.shape, X.dtype)
    stream = out.nbytes >= LARGE

    def job(lo, hi):
        for at in range(lo, hi, BLOCK):
            part = np.ascontiguousarray(X[at : min(at + BLOCK, hi)])
            # The sums are numpy's: their order depends on the processor.
            if not _core.normalize(part, np.einsum("ij,ij->i", part, part), out[at : at + len(part)], stream):
                return False
        return True

    return out if _done(share(job, len(X), X.size)) else None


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
    stream = out.nbytes >= LARGE
    job = lambda lo, hi: _core.products(X[lo:hi], runs, bool(self.include_bias), out[lo:hi], stream)
    return out if _done(share(job, len(X), out.size)) else None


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
    stream = out.nbytes >= LARGE
    job = lambda lo, hi: _core.splines(X[lo:hi], knots, degree, below, above, out[lo:hi], stream)
    return out if _done(share(job, len(X), out.size)) else None


# ---- Categories ------------------------------------------------------------------


def _sparse(X, width, dtype, job):
    """The sparse matrix with a one in places[lo * m : hi * m] for the rows
    from lo to hi, where job(lo, hi, part of places, stream) writes them."""
    n, m = X.shape
    places, data = np.empty(X.size, np.int32), np.empty(X.size, dtype)
    stream = places.nbytes >= LARGE

    def both(lo, hi):
        if not job(lo, hi, places[lo * m : hi * m], stream):
            return False
        _core.ones(data[lo * m : hi * m], stream)
        return True

    if X.size >= 1 << 31 or not _done(share(both, n, X.size)):
        return None
    indptr = np.arange(0, X.size + 1, m, dtype=np.int32)
    return _align_api_if_sparse(sparse.csr_array((data, places, indptr), shape=(n, width)))


def discretize(self, X):
    if X.dtype != np.float64 or self.dtype not in (None, np.float64) or self.encode == "onehot-dense":
        return None
    edges = [np.ascontiguousarray(e[1:-1]) for e in self.bin_edges_]
    if self.encode == "ordinal":
        out = np.empty(X.shape, X.dtype)
        stream = out.nbytes >= LARGE
        return out if _done(share(lambda lo, hi: _core.bins(X[lo:hi], edges, None, out[lo:hi], stream), len(X), X.size)) else None
    encoder = self._encoder
    if encoder._drop_idx_after_grouping is not None or encoder._infrequent_enabled or not encoder.sparse_output:
        return None
    if [len(c) for c in encoder.categories_] != [len(e) + 1 for e in edges]:
        return None
    begin = np.cumsum([0, *encoder._n_features_outs]).astype(np.int32)
    return _sparse(X, int(begin[-1]), X.dtype, lambda lo, hi, places, stream: _core.bins(X[lo:hi], edges, begin[:-1], places, stream))


def _numbers(categories, dtype) -> bool:
    return all(c.dtype == dtype and len(c) and (dtype.kind != "f" or not np.isinf(c).any()) for c in categories)


def probe(categories):
    """A small table with every category in it, for scikit-learn to transform."""
    rows = max(map(len, categories))
    return np.stack([np.concatenate([c, np.full(rows - len(c), c[0], c.dtype)]) for c in categories], axis=1)


def _worth(X, categories) -> bool:
    return X.size >= MIN_ITEMS and max(map(len, categories)) * len(categories) * 8 <= X.size


def one_hot(original):
    def transform(self, X):
        cats, m = self.categories_, X.shape[1]
        if self._drop_idx_after_grouping is not None or not self.sparse_output:
            return None
        if not _numbers(cats, X.dtype) or not _worth(X, cats):
            return None
        known = probe(cats)
        small = original(self, known)
        if small.nnz != known.size or small.indices.dtype != np.int32:
            return None
        tables = np.zeros((m, len(known) + 1), np.int32)
        tables[:, 1:] = small.indices.reshape(known.shape).T
        encoder = _core.Encoder([np.ascontiguousarray(c) for c in cats])
        found = lambda lo, hi, places, stream: not encoder.places(X[lo:hi], tables, places, stream)
        return _sparse(X, small.shape[1], small.data.dtype, found)

    return transform


def _values(X, cats, tables, unknown_is_fine, known=None):
    """tables[j, code + 1] for the categories of X, in Fortran order."""
    out = np.empty(X.shape, tables.dtype, order="F")
    encoder, stream = _core.Encoder([np.ascontiguousarray(c) for c in cats]), out.nbytes >= LARGE

    def job(lo, hi):
        return encoder.values(X[lo:hi], tables, out[lo:hi], None if known is None else known[lo:hi], stream)

    found = share(job, len(X), X.size)
    if found is None or max(found) > (1 if unknown_is_fine else 0):
        return None
    return out


def _encoded(self, X, original, unknown, unknown_is_fine):
    cats = self.categories_
    if not _numbers(cats, X.dtype) or not _worth(X, cats):
        return None
    known = probe(cats)
    small = original(self, known)
    if small.dtype != np.float64 or small.shape != known.shape:
        return None
    tables = np.empty((X.shape[1], len(known) + 1))
    tables[:, 0], tables[:, 1:] = unknown, small.T
    return _values(X, cats, tables, unknown_is_fine)


def ordinal(original):
    def transform(self, X):
        coded = self.handle_unknown == "use_encoded_value"
        return _encoded(self, X, original, self.unknown_value if coded else 0, coded)

    return transform


def target(original):
    def transform(self, X):
        if self.target_type_ == "multiclass":
            return None
        return _encoded(self, X, original, self.target_mean_, True)

    return transform


def codes(self, X):
    """What _BaseEncoder._transform gives TargetEncoder: codes, and which of
    the values are known."""
    cats = self.categories_
    if self._infrequent_enabled or not _numbers(cats, X.dtype) or not _worth(X, cats):
        return None
    tables = np.tile(np.arange(-1, max(map(len, cats)), dtype=np.int64), (len(cats), 1))
    known = np.empty(X.shape, bool, order="F")
    found = _values(X, cats, tables, True, known)
    return None if found is None else (found, known)


def encode(values, uniques, return_diff):
    """The codes of a long line of numbers or fixed-width text."""
    out = np.empty(len(values), np.int64)
    if values.dtype.kind == "U":
        words = _core.Words(uniques)
        found = share(lambda lo, hi: not words.codes(values[lo:hi], out[lo:hi]), len(values), len(values))
    else:
        if uniques.dtype != values.dtype:
            return None
        encoder = _core.Encoder([np.ascontiguousarray(uniques)])
        table = np.arange(-1, len(uniques), dtype=np.int64)[None]
        stream = out.nbytes >= LARGE
        found = share(lambda lo, hi: encoder.values(values[lo:hi], table, out[lo:hi], None, stream), len(values), len(values))
    if found is None:
        return None
    return (out, _unique(values[out == -1] if any(found) else values[:0])) if return_diff else out


def count_values(X):
    """[(different values, how often)] of the columns of X, or None."""
    if X.dtype.type not in (np.float64, np.float32, np.int64, np.int32) or not X.dtype.isnative or not X.flags.aligned:
        return None
    found = share(lambda lo, hi: _core.count_values(X[lo:hi]), len(X), X.size)
    if found is None or any(part is None for part in found):
        return None
    if len(found) == 1:
        return found[0]
    joined = []
    for parts in zip(*found):
        values, at = np.unique(np.concatenate([v for v, _ in parts]), return_inverse=True)
        counts = np.zeros(len(values), np.int64)
        np.add.at(counts, at, np.concatenate([c for _, c in parts]))
        joined.append((values, counts))
    return joined


def confusion(y, z, labels):
    """How often each label is in y, in z, and in both at the same place."""
    encoder = _core.Encoder([np.ascontiguousarray(labels)])

    def job(lo, hi):
        part = np.empty((3, len(labels)), np.int64)
        return None if encoder.agreement(y[lo:hi], z[lo:hi], part) else part

    found = share(job, len(y), len(y))
    return None if found is None or any(part is None for part in found) else sum(found[1:], found[0])


# ---- Trees -----------------------------------------------------------------------


def arrange(estimators, rows, width=1, features=None, values=None):
    """The trees of some estimators in one piece of memory, or None."""
    trees, held = _core.Trees(width), [e.tree_ for e in estimators]
    if sum(t.node_count for t in held) > NODES * rows * len(held):
        return None
    for k, (e, t) in enumerate(zip(estimators, held)):
        if type(e) not in TREES or e.is_categorical_ is not None or t.n_outputs != 1:
            return None
        own = t.value.reshape(t.node_count, -1) if values is None else values[k].reshape(-1, 1)
        chosen = None if features is None else np.ascontiguousarray(features[k], np.int64)
        if own.shape[1] != width:
            return None
        arrays = t.children_left, t.children_right, t.feature, t.threshold, t.missing_go_to_left
        if not trees.add(*arrays, np.ascontiguousarray(own), chosen, t.n_features):
            return None
    return trees


def _votes(trees, X, vote, check, outputs, count, finish=None, divisor=0.0):
    """The result of the trees for X. `finish` turns that of some rows into
    what is returned for them."""
    out = np.empty((len(X), outputs)) if finish is None else None

    def job(lo, hi):
        part = np.empty((hi - lo, outputs)) if finish else out[lo:hi]
        if not trees.predict(X[lo:hi], vote, check, 1.0, divisor, part):
            return None
        return finish(part) if finish else True

    found = share(job, len(X), X.size * count)
    if found is None or any(part is None for part in found):
        return None
    return out if finish is None else np.concatenate(found)


def _labels(self):
    return lambda votes: self.classes_.take(np.argmax(votes, axis=1), axis=0)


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
        trees = arrange(members, len(X), width, self.estimators_features_ if bagged else None)
        finish = _labels(self) if labels else None
        return trees and _votes(trees, X, ADD, NO_INFINITY, width, len(members), finish, float(len(members)))

    return predict


def _probabilities(self, X):
    if self.n_outputs_ != 1:
        return None
    trees = arrange([self], len(X), self.n_classes_)
    return trees and _votes(trees, X, ASSIGN, NO_INFINITY, self.n_classes_, 1)


def _tree_labels(self, X):
    if self.n_outputs_ != 1:
        return None
    trees = arrange([self], len(X), self.n_classes_)
    return trees and _votes(trees, X, ASSIGN, NO_INFINITY, self.n_classes_, 1, _labels(self))


def _tree_values(self, X):
    trees = arrange([self], len(X)) if self.n_outputs_ == 1 else None
    return trees and _votes(trees, X, ASSIGN, NO_INFINITY, 1, 1)


def boosted(self, X):
    """GradientBoostingRegressor.predict."""
    zero, members = self.init_ == "zero" if isinstance(self.init_, str) else False, self.estimators_.ravel()
    if not zero and type(self.init_) is not DummyRegressor:
        return None
    trees = arrange(members, len(X))
    if trees is None:
        return None
    out = np.empty((len(X), 1))

    def job(lo, hi):
        # The start is the same for all rows: the model does not look at them.
        out[lo:hi] = 0.0 if zero else _init_raw_predictions(X[lo:hi], self.init_, self._loss, False)
        return trees.predict(X[lo:hi], SCALED, FINITE, float(self.learning_rate), 0.0, out[lo:hi])

    return out[:, 0] if _done(share(job, len(X), X.size * len(members))) else None


def weighted_median(self, X):
    """AdaBoostRegressor.predict."""
    members = self.estimators_
    trees, weights = arrange(members, len(X)), self.estimator_weights_
    if trees is None:
        return None

    def job(lo, hi):
        found, held = np.empty(hi - lo), np.empty((BLOCK, len(members)))
        for at in range(lo, hi, BLOCK):
            part = X[at : min(at + BLOCK, hi)]
            guesses, rows = held[: len(part)], np.arange(len(part))
            if not trees.predict(part, COLUMNS, FINITE, 1.0, 0.0, guesses):
                return None
            order = np.argsort(guesses, axis=1)
            total = np.cumsum(weights[order], axis=1)
            middle = (total >= 0.5 * total[:, -1][:, np.newaxis]).argmax(axis=1)
            found[at - lo : at - lo + len(part)] = guesses[rows, order[rows, middle]]
        return found

    found = share(job, len(X), X.size * len(members))
    return None if found is None or any(part is None for part in found) else np.concatenate(found)


def isolation(self, X):
    """IsolationForest.score_samples."""
    if self.verbose:
        return None
    members, paths = self.estimators_, zip(self._decision_path_lengths, self._average_path_length_per_tree)
    values = [np.asarray(steps + rest - 1.0, np.float64) for steps, rest in paths]
    features = None if self._max_features == X.shape[1] else self.estimators_features_
    trees = arrange(members, len(X), 1, features, values)
    least = len(members) * _average_path_length([self._max_samples])

    def finish(depths):
        depths = depths[:, 0]
        return -(2 ** (-np.divide(depths, least, out=np.ones_like(depths), where=least != 0)))

    return trees and _votes(trees, X, ADD, ANYTHING, 1, len(members), finish)


def raw_predict(original):
    """BaseGradientBoosting._raw_predict for some of the rows, with the trees
    that `arranged` prepared for all of them."""

    @functools.wraps(original)
    def _raw_predict(self, X):
        trees = vars(self).get("_arranged")
        if trees is None or type(X) is not np.ndarray or X.dtype != np.float32 or not X.flags.c_contiguous:
            return original(self, X)
        start = self._raw_predict_init(X)
        out = np.array(start, np.float64, order="C")
        if not trees.predict(X, SCALED, FINITE, float(self.learning_rate), 0.0, out):
            return original(self, X)
        return out if start.flags.c_contiguous else np.asfortranarray(out)

    return _raw_predict


def arranged(estimator, X):
    """The attribute that raw_predict looks for."""
    if type(estimator) is not ensemble.GradientBoostingClassifier:
        return {}
    try:
        trees = arrange(estimator.estimators_.ravel(), len(X))
    except Exception:
        trees = None
    return {} if trees is None else {"_arranged": trees}


def likelihood(original):
    """GaussianNB._joint_log_likelihood, in the thread that asks for it."""

    @functools.wraps(original)
    def _joint_log_likelihood(self, X):
        if split.in_worker() and type(self) is GaussianNB and type(X) is np.ndarray and X.ndim == 2 and _readable(X):
            try:
                start = np.array([-0.5 * np.sum(np.log(2.0 * np.pi * self.var_[i, :])) for i in range(len(self.classes_))])
                prior = np.array([np.log(p) for p in self.class_prior_])
                out = np.empty((len(start), len(X)))
                if _core.likelihoods(X, self.theta_, self.var_, start, prior, out):
                    return out.T
            except Exception:
                pass  # scikit-learn has its own words for it
        return original(self, X)

    return _joint_log_likelihood


KERNELS = {
    StandardScaler: {"transform": standard},
    RobustScaler: {"transform": robust},
    MaxAbsScaler: {"transform": max_abs},
    MinMaxScaler: {"transform": min_max},
    Binarizer: {"transform": binarize},
    Normalizer: {"transform": normalize},
    SimpleImputer: {"transform": impute},
    PolynomialFeatures: {"transform": polynomial},
    SplineTransformer: {"transform": spline},
    KBinsDiscretizer: {"transform": discretize},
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
    ensemble.GradientBoostingRegressor: {"predict": boosted},
    ensemble.AdaBoostRegressor: {"predict": weighted_median},
    ensemble.IsolationForest: {"score_samples": isolation},
}
# These ask scikit-learn what it makes of each category.
ENCODERS = {OneHotEncoder: one_hot, OrdinalEncoder: ordinal, TargetEncoder: target}
# From where on it pays to arrange the trees or to look at the categories.
PAYS = {
    **dict.fromkeys(ENCODERS, _many_items),
    **dict.fromkeys(TREES, _few_nodes),
    **dict.fromkeys((ensemble.RandomForestRegressor, ensemble.ExtraTreesRegressor, ensemble.BaggingRegressor), _rows(64)),
    **dict.fromkeys((ensemble.RandomForestClassifier, ensemble.ExtraTreesClassifier, ensemble.BaggingClassifier), _rows(64)),
    **dict.fromkeys((ensemble.AdaBoostRegressor, ensemble.IsolationForest), _rows(64)),
    ensemble.GradientBoostingRegressor: _rows(1000),  # where a tree costs least
}
