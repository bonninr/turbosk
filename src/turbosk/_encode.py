"""Categories and labels: the steps that the encoders and metrics share."""
from __future__ import annotations

import functools
import inspect
import threading
import warnings
import weakref

import numpy as np
from sklearn.metrics import _classification, _ranking
from sklearn.model_selection import KFold, StratifiedKFold, check_cv
from sklearn.preprocessing import TargetEncoder
from sklearn.utils import check_array
from sklearn.utils._encode import _nandict
from sklearn.utils._set_output import _wrap_data_with_container

from . import _columns, _core, _kernels
from ._calls import MIN_ITEMS, is_table, ours, pieces, plain, shell
from ._columns import ENCODERS
from ._fit import FEW, assume, fresh, splits
from ._frames import is_frame, is_line
from ._rounding import rounds_alike

_LISTS = dict.fromkeys(("categories_", "_infrequent_indices", "_default_to_infrequent_mappings"), 0)


LINE = 1 << 13  # items of a line
FEW_SCORES = 1000  # rows, from where on the loop pays
SMOOTH = -1.0  # as far as the variances say
MOST_FOLDS = 8  # that the loop adds up at once
_held = threading.local()


def attempt(kernel, *args):
    """None if the kernel cannot: the original then says why."""
    try:
        return kernel(*args)
    except Exception:
        return None


def encoder_fit(original):
    """_BaseEncoder._fit on the different values of each column or, where there
    are many, by columns. Its callers go on from there with all categories."""

    @functools.wraps(original)
    def _fit(self, X, **kwargs):
        if type(self) in ENCODERS and is_frame(X):
            found = _columns.fit(self, original, X, kwargs)
            if found is not None:
                return found
        if type(self) in ENCODERS and splits(self, X, "biufUS", FEW):
            values = None if _counts(self, kwargs) else _different(X)
            if values is not None:
                return _from_values(self, original, values, len(X), kwargs)
            given, count = self.categories, X.shape[1]
            if isinstance(given, str) or len(given) == count:

                def job(lo, hi):
                    part = fresh(self, categories=given if isinstance(given, str) else given[lo:hi])
                    return part, original(part, X[:, lo:hi], **kwargs)

                found = pieces(job, count, work=16 * X.size if X.dtype.kind in "US" else X.size // 4)
                if found is not None:
                    parts, outputs = zip(*found)
                    assume(self, parts, count, _LISTS)
                    return _outputs(parts, outputs)
        return original(self, X, **kwargs)

    return _fit


def _counts(encoder, kwargs) -> bool:
    """Whether the fit asks how often each category occurs."""
    limits = getattr(encoder, "max_categories", None), getattr(encoder, "min_frequency", None)
    return kwargs.get("return_counts", False) or limits != (None, None)


def _different(X):
    """The different values of each column, or None for too many."""
    found = _kernels.count_values(X)
    if found is None or 2 * max(len(values) for values, _ in found) > len(X):
        return None
    return [values for values, _ in found]


def _from_values(self, original, values, n_samples, kwargs):
    """The fit of an encoder from the different values of each column."""
    small = _kernels.probe(values)
    gaps = {j: len(own) - 1 for j, own in enumerate(values) if own[-1] != own[-1]}
    if self.categories != "auto" or (gaps and kwargs.get("ensure_all_finite", True) != "allow-nan"):
        return {**original(self, small, **kwargs), "n_samples": n_samples}
    # One column for the checks and the other attributes.
    output = original(self, small[:, :1], **kwargs)
    self.n_features_in_, self.categories_ = len(values), values
    return {**output, "n_samples": n_samples, **({"missing_indices": gaps} if "missing_indices" in output else {})}


def _outputs(parts, outputs):
    whole, start = dict(outputs[0]), 0
    if "category_counts" in whole:
        whole["category_counts"] = [counts for output in outputs for counts in output["category_counts"]]
    missing = {}
    for part, output in zip(parts, outputs):
        missing.update({start + i: at for i, at in output.get("missing_indices", {}).items()})
        start += part.n_features_in_
    if "missing_indices" in whole:
        whole["missing_indices"] = missing
    return whole


def encoder_transform(original):
    """_BaseEncoder._transform for text, and for TargetEncoder, which calls it
    while it fits. For numbers the others have loops for their transform."""

    @functools.wraps(original)
    def _transform(self, X, **kwargs):
        if type(self) is TargetEncoder and is_frame(X) and not _columns.stands_in(X):
            found = attempt(_columns.codes, self, X)
            return original(self, X, **kwargs) if found is None else found
        if type(self) in ENCODERS and type(X) is np.ndarray and X.ndim == 2 and ours():
            text = X.dtype.kind == "U"
            if text or (type(self) is TargetEncoder and is_table(X) and X.size >= MIN_ITEMS):
                if not hasattr(self, "feature_names_in_") and X.shape[1] == self.n_features_in_:
                    found = attempt(_kernels.words if text else _kernels.codes, self, X)
                    if found is not None:
                        return found
        return original(self, X, **kwargs)

    return _transform


def _numbered(codes):
    """Codes of one byte in the form that scikit-learn has them."""
    return np.where(codes == _kernels.UNKNOWN, -1, codes.astype(np.int64, order="F"))


def target_means(auto):
    """The encodings of TargetEncoder, a list with an array per column. The
    codes are those of `encoder_transform` above or those of scikit-learn."""

    def patch(original):
        @functools.wraps(original)
        def encodings(X_int, y, n_categories, *args):
            if X_int.dtype == np.uint8:
                smooth, mean, variance = (SMOOTH, *args[:2]) if auto else (float(args[0]), args[1], 0.0)
                rows = args[2] if len(args) > 2 else None
                counts, work = n_categories.tolist(), 4 * len(y) * X_int.shape[1]
                same = rounds_alike("encodings")
                found = attempt(_core.target_means, X_int, y, counts, smooth, mean, variance, rows, _kernels.workers(work)) if same else None
                if found is not None:
                    return found
                X_int = _numbered(X_int)
            if X_int.size >= MIN_ITEMS and X_int.shape[1] > 1 and ours():
                found = pieces(lambda lo, hi: original(X_int[:, lo:hi], y, n_categories[lo:hi], *args), X_int.shape[1])
                if found is not None:
                    return sum(found, [])
            return original(X_int, y, n_categories, *args)

        return encodings

    return patch


def target_values(original):
    """TargetEncoder._transform_X_ordinal, which writes column by column."""

    @functools.wraps(original)
    def _transform_X_ordinal(self, X_out, X_ordinal, X_unknown_mask, row_indices, encodings, target_mean):
        many = self.target_type_ == "multiclass"
        if X_ordinal.dtype == np.uint8:
            means = target_mean if many else [target_mean]

            def look_up(lo, hi):
                for e in range(lo, hi):
                    codes, mean = X_ordinal[:, e // len(means)], means[e % len(means)]
                    table = np.full(_kernels.UNKNOWN + 1, mean, np.float64)
                    table[: len(encodings[e])] = encodings[e]
                    X_out[row_indices, e] = table[codes[row_indices]]
                    X_out[X_unknown_mask[:, e // len(means)], e] = mean
                return True

            if X_ordinal.size < MIN_ITEMS or not ours() or pieces(look_up, len(encodings)) is None:
                look_up(0, len(encodings))
            return None

        def job(lo, hi):
            some = slice(None), slice(lo, hi)
            original(self, X_out[some], X_ordinal[some], X_unknown_mask[some], row_indices, encodings[lo:hi], target_mean)

        if type(self) is TargetEncoder and not many and X_ordinal.size >= MIN_ITEMS and ours():
            if len(encodings) == X_ordinal.shape[1] and pieces(job, len(encodings)) is not None:
                return None
        return original(self, X_out, X_ordinal, X_unknown_mask, row_indices, encodings, target_mean)

    return _transform_X_ordinal


def target_encodings(original):
    """TargetEncoder._fit_encodings_all, or what `target_fit_transform` has of it."""

    @functools.wraps(original)
    def _fit_encodings_all(self, X, y):
        ready = getattr(_held, "ready", None)
        if ready is not None and ready[0] is self and ready[1] is X and ready[2] is y:
            _held.ready = None
            return ready[3]
        with _columns.remembered():
            return original(self, X, y)

    return _fit_encodings_all


def target_fit_transform(original):
    """TargetEncoder.fit_transform with all folds written in one go: one after
    the other they go through the memory of the result again and again."""

    @functools.wraps(original)
    def fit_transform(self, X, y, **params):
        framed = type(self) is TargetEncoder and is_frame(X) and ours() and not hasattr(self, "_skl_callbacks")
        whole = framed or (splits(self, X, "biuf") and plain(self, TargetEncoder, X))
        if not params and whole and (type(y) is np.ndarray or (framed and is_line(y))):
            given = {name: getattr(self, name) for name in ("shuffle", "random_state") if getattr(self, name) != "deprecated"}
            generator, out = given.get("random_state"), None
            state = np.random.get_state(legacy=False)
            if not isinstance(generator, np.random.RandomState):  # it would have to go back if this fails
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error")
                        out = _fold_by_fold(self, X, y, {"shuffle": True, **given})
                except Exception:
                    np.random.set_state(state)
            if out is not None:
                if given:
                    _warn(self, inspect.unwrap(original))
                return _wrap_data_with_container("transform", out, X, self) if framed else out
            try:
                return original(self, X, y)
            finally:
                _held.ready = None
        return original(self, X, y, **params)

    return fit_transform


def _warn(encoder, fit_transform):
    """What scikit-learn says about the parameters of an encoder, from its own
    lines: these end at a cv that is none."""
    twin = shell(encoder, cv="none", _fit_encodings_all=lambda X, y: (None,) * 4)
    try:
        fit_transform(twin, None, None)
    except ValueError:
        pass


def _fold_by_fold(self, X, y, drawing):
    self._validate_params()
    ready = codes, _, target, n_categories = self._fit_encodings_all(X, y)
    _held.ready = self, X, y, ready  # for the original, if it has to go on
    binary = self.target_type_ == "binary"  # as 0 and 1
    if codes.dtype != np.uint8 or not rounds_alike("encodings") or not (binary or (self.target_type_ == "continuous" and target.dtype == np.float64)):
        raise ValueError
    fold, count = _folds(check_cv(self.cv, y, classifier=binary, **drawing), X, y)
    target, smooth = np.asarray(target, np.float64), SMOOTH if self.smooth == "auto" else float(self.smooth)
    threads = _kernels.workers(4 * X.size)
    tables = _core.fold_means(codes, fold, count, target, n_categories.tolist(), smooth, threads)
    # The last fold writes its mean to all rows without a code.
    tables[:, :, _kernels.UNKNOWN] = tables[-1, 0, _kernels.UNKNOWN]
    out = np.empty(X.shape, order="F")
    _core.fold_values(codes, fold, tables, out, threads)
    _held.ready = None
    return out


def _folds(cv, X, y):
    """The number of the fold that tests each row, and how many there are."""
    if type(cv) not in (KFold, StratifiedKFold) or not 2 <= cv.n_splits <= min(MOST_FOLDS, len(X)):
        raise ValueError
    if type(cv) is StratifiedKFold:
        return cv._make_test_folds(X, check_array(y, input_name="y", ensure_2d=False, dtype=None)).astype(np.uint8), cv.n_splits
    fold = np.empty(len(X), np.uint8)
    for k, test in enumerate(cv._iter_test_indices(X)):
        fold[test] = k
    return fold, cv.n_splits


def encode(original):
    """The place of each value among the categories."""

    @functools.wraps(original)
    def _encode(values, *, uniques, return_diff=False):
        if type(values) is type(uniques) is np.ndarray and values.ndim == uniques.ndim == 1 and values.size >= LINE:
            if values.dtype.kind in "iufU" and uniques.dtype.kind in "iufU" and ours():
                found = attempt(_kernels.encode, values, uniques, return_diff)
                if found is not None:
                    return found
        return original(values, uniques=uniques, return_diff=return_diff)

    return _encode


def map_to_integer(original):
    """The same table for an array of strings, read without a Python loop."""

    @functools.wraps(original)
    def _map_to_integer(values, uniques):
        if type(values) is not np.ndarray or values.dtype.kind != "U" or values.ndim != 1 or not len(values):
            return original(values, uniques)
        return np.fromiter(map(_nandict(uniques).__getitem__, values.tolist()), int, len(values))

    return _map_to_integer


def checked_targets(original):
    """_check_targets, whose results hold for the arrays that it returned: they
    are its own views, which do not leave the metric that asked for them."""

    @functools.wraps(original)
    def _check_targets(y_true, y_pred, sample_weight=None, **kwargs):
        if sample_weight is None:
            last = getattr(_held, "checked", None)
            if _same_targets(last, y_true, y_pred):
                return last[2], last[3].copy(), y_true, y_pred, None
        found = original(y_true, y_pred, sample_weight, **kwargs)
        kind, labels, y, z, _ = found
        if sample_weight is None and type(y) is type(z) is np.ndarray and y is not y_true and z is not y_pred:
            if 2 * len(labels) <= len(y):  # with more, each check has a warning
                _held.checked = weakref.ref(y), weakref.ref(z), kind, labels, {}
        return found

    return _check_targets


def _same_targets(last, y_true, y_pred) -> bool:
    return last is not None and last[0]() is y_true is not None and last[1]() is y_pred is not None


def confusion_matrices(original):
    """multilabel_confusion_matrix of two lines of numbers, counted in one go.
    The averages of a report ask for the same one again."""

    @functools.wraps(original)
    def multilabel_confusion_matrix(y_true, y_pred, *, sample_weight=None, labels=None, samplewise=False):
        found, key, last = None, None, getattr(_held, "checked", None)
        if type(y_true) is type(y_pred) is np.ndarray and sample_weight is None and not samplewise and ours():
            if _same_targets(last, y_true, y_pred) and type(labels) is np.ndarray and labels.dtype.kind in "biufU":
                key = labels.dtype.str, labels.tobytes()
                if key in last[4]:
                    return last[4][key].copy()
            found = _counted(y_true, y_pred, labels)
        if found is None:
            found = original(y_true, y_pred, sample_weight=sample_weight, labels=labels, samplewise=samplewise)
        if key is not None:
            last[4][key] = found.copy()
        return found

    return multilabel_confusion_matrix


def _counted(y_true, y_pred, labels):
    """The matrices of whole or real numbers, or None."""
    if y_true.ndim != 1 or y_pred.ndim != 1 or not len(y_true):
        return None
    try:
        with warnings.catch_warnings():  # they are the original's to give
            warnings.simplefilter("error")
            kind, present, y, z, _ = _classification._check_targets(y_true, y_pred)
    except Exception:
        return None
    if kind not in ("binary", "multiclass") or not (labels is None or np.array_equal(labels, present)):
        return None
    if any(line.dtype.kind in "bu" or line.dtype != y.dtype for line in (y, z, present)):
        if any(line.dtype.kind not in "biu" or line.dtype == np.uint64 for line in (y, z, present)):
            return None
        y, z, present = (line.astype(np.int64, copy=False) for line in (y, z, present))
    found = attempt(_kernels.confusion, y, z, present) if y.dtype.kind in "if" else None
    if found is None or not found[2].any():  # then the counts are floats
        return None
    true, predicted, both = found
    rest = len(y) - predicted - true + both
    return np.stack([rest, predicted - both, true - both, both]).T.reshape(-1, 2, 2)


def _is_area(metric) -> bool:
    """Whether it is roc_auc_score for two classes, without a limit."""
    if metric is _ranking._binary_roc_auc_score:
        return True
    fits = type(metric) is functools.partial and metric.func is _ranking._binary_roc_auc_score and not metric.args
    return fits and set(metric.keywords) <= {"max_fpr"} and metric.keywords.get("max_fpr") in (None, 1)


def class_scores(original):
    """_average_binary_score: a score per class, computed ahead on threads and
    handed to scikit-learn, which checks and averages."""

    @functools.wraps(original)
    def _average_binary_score(binary_metric, y_true_encoded, y_score, average, sample_weight=None):
        y, scores = y_true_encoded, y_score
        if type(y) is type(scores) is np.ndarray and y.ndim == scores.ndim == 1:
            y, scores = y[:, None], scores[:, None]
        alike = is_table(y) and is_table(scores) and y.shape == scores.shape and ours()
        # Weights change the type of y in a weighted average.
        known = average in (None, "macro") or (average == "weighted" and sample_weight is None)
        found = None
        if alike and known and sample_weight is None and scores.dtype == np.float64 and len(y) >= FEW_SCORES and _is_area(binary_metric):
            areas = attempt(_core.areas, y, scores, _kernels.workers(32 * y.size))
            if areas is not None:
                found = areas.tolist()
                if y.shape[1] > 1 and average != "weighted":
                    y_true_encoded, y_score = np.eye(2, len(found), dtype=y.dtype), np.zeros((2, len(found)))  # looked at already
        if found is None and alike and known and y.shape[1] > 1 and y.size >= MIN_ITEMS:

            def job(lo, hi):
                return [binary_metric(y[:, c].copy(), scores[:, c].copy(), sample_weight=sample_weight) for c in range(lo, hi)]

            found = pieces(job, y.shape[1])
            found = None if found is None else sum(found, [])
        if found is not None:
            ready = iter(found)
            return original(lambda *_, **__: next(ready), y_true_encoded, y_score, average, sample_weight=sample_weight)
        return original(binary_metric, y_true_encoded, y_score, average, sample_weight=sample_weight)

    return _average_binary_score
