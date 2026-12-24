"""Categories and labels: the steps that the encoders and metrics share."""
from __future__ import annotations

import functools

import numpy as np
from sklearn.metrics._classification import _check_targets
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.utils._encode import _nandict

from . import _kernels
from ._calls import MIN_ITEMS, is_table, ours, pieces
from ._fit import assume, fresh, splits

ENCODERS = (OneHotEncoder, OrdinalEncoder, TargetEncoder)
_LISTS = dict.fromkeys(("categories_", "_infrequent_indices", "_default_to_infrequent_mappings"), 0)


LINE = 1 << 13  # items of a line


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
        if type(self) in ENCODERS and splits(self, X, "biufUS"):
            small = None if _counts(self, kwargs) else _different(X)
            if small is not None:
                return {**original(self, small, **kwargs), "n_samples": len(X)}
            given, count = self.categories, X.shape[1]
            if isinstance(given, str) or len(given) == count:

                def job(lo, hi):
                    part = fresh(self, categories=given if isinstance(given, str) else given[lo:hi])
                    return part, original(part, X[:, lo:hi], **kwargs)

                found = pieces(job, count)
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
    """A small table with the same different values in each column, or None."""
    found = _kernels.count_values(X)
    if found is None or 2 * max(len(values) for values, _ in found) > len(X):
        return None
    return _kernels.probe([values for values, _ in found])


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
    """_BaseEncoder._transform for TargetEncoder, which calls it while it
    fits. The others have loops for their transform as a whole."""

    @functools.wraps(original)
    def _transform(self, X, **kwargs):
        if type(self) is TargetEncoder and is_table(X) and X.size >= MIN_ITEMS and ours():
            if not hasattr(self, "feature_names_in_") and X.shape[1] == self.n_features_in_:
                found = attempt(_kernels.codes, self, X)
                if found is not None:
                    return found
        return original(self, X, **kwargs)

    return _transform


def target_means(original):
    """The encodings of TargetEncoder, a list with an array per column."""

    @functools.wraps(original)
    def encodings(X_int, y, n_categories, *args):
        if X_int.size >= MIN_ITEMS and X_int.shape[1] > 1 and ours():
            found = pieces(lambda lo, hi: original(X_int[:, lo:hi], y, n_categories[lo:hi], *args), X_int.shape[1])
            if found is not None:
                return sum(found, [])
        return original(X_int, y, n_categories, *args)

    return encodings


def target_values(original):
    """TargetEncoder._transform_X_ordinal, which writes column by column."""

    @functools.wraps(original)
    def _transform_X_ordinal(self, X_out, X_ordinal, X_unknown_mask, row_indices, encodings, target_mean):
        def job(lo, hi):
            some = slice(None), slice(lo, hi)
            original(self, X_out[some], X_ordinal[some], X_unknown_mask[some], row_indices, encodings[lo:hi], target_mean)

        if type(self) is TargetEncoder and self.target_type_ != "multiclass" and X_ordinal.size >= MIN_ITEMS and ours():
            if len(encodings) == X_ordinal.shape[1] and pieces(job, len(encodings)) is not None:
                return
        original(self, X_out, X_ordinal, X_unknown_mask, row_indices, encodings, target_mean)

    return _transform_X_ordinal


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


def confusion_matrices(original):
    """multilabel_confusion_matrix of two lines of numbers, counted in one go."""

    @functools.wraps(original)
    def multilabel_confusion_matrix(y_true, y_pred, *, sample_weight=None, labels=None, samplewise=False):
        long = type(y_true) is type(y_pred) is np.ndarray and y_true.ndim == y_pred.ndim == 1 and y_true.size >= LINE
        if long and sample_weight is None and not samplewise and ours():
            kind, present, y, z, _ = _check_targets(y_true, y_pred)
            if kind in ("binary", "multiclass") and (labels is None or np.array_equal(labels, present)):
                if y.dtype == z.dtype == present.dtype and y.dtype.kind in "iuf":
                    found = attempt(_kernels.confusion, y, z, present)
                    if found is not None and found[2].any():  # else the counts are floats
                        true, predicted, both = found
                        rest = len(y) - predicted - true + both
                        return np.stack([rest, predicted - both, true - both, both]).T.reshape(-1, 2, 2)
        return original(y_true, y_pred, sample_weight=sample_weight, labels=labels, samplewise=samplewise)

    return multilabel_confusion_matrix


def class_scores(original):
    """_average_binary_score: a score per class, computed ahead on threads and
    handed to scikit-learn, which checks and averages."""

    @functools.wraps(original)
    def _average_binary_score(binary_metric, y_true_encoded, y_score, average, sample_weight=None):
        y = y_true_encoded
        alike = is_table(y) and is_table(y_score) and y.shape == y_score.shape and y.shape[1] > 1
        # Weights change the type of y in a weighted average.
        known = average in (None, "macro") or (average == "weighted" and sample_weight is None)
        if alike and known and y.size >= MIN_ITEMS and ours():

            def job(lo, hi):
                return [binary_metric(y[:, c].copy(), y_score[:, c].copy(), sample_weight=sample_weight) for c in range(lo, hi)]

            found = pieces(job, y.shape[1])
            if found is not None:
                scores = iter(sum(found, []))
                return original(lambda *_, **__: next(scores), y, y_score, average, sample_weight=sample_weight)
        return original(binary_metric, y, y_score, average, sample_weight=sample_weight)

    return _average_binary_score
