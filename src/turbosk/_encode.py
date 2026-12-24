"""Categories and labels: the steps that the encoders and metrics share."""
from __future__ import annotations

import functools

import numpy as np
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.utils._encode import _nandict, _unique

from ._calls import MIN_ITEMS, is_table, join, ours, pieces
from ._fit import assume, fresh, splits

ENCODERS = (OneHotEncoder, OrdinalEncoder, TargetEncoder)
_LISTS = dict.fromkeys(("categories_", "_infrequent_indices", "_default_to_infrequent_mappings"), 0)


def encoder_fit(original):
    """_BaseEncoder._fit by columns. Its callers go on from there with all of
    the categories."""

    @functools.wraps(original)
    def _fit(self, X, **kwargs):
        if type(self) in ENCODERS and splits(self, X, "biufUS"):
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
    """_BaseEncoder._transform by rows, for TargetEncoder, which calls it while
    it fits. The others split their transform as a whole."""

    @functools.wraps(original)
    def _transform(self, X, **kwargs):
        if type(self) is TargetEncoder and is_table(X) and X.size >= MIN_ITEMS and ours():
            if not hasattr(self, "feature_names_in_"):
                found = pieces(lambda lo, hi: original(self, X[lo:hi], **kwargs), len(X))
                if found is not None:
                    return join(found)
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


def encode(original):
    """The place of each value among the categories, value by value."""

    @functools.wraps(original)
    def _encode(values, *, uniques, return_diff=False):
        if type(values) is type(uniques) is np.ndarray and values.ndim == 1 and values.size >= MIN_ITEMS:
            if values.dtype.kind in "iuf" and uniques.dtype.kind in "iuf" and ours():
                found = pieces(lambda lo, hi: original(values[lo:hi], uniques=uniques), len(values))
                if found is not None:
                    encoded = join(found)
                    return (encoded, _unique(values[encoded == -1])) if return_diff else encoded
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
