"""What scikit-learn finds out anew with each call: most of the time of a small
one. The answers are the same, from a shorter way or from the last time."""
from __future__ import annotations

import functools

import numpy as np

from ._frames import is_frame, names


def framed_at_all(original):
    """_nw_is_into_df_or_series: arrays are neither."""

    @functools.wraps(original)
    def _nw_is_into_df_or_series(x):
        return type(x) is not np.ndarray and original(x)

    return _nw_is_into_df_or_series


def feature_names(original):
    """_get_feature_names, without a look at what other libraries there are."""

    @functools.wraps(original)
    def _get_feature_names(X):
        if type(X) is np.ndarray:
            return None
        if is_frame(X):
            try:
                return names(X)
            except Exception:
                pass
        return original(X)

    return _get_feature_names


def signature(original):
    """inspect.signature, of the functions whose parameters scikit-learn checks."""
    return functools.wraps(original)(functools.lru_cache(1024)(original))


def param_names(original):
    """BaseEstimator._get_param_names, which `clone` and each fit ask for."""

    @functools.lru_cache(1024)
    def find(cls, init):
        return tuple(original.__func__(cls))

    @functools.wraps(original.__func__)
    def _get_param_names(cls):
        return list(find(cls, cls.__init__))

    return classmethod(_get_param_names)
