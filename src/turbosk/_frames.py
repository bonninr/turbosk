"""Data frames of numbers: scikit-learn makes an array of them, and the methods
get that array here. Names that do not fit are scikit-learn's to report."""
from __future__ import annotations

import functools
import sys

import numpy as np
import scipy.sparse as sparse
from sklearn import config_context, get_config
from sklearn.utils._set_output import _wrap_data_with_container

from ._calls import first, ours, shell


def is_frame(X) -> bool:
    pandas = sys.modules.get("pandas")
    return pandas is not None and type(X) is pandas.DataFrame


def is_line(y) -> bool:
    pandas = sys.modules.get("pandas")
    return pandas is not None and type(y) is pandas.Series and isinstance(y.dtype, np.dtype)


def names(X):
    """The feature names that scikit-learn sees in a frame: an array, or None
    for those it does not keep. TypeError where it has something to say."""
    if not X.columns.is_unique:
        raise TypeError
    found = X.columns.tolist()
    kinds = {type(name).__qualname__ for name in found}
    if kinds == {"str"}:
        return np.asarray(found, dtype=object)
    if "str" in kinds:
        raise TypeError
    return None


def fits(estimator, X) -> bool:
    """Whether X has the names of the fit, or neither has any."""
    own, known = names(X), getattr(estimator, "feature_names_in_", None)
    if own is None or known is None:
        return own is known
    return own.tolist() == known.tolist()


def kinds(X):
    """The types of the columns, if possible without the Series that pandas
    makes of them."""
    held = getattr(X, "_mgr", None)
    return (held.get_dtypes() if hasattr(held, "get_dtypes") else X.dtypes).tolist()


def numbers(X):
    """The array that scikit-learn makes of a frame of plain numbers, or None."""
    found = kinds(X)
    if not found or not len(X) or not all(isinstance(kind, np.dtype) and kind.kind in "iuf" for kind in found):
        return None
    table = np.asarray(X)
    return table if table.ndim == 2 and table.dtype == np.result_type(*found) else None


def takes_frames(cls, name, method, by_column=None):
    """`method`, which looks for arrays, for frames too. `by_column` takes the
    frames of an encoder, for which each column has a type of its own."""
    wraps = name == "transform"

    @functools.wraps(method)
    def found(self, *args, **kwargs):
        X, args, kwargs = first(args, kwargs)
        framed = is_frame(X)
        if (framed or (wraps and _contained(self))) and type(self) is cls and getattr(self, "copy", True) is True and ours() and not _nested(self):
            result = None
            try:  # what is wrong is scikit-learn's to report
                if name == "fit":
                    result = _fit(self, method, X, args[1:], kwargs)
                elif not framed:
                    if type(X) is np.ndarray and not hasattr(self, "feature_names_in_"):
                        result = _on_array(self, method, X, args[1:], kwargs)
                elif fits(self, X):
                    alike = by_column is None or len(set(kinds(X))) == 1
                    table = numbers(X) if alike else None
                    if table is not None:
                        result = _on_array(self, method, table, args[1:], kwargs)
                    elif by_column is not None and len(args) == 1 and not kwargs:
                        result = by_column(self, X)
            except Exception:
                result = None
            if result is not None and not (sparse.issparse(result) and _contained(self)):
                return _wrap_data_with_container("transform", result, X, self) if wraps else result
        return method(self, *args, **kwargs)

    return found


def _contained(estimator) -> bool:
    """Whether scikit-learn puts the result into a frame."""
    return "_sklearn_output_config" in vars(estimator) or get_config()["transform_output"] != "default"


def _nested(estimator) -> bool:
    """Whether a part of the estimator makes frames of its own by the settings."""
    return getattr(estimator, "encode", "") == "onehot-dense" and get_config()["transform_output"] != "default"


def _on_array(self, method, table, args, kwargs):
    twin = shell(self)
    for name in ("feature_names_in_", "_sklearn_output_config"):
        vars(twin).pop(name, None)
    if get_config()["transform_output"] == "default":
        return method(twin, table, *args, **kwargs)
    with config_context(transform_output="default"):
        return method(twin, table, *args, **kwargs)


def _fit(self, method, X, args, kwargs):
    own, table, before = names(X), numbers(X), dict(vars(self))
    if table is None:
        return None
    try:
        method(self, table, *args, **kwargs)
    except Exception:
        _set(self, before)
        return None
    if own is not None:
        # The attributes in the order in which scikit-learn sets them.
        now = {**vars(self), "feature_names_in_": own}
        _set(self, {**{name: now[name] for name in before if name in now}, "feature_names_in_": own, **now})
    return self


def _set(estimator, attributes):
    vars(estimator).clear()
    vars(estimator).update(attributes)
