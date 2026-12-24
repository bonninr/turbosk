"""ColumnTransformer: columns that several transformers get are taken out of a
frame once, and the results come together on threads."""
from __future__ import annotations

import functools

import numpy as np
from sklearn.utils._set_output import _get_container_adapter

from . import _columns, _core
from ._calls import MIN_ITEMS, ours, pieces
from ._frames import is_frame
from ._kernels import workers


def in_one_scope(original):
    """ColumnTransformer._call_func_on_transformers"""

    @functools.wraps(original)
    def _call_func_on_transformers(self, X, *args, **kwargs):
        if not is_frame(X):
            return original(self, X, *args, **kwargs)
        with _columns.remembered():
            return original(self, X, *args, **kwargs)

    return _call_func_on_transformers


def taken_once(original):
    """_safe_indexing for the columns of a frame."""

    @functools.wraps(original)
    def _safe_indexing(X, indices, *, axis=0):
        frames = _columns.frames()
        if frames is None or axis != 1 or type(indices) is not list or not is_frame(X):
            return original(X, indices, axis=axis)
        for owner, key, frame in frames:
            if owner is X and key == indices and list(map(type, key)) == list(map(type, indices)):
                break
        else:
            frame = original(X, indices, axis=axis)
            frames.append((X, list(indices), frame))
        return frame.copy(deep=False)  # a write in one of them does not show in the others

    return _safe_indexing


def side_by_side(original):
    """ColumnTransformer._hstack for tables of numbers."""

    @functools.wraps(original)
    def _hstack(self, Xs, *, n_samples):
        if not self.sparse_output_ and ours() and _get_container_adapter("transform", self) is None:
            found = beside(Xs)
            if found is not None:
                return found
        return original(self, Xs, n_samples=n_samples)

    return _hstack


def beside(tables):
    """np.hstack(tables), or None."""
    first = tables[0]
    if not all(type(t) is np.ndarray and t.ndim == 2 and len(t) == len(first) and t.dtype == first.dtype for t in tables):
        return None
    width = sum(t.shape[1] for t in tables)
    if first.dtype.kind not in "iuf" or len(first) < 3 or len(first) * width < MIN_ITEMS:
        return None
    # numpy chooses the order of the result by the steps in the tables.
    flags = np.concatenate([t[:3, :] for t in tables], axis=1).flags
    if flags.c_contiguous:
        out = np.empty((len(first), width), first.dtype)
        _core.beside(tables, out, workers(2 * out.size))
        return out
    if not flags.f_contiguous:
        return None
    out = np.empty((len(first), width), first.dtype, order="F")
    ends = np.cumsum([t.shape[1] for t in tables]).tolist()

    def put(lo, hi):
        for table, end in zip(tables, ends):
            at = end - table.shape[1]
            a, b = max(lo, at), min(hi, end)
            if a < b:
                out[:, a:b] = table[:, a - at : b - at]
        return True

    if pieces(put, width) is None:
        put(0, width)
    return out
