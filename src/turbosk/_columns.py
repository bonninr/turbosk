"""Columns of data frames for the encoders. A column becomes a code for each row
and a short line with the different values. scikit-learn's own code encodes the
short lines, and the results are written out by code."""
from __future__ import annotations

import contextlib
import functools
import sys
import threading

import numpy as np
import scipy.sparse as sparse
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder
from sklearn.preprocessing._encoders import _align_api_if_sparse
from sklearn.utils import _encode, check_array

from . import _core, _kernels
from ._calls import ours
from ._frames import fits, is_frame
from ._kernels import UNKNOWN, workers

ENCODERS = (OneHotEncoder, OrdinalEncoder, TargetEncoder)
REPEATED = 4  # rows for each different value, at least
_held = threading.local()


class Column:
    """`codes`, of one or four bytes, and `values`, by code."""

    def __init__(self, codes, values, counts=None):
        self._codes, self.values, self._counts = codes, values, counts

    @property
    def codes(self):
        if callable(self._codes):
            self._codes = self._codes()
        return self._codes

    @property
    def counts(self):
        if self._counts is None:
            self._counts = _core.occurrences(self.codes, len(self.values))
        return self._counts


@contextlib.contextmanager
def remembered():
    """Within, a column that comes again keeps its codes. The arrays of a frame
    do not change: from pandas 3 on each write makes a new one."""
    if getattr(_held, "columns", None) is not None or not _copies_on_write():
        yield
        return
    _held.columns, _held.frames = {}, []
    try:
        yield
    finally:
        _held.columns = _held.frames = None


def frames():
    """What was taken out of frames so far: (frame, columns, result)."""
    return getattr(_held, "frames", None)


def _copies_on_write() -> bool:
    pandas = sys.modules.get("pandas")
    return pandas is not None and int(pandas.__version__.split(".")[0]) >= 3


def _known(key, owner, make):
    """The column under `key`; `owner` keeps the memory that the key names."""
    columns = getattr(_held, "columns", None)
    if columns is None:
        return make()
    if key not in columns:
        columns[key] = make(), owner
    return columns[key][0]


def _place(array):
    return array.__array_interface__["data"][0], array.strides, len(array), array.dtype.str


def _numbers(values):
    wide = values if values.dtype.itemsize in (4, 8) and values.dtype.kind != "u" else values.astype(np.int64)
    found = _kernels.count_values(wide[:, None])
    if found is None:
        return None
    ((different, counts),) = found
    if REPEATED * len(different) > len(values) or (values.dtype.kind == "f" and np.isinf(different).any()):
        return None

    def codes():
        small = len(different) < UNKNOWN
        table = np.arange(-1, len(different)).astype(np.uint8 if small else np.int64)[None]
        out = np.empty(len(wide), table.dtype)
        if _core.Encoder([np.ascontiguousarray(different)]).values(wide, table, out, None, workers(2 * len(wide))):
            raise ValueError
        return out if small else out.astype(np.int32)

    return Column(codes, different.astype(values.dtype, copy=False), counts)


def _objects(values):
    found = _core.number_objects(values, len(values) // REPEATED, workers(16 * len(values)))
    return found and Column(found[0], values[found[1]])


def _strings(series, array):
    """Text that Arrow keeps."""
    lines = array.__arrow_array__()
    pieces = getattr(lines, "chunks", [lines])
    if len(pieces) != 1 or str(pieces[0].type) not in ("string", "large_string"):
        return None
    ((line,), wide) = pieces, str(pieces[0].type) == "large_string"
    valid, offsets, data = line.buffers()
    at = [0 if part is None else part.address for part in (valid, offsets, data)]

    def make():
        found = _core.number_strings(*at, line.offset, len(line), wide, len(line) // REPEATED, workers(16 * len(line)))
        return found and _by_rows(series, *found)

    return _known((*at, line.offset, len(line), str(array.dtype)), line, make)


def _by_rows(series, codes, rows):
    """The values as scikit-learn makes them of the column."""
    return Column(codes, check_array(series.iloc[rows], ensure_2d=False, dtype=None, ensure_all_finite="allow-nan"))


def _categories(series, array):
    codes, count = array.codes, len(array.categories) + 1
    if REPEATED * count > len(codes):
        return None
    codes = (codes.astype(np.int32) + 1).astype(np.uint8 if count < UNKNOWN else np.int32)
    rows = _core.first_rows(codes, count)
    there = rows >= 0
    if not there.all():
        table = np.cumsum(there) - 1
        codes = table.astype(codes.dtype)[codes]
    return _by_rows(series, codes, rows[there])


def _column(series):
    import pandas

    array, dtype = series.array, series.dtype
    if isinstance(dtype, np.dtype):
        values = series.to_numpy()
        if dtype.kind == "O":
            return _known(_place(values), values, lambda: _objects(values))
        if dtype.kind == "b" or dtype.kind in "iu" and dtype != np.uint64 or dtype in (np.float32, np.float64):
            return _known(_place(values), values, lambda: _numbers(values)) if dtype.isnative else None
        return None
    if isinstance(dtype, pandas.CategoricalDtype):
        return _categories(series, array)
    if isinstance(dtype, pandas.StringDtype) or type(dtype) is getattr(pandas, "ArrowDtype", None):
        values = getattr(array, "_ndarray", None)
        if type(values) is np.ndarray and values.dtype == object:
            return _known(_place(values), values, lambda: _objects(values))
        return _strings(series, array) if hasattr(array, "__arrow_array__") else None
    return None


def columns(X):
    """The columns of a frame, or None."""
    found = []
    for j in range(X.shape[1]):
        column = _column(X.iloc[:, j])
        if column is None:
            return None
        found.append(column)
    return found


@contextlib.contextmanager
def _standing_in(X, values, n_samples):
    """Within, the encoders see `values` in place of the columns of X."""
    _held.instead = X, (values, n_samples, len(values))
    try:
        yield
    finally:
        _held.instead = None


def stands_in(X) -> bool:
    instead = getattr(_held, "instead", None)
    return instead is not None and instead[0] is X


def checked(original):
    """_BaseEncoder._check_X"""

    @functools.wraps(original)
    def _check_X(self, X, ensure_all_finite=True):
        return _held.instead[1] if stands_in(X) else original(self, X, ensure_all_finite=ensure_all_finite)

    return _check_X


def _takes(X) -> bool:
    return is_frame(X) and X.shape[1] > 0 and len(X) >= REPEATED and ours()


def fit(self, original, X, kwargs):
    """_BaseEncoder._fit for a frame, or None."""
    if not _takes(X) or kwargs.get("ensure_all_finite", True) != "allow-nan":
        return None
    before = dict(vars(self))
    try:
        table = columns(X)
        if table is None:
            return None
        with _standing_in(X, [column.values for column in table], len(X)):
            output = original(self, X, **kwargs)
        if kwargs.get("return_counts") or self._infrequent_enabled:
            counts = [_counted(column, own) for column, own in zip(table, self.categories_)]
            if "category_counts" in output:
                output["category_counts"] = counts
            if self._infrequent_enabled:
                self._fit_infrequent_category_mapping(len(X), counts, output.get("missing_indices", {}))
        return output
    except Exception:
        vars(self).clear()
        vars(self).update(before)
        return None


def _counted(column, categories):
    counts, at = np.zeros(len(categories), np.int64), _encode._encode(column.values, uniques=categories)
    np.add.at(counts, at[at >= 0], column.counts[at >= 0])
    return counts


def _side_by_side(table):
    """The values of the columns as lines of one length."""
    most = max(len(column.values) for column in table)
    return [np.concatenate([v, np.repeat(v[:1], most - len(v))]) if len(v) < most else v for v in (column.values for column in table)]


def codes(self, X):
    """TargetEncoder._transform for a frame: codes of one byte, and which are known."""
    table = columns(X) if _takes(X) else None
    if table is None or self._infrequent_enabled or max(map(len, self.categories_)) >= UNKNOWN:
        return None
    if len(table) != self.n_features_in_ or not fits(self, X):
        return None
    values = _side_by_side(table)
    small = np.stack([_encode._encode(v, uniques=own) for v, own in zip(values, self.categories_)], axis=1)
    out = np.empty(X.shape, np.uint8, order="F")
    _spread(table, small.astype(np.uint8), range(len(table) + 1), out)  # -1 becomes UNKNOWN
    return out, out != UNKNOWN if (small < 0).any() else np.broadcast_to(np.True_, out.shape)


def _spread(table, small, begin, out):
    _core.spread([column.codes for column in table], small, list(begin), out, workers(2 * out.size))


def transform(original):
    """The transform of an encoder for a frame, or None. `original` is that of
    scikit-learn, without the container for the result."""
    return lambda self, X: _transform(self, original, X)


def _transform(self, original, X):
    table = columns(X) if _takes(X) else None
    if table is None or len(table) != self.n_features_in_:
        return None
    values = _side_by_side(table)
    with _standing_in(X, values, len(values[0])):
        small = original(self, X)
    n, count, width = len(X), len(values[0]), small.shape[1]
    if type(self) is OneHotEncoder:
        begin = np.cumsum([0, *self._n_features_outs]).tolist()
    else:
        begin = range(0, width + 1, width // len(table))
    if sparse.issparse(small):
        return _sparse(table, small, begin, n, count)
    out = np.empty((n, width), small.dtype, order="C" if type(self) is OneHotEncoder else "F")
    _spread(table, np.ascontiguousarray(small), begin, out)
    return out


def _sparse(table, small, begin, n, count):
    m = len(table)
    if small.format != "csr" or n * m >= 1 << 31 or small.dtype not in (np.float64, np.float32):
        return None
    places, tables = small.indices, np.full((m, count), -1, np.int32)
    rows = np.repeat(np.arange(count), np.diff(small.indptr))
    tables[np.searchsorted(begin, places, side="right") - 1, rows] = places
    if (tables >= 0).sum() != small.nnz or (small.data != 1).any():
        return None
    whole, threads = small.nnz == tables.size, workers(2 * n * m)
    out, ends = np.empty(n * m, np.int32), np.empty(n, np.int32)
    found = _core.places([column.codes for column in table], tables, out, None if whole else ends, threads)
    data = np.empty(found, small.dtype)
    _core.ones(data, threads)
    starts = np.arange(0, n * m + 1, m, dtype=np.int32) if whole else np.concatenate([np.zeros(1, np.int32), ends])
    return _align_api_if_sparse(sparse.csr_array((data, out[:found] if whole else out[:found].copy(), starts), shape=(n, small.shape[1])))
