"""PowerTransformer with the logarithms taken once: the search for a lambda
transforms the same values again and again."""
from __future__ import annotations

import functools
import threading
import warnings

import numpy as np
from scipy import stats
from scipy.special import boxcox
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.preprocessing._data import _is_constant_feature
from turbonum import threads

from . import _core
from ._calls import MIN_ITEMS, pieces
from ._fit import splits
from ._kernels import KERNELS, _layout, moments, workers

WORK = 16  # the logarithm and the power cost as much as this many items elsewhere
LEAST = 1 << 10  # items, for a search that goes over them again and again
EPS = np.finfo(np.float64).eps
LOG, LOG1P, EXPM1 = np._core.umath.log, np._core.umath.log1p, np._core.umath.expm1  # not what a program put in their place
_held = threading.local()


def _known(lmbda) -> bool:
    """Whether the formulas in the loops hold: near 0 and 2 there are others."""
    return abs(lmbda) >= EPS and abs(lmbda - 2) > EPS


class Line:
    """A column of float64 without NaN, with values of both signs."""

    @classmethod
    def of(cls, x):
        found = _core.power_open(x, LOG1P) if x.dtype == np.float64 else None
        if found is None:
            return None  # for values of one sign scipy has another formula for the variance
        self = cls()
        self.x, self.logarithms, self.total = found
        return self

    def transform(self, lmbda):
        out = np.empty_like(self.x)
        known = _known(lmbda) and _core.power_line(self.x, self.logarithms, float(lmbda), EXPM1, out)
        return out if known else None

    def best(self):
        """The search of scipy, which asks `bounded` below."""
        _held.line = self
        try:
            return stats.yeojohnson_normmax(self.x)
        finally:
            _held.line = None

    def search(self, low, high, tolerance):
        found = _core.power_search(self.x, self.logarithms, self.total, low, high, tolerance, EXPM1, LOG)
        return None if found != found else np.float64(found)


def bounded(original):
    """scipy.optimize.fminbound, in one go for the lambda that `Line.best` looks for."""

    @functools.wraps(original)
    def fminbound(func, x1, x2, args=(), *rest, **kwargs):
        line, found = getattr(_held, "line", None), None
        if line is not None and len(args) == 1 and args[0] is line.x and not rest and set(kwargs) == {"xtol"}:
            _held.line = None
            try:
                found = line.search(float(x1), float(x2), float(kwargs["xtol"]))
            except Exception:
                pass
        return original(func, x1, x2, args, *rest, **kwargs) if found is None else found

    return fminbound


def transform(self, X):
    """PowerTransformer.transform for finite values."""
    lambdas, m = self.lambdas_, X.shape[1]
    if self.method != "yeo-johnson" or X.dtype != np.float64 or lambdas.dtype != X.dtype or len(lambdas) != m:
        return None
    if not all(map(_known, lambdas)) or not np.isfinite(X[0]).all():
        return None
    center, scale = np.zeros(m), np.ones(m)
    if self.standardize:
        scaler = self._scaler
        if type(scaler) is not StandardScaler or not scaler.with_mean or not scaler.with_std:
            return None
        center, scale = scaler.mean_.astype(X.dtype), scaler.scale_.astype(X.dtype)
    out = np.empty(X.shape, order=_layout(X))
    done = _core.power(X, lambdas, center, scale, LOG1P, EXPM1, out, workers(WORK * X.size))
    return out if done else None


KERNELS[PowerTransformer] = {"transform": transform}


def power_fit(original):
    """PowerTransformer._fit with the search for the lambdas on threads. Mean,
    variance and scaler see all columns: their sums depend on the shape."""

    @functools.wraps(original)
    def _fit(self, X, y=None, force_transform=False):
        if type(self) is PowerTransformer and splits(self, X, least=LEAST):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                try:
                    found = _power(self, X, force_transform)
                except Exception:
                    found = None  # scikit-learn has its own words for it
            if found is not None:
                return found
        return original(self, X, y, force_transform=force_transform)

    return _fit


def _power(self, X, force_transform):
    X = self._check_input(X, in_fit=True, check_positive=True)
    known = moments(X)
    if known is None or (known[1] < len(X)).any():
        mean, var = np.mean(X, axis=0, dtype=np.float64), np.var(X, axis=0, dtype=np.float64)
    else:
        mean, var = known[0] / len(X), known[3] / len(X)
    box_cox = self.method == "box-cox"
    optimize = self._box_cox_optimize if box_cox else self._yeo_johnson_optimize
    transform = boxcox if box_cox else stats.yeojohnson
    lambdas = np.empty(X.shape[1], dtype=X.dtype)

    def job(lo, hi):
        with np.errstate(invalid="ignore"):
            for i in range(lo, hi):
                if not box_cox and _is_constant_feature(var[i], mean[i], X.shape[0]):
                    lambdas[i] = 1.0
                    continue
                line = None if box_cox else Line.of(X[:, i])
                lambdas[i] = optimize(X[:, i]) if line is None else line.best()
                if self.standardize or force_transform:
                    found = None if line is None else line.transform(lambdas[i])
                    X[:, i] = transform(X[:, i], lambdas[i]) if found is None else found

    # One column each. The loops go without the lock of the interpreter, but not
    # the search of scipy, for Box-Cox and for columns with values of one sign:
    # there it takes long columns to win anything.
    head = X[:LEAST]
    ours = not box_cox and ((head > 0).any(axis=0) & (head < 0).any(axis=0)).all()
    most = threads() if ours else min(threads(), 8, 1 + 4 * X.size // MIN_ITEMS) if len(X) > 6000 else 1
    if most == 1:
        job(0, X.shape[1])
    elif pieces(job, X.shape[1], most) is None:
        return None
    self.lambdas_ = lambdas
    if self.standardize:
        self._scaler = StandardScaler(copy=False).set_output(transform="default")
        if force_transform:
            return self._scaler.fit_transform(X)
        self._scaler.fit(X)
    return X
