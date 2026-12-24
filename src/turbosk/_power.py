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

from . import _core
from ._calls import pieces
from ._fit import splits
from ._kernels import KERNELS, LARGE, _done, share

WORK = 16  # the logarithm and the power cost as much as this many items elsewhere
EPS = np.finfo(np.float64).eps
_held = threading.local()


def _known(lmbda) -> bool:
    """Whether the formulas in the loops hold: near 0 and 2 there are others."""
    return abs(lmbda) >= EPS and abs(lmbda - 2) > EPS


class Line:
    """A column of float64 without NaN, with values of both signs."""

    @classmethod
    def of(cls, x):
        if x.dtype != np.float64 or not np.isfinite(x).all():
            return None
        self = cls()
        self.x, positive = np.array(x), x >= 0
        self.logarithms = np.log1p(np.where(positive, self.x, -self.x))
        if positive.all() or not positive.any():
            return None  # scipy has another formula for the variance
        self.total = np.sum(np.sign(self.x) * np.log1p(np.abs(self.x)))
        return self

    def transform(self, lmbda):
        out = np.empty_like(self.x)
        known = _known(lmbda) and _core.power_line(self.x, self.logarithms, float(lmbda), np.expm1, out)
        return out if known else None

    def best(self):
        """The search of scipy, which asks `likelihood` below."""
        _held.line = self
        try:
            return stats.yeojohnson_normmax(self.x)
        finally:
            _held.line = None

    def likelihood(self, lmbda):
        y = self.transform(lmbda)
        if y is None:
            return None
        spread = np.var(y)
        spread = np.log(spread) if spread >= np.finfo(np.float64).smallest_normal else -np.inf
        return -len(y) / 2 * spread + (lmbda - 1) * self.total


def likelihood(original):
    """yeojohnson_llf, faster while `Line.best` looks for a lambda."""

    @functools.wraps(original)
    def yeojohnson_llf(lmb, data, **kwargs):
        line = getattr(_held, "line", None)
        found = line.likelihood(lmb) if line is not None and data is line.x and not kwargs else None
        return original(lmb, data, **kwargs) if found is None else found

    return yeojohnson_llf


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
    out = np.empty(X.shape)
    stream = out.nbytes >= LARGE

    job = lambda lo, hi: _core.power(X[lo:hi], lambdas, center, scale, np.log1p, np.expm1, out[lo:hi], stream)
    return out if _done(share(job, len(X), WORK * X.size)) else None


KERNELS[PowerTransformer] = {"transform": transform}


def power_fit(original):
    """PowerTransformer._fit with the search for the lambdas on threads. Mean,
    variance and scaler see all columns: their sums depend on the shape."""

    @functools.wraps(original)
    def _fit(self, X, y=None, force_transform=False):
        if type(self) is PowerTransformer and splits(self, X):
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
    mean = np.mean(X, axis=0, dtype=np.float64)
    var = np.var(X, axis=0, dtype=np.float64)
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

    if pieces(job, X.shape[1]) is None:
        return None
    self.lambdas_ = lambdas
    if self.standardize:
        self._scaler = StandardScaler(copy=False).set_output(transform="default")
        if force_transform:
            return self._scaler.fit_transform(X)
        self._scaler.fit(X)
    return X
