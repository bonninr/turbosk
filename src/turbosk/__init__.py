"""turbosk: scikit-learn on all cores, with the same results.

    import turbosk
    turbosk.install()

Programs stay as they are. The methods in METHODS treat the rows of X one by
one, so each thread runs scikit-learn's own code on some of the rows and the
values are the same bit for bit. Small, sparse and pandas inputs, subclasses
and everything not listed go to scikit-learn untouched.
"""
from __future__ import annotations

import functools
import threading

import numpy as np
from sklearn import config_context, get_config
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import Binarizer, KBinsDiscretizer, Normalizer, OrdinalEncoder, QuantileTransformer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from turbonum import set_threads, split, threads

__version__ = "0.1.0"
__all__ = ["install", "installed", "set_threads", "threads", "uninstall"]

MIN_ITEMS = 1 << 17
METHODS = {
    Binarizer: ("transform",),
    KBinsDiscretizer: ("transform",),
    Normalizer: ("transform",),
    OrdinalEncoder: ("transform",),
    QuantileTransformer: ("transform", "inverse_transform"),
    SimpleImputer: ("transform",),
    DecisionTreeClassifier: ("predict", "predict_proba"),
    DecisionTreeRegressor: ("predict",),
    GaussianNB: ("predict", "predict_proba"),
    GradientBoostingClassifier: ("predict", "predict_proba", "decision_function"),
    GradientBoostingRegressor: ("predict",),
}

_undo: list = []


def _fits(estimator, cls, X, kwargs) -> bool:
    if type(X) is not np.ndarray or X.ndim != 2 or X.dtype.kind not in "biuf" or X.size < MIN_ITEMS:
        return False
    if type(estimator) is not cls or not set(kwargs) <= {"check_input"}:
        return False
    # A thread of somebody else, joblib's for one: the cores are taken.
    if threading.current_thread() is not threading.main_thread():
        return False
    if getattr(estimator, "copy", True) is not True:
        return False  # the result may have to be X itself
    if getattr(estimator, "encode", "ordinal") != "ordinal":
        return False  # sparse
    if hasattr(estimator, "_sklearn_output_config") or hasattr(estimator, "feature_names_in_"):
        return False
    return get_config()["transform_output"] == "default"


def _by_rows(cls, original):
    @functools.wraps(original)
    def method(self, X, *args, **kwargs):
        if not args and _fits(self, cls, X, kwargs):
            config = get_config()  # kept per thread

            def job(part):
                with config_context(**config):
                    return original(self, part, **kwargs)

            found = split.rows(job, X)
            if found is not None:
                return found
        return original(self, X, *args, **kwargs)

    return method


def _patch(cls, name):
    own = cls.__dict__.get(name)
    setattr(cls, name, _by_rows(cls, getattr(cls, name)))
    _undo.append(lambda: delattr(cls, name) if own is None else setattr(cls, name, own))


def install() -> None:
    """Speeds up scikit-learn in this process: the methods in METHODS."""
    if _undo:
        return
    for cls, names in METHODS.items():
        for name in names:
            _patch(cls, name)


def uninstall() -> None:
    while _undo:
        _undo.pop()()


def installed() -> bool:
    return bool(_undo)
