"""turbosk: scikit-learn on all cores, with the same results.

    import turbosk
    turbosk.install()

Programs stay as they are. The methods in METHODS treat the rows or the columns
of X one by one, so threads share them out. Common cases run in loops of
turbosk's own, which do the arithmetic of scikit-learn in its order; for the
others each thread runs scikit-learn's own code. The values are the same bit for
bit. Frames of pandas are taken apart for these loops, and results go back into
one where set_output asks for it. Sparse inputs, subclasses and everything not
listed go to scikit-learn untouched.
"""
from __future__ import annotations

import sklearn.compose._column_transformer as _column_transformer
import sklearn.metrics._classification as _classification
import sklearn.metrics._ranking as _ranking
import sklearn.preprocessing._data as _data
import sklearn.preprocessing._encoders as _encoders
import sklearn.preprocessing._target_encoder as _target
import sklearn.utils._encode as _values
import sklearn.utils._param_validation as _parameters
import sklearn.utils.validation as _validation
from scipy import optimize
from sklearn import ensemble, neighbors, tree
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.preprocessing import (
    Binarizer,
    KBinsDiscretizer,
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)
import turbonum
from turbonum import set_threads, threads

from . import _asked, _columns, _compose, _encode, _kernels, _power
from ._calls import by_rows, in_place, in_turn
from ._fit import by_columns
from ._frames import takes_frames

__version__ = "0.1.0"
__all__ = ["install", "installed", "set_threads", "threads", "uninstall"]

_LABELS, _SCORES = ("predict", "predict_proba"), ("predict", "predict_proba", "decision_function")
METHODS = {
    Binarizer: ("transform",),
    KBinsDiscretizer: ("fit", "transform"),
    MaxAbsScaler: ("transform",),
    MinMaxScaler: ("transform",),
    Normalizer: ("transform",),
    OneHotEncoder: ("transform",),
    OrdinalEncoder: ("transform",),
    PolynomialFeatures: ("transform",),
    PowerTransformer: ("transform",),
    QuantileTransformer: ("fit", "transform", "inverse_transform"),
    RobustScaler: ("fit", "transform"),
    SimpleImputer: ("fit", "transform"),
    SplineTransformer: ("transform",),
    StandardScaler: ("transform",),
    TargetEncoder: ("transform",),
    tree.DecisionTreeClassifier: _LABELS,
    tree.DecisionTreeRegressor: ("predict",),
    tree.ExtraTreeClassifier: _LABELS,
    tree.ExtraTreeRegressor: ("predict",),
    ensemble.AdaBoostClassifier: _SCORES,
    ensemble.AdaBoostRegressor: ("predict",),
    ensemble.BaggingClassifier: _LABELS,
    ensemble.BaggingRegressor: ("predict",),
    ensemble.ExtraTreesClassifier: _LABELS,
    ensemble.ExtraTreesRegressor: ("predict",),
    ensemble.GradientBoostingClassifier: _SCORES,
    ensemble.GradientBoostingRegressor: ("predict",),
    ensemble.IsolationForest: ("score_samples",),
    ensemble.RandomForestClassifier: _LABELS,
    ensemble.RandomForestRegressor: ("predict",),
    GaussianNB: _LABELS,
    KNeighborsClassifier: (*_LABELS, "kneighbors"),
    KNeighborsRegressor: ("predict", "kneighbors"),
    NearestNeighbors: ("kneighbors",),
}
# These work in a copy of X, so they can go through it in small pieces.
_COPYING = (Binarizer, MaxAbsScaler, MinMaxScaler, Normalizer, RobustScaler, StandardScaler)
_NEAR = (KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors)
# Steps inside of scikit-learn, by the modules that hold them.
_STEPS = (
    (_validation, "_nw_is_into_df_or_series", _asked.framed_at_all),
    (_validation, "_get_feature_names", _asked.feature_names),
    (_column_transformer, "_get_feature_names", _asked.feature_names),
    (_parameters, "signature", _asked.signature),
    (BaseEstimator, "_get_param_names", _asked.param_names),
    (PowerTransformer, "_fit", _power.power_fit),
    (_data, "_incremental_mean_and_var", _kernels.first_moments),
    (_encoders._BaseEncoder, "_fit", _encode.encoder_fit),
    (_encoders._BaseEncoder, "_transform", _encode.encoder_transform),
    (_encoders._BaseEncoder, "_check_X", _columns.checked),
    (ColumnTransformer, "_call_func_on_transformers", _compose.in_one_scope),
    (ColumnTransformer, "_hstack", _compose.side_by_side),
    (_column_transformer, "_safe_indexing", _compose.taken_once),
    (TargetEncoder, "_fit_encodings_all", _encode.target_encodings),
    (TargetEncoder, "fit_transform", _encode.target_fit_transform),
    (_target, "_fit_encoding_fast", _encode.target_means(auto=False)),
    (_target, "_fit_encoding_fast_auto_smooth", _encode.target_means(auto=True)),
    (TargetEncoder, "_transform_X_ordinal", _encode.target_values),
    (optimize, "fminbound", _power.bounded),
    (_encoders, "_encode", _encode.encode),
    (_values, "_encode", _encode.encode),
    (_values, "_map_to_integer", _encode.map_to_integer),
    *((module, "Parallel", in_turn) for module in (neighbors._base, ensemble._forest, ensemble._bagging, ensemble._iforest)),
    (GaussianNB, "_joint_log_likelihood", _kernels.likelihood),
    (_classification, "_check_targets", _encode.checked_targets),
    (_classification, "multilabel_confusion_matrix", _encode.confusion_matrices),
    (_ranking, "_average_binary_score", _encode.class_scores),
)

_undo: list = []


def _replace(owner, name, new):
    own = vars(owner).get(name)
    setattr(owner, name, new)
    _undo.append(lambda: delattr(owner, name) if own is None else setattr(owner, name, own))


def _faster(cls, name):
    original = getattr(cls, name)
    if name == "fit":
        return takes_frames(cls, name, by_columns(cls, original))
    prepare = (_kernels.nearest,) if cls in _NEAR else ()
    shared = in_place(cls, original) if cls in _COPYING else by_rows(cls, original, *prepare)
    make = _kernels.MAKERS.get((cls, name))
    kernel = make(original) if make else _kernels.KERNELS.get(cls, {}).get(name)
    method = _kernels.by_kernel(cls, kernel, shared) if kernel else shared
    by_column = _columns.transform(original.__wrapped__) if cls in _columns.ENCODERS else None
    return takes_frames(cls, name, method, by_column)


def install() -> None:
    """Speeds up scikit-learn in this process: the methods in METHODS and the
    steps they share with others."""
    if _undo:
        return
    # All are made before the first is set: some classes inherit from others.
    new = [(cls, name, _faster(cls, name)) for cls, names in METHODS.items() for name in names]
    new += [(owner, name, make(getattr(owner, name))) for owner, name, make in _STEPS]
    # The numpy steps in between, unless the program did this itself.
    if not turbonum.installed():
        turbonum.install()
        _undo.append(turbonum.uninstall)
    for change in new:
        _replace(*change)


def uninstall() -> None:
    while _undo:
        _undo.pop()()


def installed() -> bool:
    return bool(_undo)
