"""Every accelerated method against scikit-learn itself, bit for bit."""
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sparse
import sklearn
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Binarizer, KBinsDiscretizer, Normalizer, OrdinalEncoder, QuantileTransformer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import turbosk

rng = np.random.default_rng(0)
X = rng.normal(size=(20_011, 9))
HOLES = X.copy()
HOLES[::7, ::3] = np.nan
CODES = rng.integers(0, 9, (20_011, 9)).astype(float)
NUMBER = X[:, 0] * X[:, 1]
LABEL = np.array(["low", "middle", "high"])[np.digitize(X[:, 0], [-0.5, 0.5])]

ESTIMATORS = {
    "binarizer": (Binarizer(threshold=0.2), X),
    "bins": (KBinsDiscretizer(5, encode="ordinal"), X),
    "bins_sparse": (KBinsDiscretizer(5), X),
    "bins_dense": (KBinsDiscretizer(5, encode="onehot-dense"), X),
    "normalizer": (Normalizer(), X),
    "normalizer_max": (Normalizer("max"), X),
    "ordinal": (OrdinalEncoder(), CODES),
    "ordinal_unknown": (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CODES),
    "quantile": (QuantileTransformer(n_quantiles=100), X),
    "quantile_normal": (QuantileTransformer(n_quantiles=100, output_distribution="normal"), HOLES),
    "imputer": (SimpleImputer(), HOLES),
    "imputer_indicator": (SimpleImputer(strategy="median", add_indicator=True), HOLES),
    "imputer_in_place": (SimpleImputer(copy=False), HOLES),
    "tree": (DecisionTreeRegressor(max_depth=8, random_state=0), X),
    "tree_labels": (DecisionTreeClassifier(max_depth=8, random_state=0), X),
    "bayes": (GaussianNB(), X),
    "boosting": (GradientBoostingRegressor(n_estimators=5, random_state=0), X),
    "boosting_labels": (GradientBoostingClassifier(n_estimators=3, random_state=0), X),
}
METHODS = ("transform", "inverse_transform", "predict", "predict_proba", "decision_function")


@pytest.fixture(scope="module")
def fitted():
    made = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (estimator, data) in ESTIMATORS.items():
            labels = LABEL if sklearn.base.is_classifier(estimator) else NUMBER
            made[name] = clone(estimator).fit(data, labels)
    return made


@pytest.fixture(autouse=True)
def _clean():
    turbosk.uninstall()
    turbosk.set_threads(4)
    yield
    turbosk.uninstall()
    turbosk.set_threads(0)


def outcome(f):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            result = f()
        except Exception as error:
            return type(error).__name__, str(error)
    return result, sorted({str(w.message) for w in seen})


def check(f):
    turbosk.uninstall()
    x, said = outcome(f)
    turbosk.install()
    y, says = outcome(f)
    assert said == says and type(x) is type(y)
    if sparse.issparse(x):
        x, y = x.toarray(), y.toarray()
    if isinstance(x, pd.DataFrame):
        pd.testing.assert_frame_equal(x, y, check_exact=True)
    elif isinstance(x, np.ndarray):
        assert x.dtype == y.dtype and x.shape == y.shape
        if x.dtype == object:  # the bytes would be addresses
            assert repr(x.tolist()) == repr(y.tolist())
        else:
            assert x.tobytes() == y.tobytes()
    else:
        assert repr(x) == repr(y)


def _inputs(data):
    unseen = data.copy()
    unseen[11, 2] = 99.0
    infinite = data.copy()
    infinite[-1, 0] = np.inf
    missing = data.copy()
    missing[5, 1] = np.nan
    return {
        "same": data,
        "single": data.astype("f4"),
        "fortran": np.asfortranarray(data),
        "strided": np.repeat(data, 2, axis=0)[::2],
        "unseen": unseen,
        "infinite": infinite,
        "missing": missing,
        "narrow": data[:, :4],
        "flat": data[:, 0],
        "small": data[:10],
        "empty": data[:0],
        "frame": pd.DataFrame(data),
        "named": pd.DataFrame(data, columns=list("abcdefghi")),
        "sparse": sparse.csr_matrix(np.nan_to_num(data)),
        "objects": data.astype(object),
        "list": data[:20].tolist(),
    }


@pytest.mark.parametrize("name", ESTIMATORS)
def test_estimator(name, fitted):
    estimator, data = fitted[name], ESTIMATORS[name][1]
    for method in METHODS:
        if hasattr(estimator, method):
            for kind, x in _inputs(data).items():
                # A fresh copy each time: some work in place.
                check(lambda: getattr(estimator, method)(x.copy() if hasattr(x, "copy") else x))


def test_settings(fitted):
    imputer, tree = fitted["imputer"], fitted["tree"]

    def with_config(**kwargs):
        with sklearn.config_context(**kwargs):
            return imputer.transform(HOLES)

    check(lambda: with_config(transform_output="pandas"))
    check(lambda: with_config(assume_finite=True))
    check(lambda: clone(imputer).set_output(transform="pandas").fit(HOLES).transform(HOLES))
    check(lambda: clone(imputer).transform(HOLES))  # not fitted
    check(lambda: tree.predict(X.astype("f4"), check_input=False))
    check(lambda: Binarizer().fit(X).transform(X, copy=True))


def test_in_place(fitted):
    turbosk.install()
    x = HOLES.copy()
    assert fitted["imputer_in_place"].transform(x) is x or np.shares_memory(fitted["imputer_in_place"].transform(x), x)


def test_in_larger_models():
    check(lambda: make_pipeline(SimpleImputer(), QuantileTransformer(n_quantiles=50, random_state=0), GaussianNB()).fit(HOLES, LABEL).predict(HOLES))
    forest = RandomForestRegressor(5, max_depth=6, random_state=0).fit(X, NUMBER)
    check(lambda: forest.predict(X))
    # With n_jobs scikit-learn adds the trees up in the order they finish: its
    # own results differ in the last bits from call to call.
    expected = forest.predict(X)
    turbosk.install()
    np.testing.assert_allclose(forest.set_params(n_jobs=3).predict(X), expected, rtol=0, atol=1e-14)


def test_subclass_and_pickle(fitted):
    class Mine(Binarizer):
        def transform(self, X):
            return super().transform(X) + len(X)

    check(lambda: Mine().fit(X).transform(X))
    turbosk.install()
    again = pickle.loads(pickle.dumps(fitted["tree"]))
    assert np.array_equal(again.predict(X), fitted["tree"].predict(X))


def test_uninstall():
    before = [getattr(c, n) for c, names in turbosk.METHODS.items() for n in names]
    own = "predict" in DecisionTreeRegressor.__dict__
    turbosk.install()
    turbosk.uninstall()
    assert before == [getattr(c, n) for c, names in turbosk.METHODS.items() for n in names]
    assert own == ("predict" in DecisionTreeRegressor.__dict__) and not turbosk.installed()


@pytest.mark.parametrize(
    "name", ["binarizer", "bins", "normalizer", "ordinal", "quantile", "imputer", "tree", "tree_labels", "bayes", "boosting", "boosting_labels"]
)
def test_is_split(name, fitted, monkeypatch):
    done, original = [], turbosk.split.pieces

    def pieces(job, ranges):
        found = original(job, ranges)
        done.append(found is not None and len(ranges) > 1)
        return found

    monkeypatch.setattr(turbosk.split, "pieces", pieces)
    turbosk.install()
    estimator, data = fitted[name], ESTIMATORS[name][1]
    methods = [m for m in turbosk.METHODS[type(estimator)] if hasattr(estimator, m)]
    for method in methods:
        getattr(estimator, method)(data)
    assert done == [True] * len(methods)
