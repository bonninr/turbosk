"""Every accelerated method against scikit-learn itself, bit for bit."""
import pickle
import platform
import warnings
import zlib

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sparse
import sklearn
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, classification_report, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    Binarizer,
    KBinsDiscretizer,
    LabelEncoder,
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
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor

import turbosk
from turbonum import split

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
    "boosting_from_ridge": (GradientBoostingRegressor(n_estimators=3, init=Ridge(), random_state=0), X),
    "onehot": (OneHotEncoder(), CODES),
    "onehot_ignore": (OneHotEncoder(handle_unknown="ignore", drop="first", dtype="f4"), CODES),
    "onehot_dense": (OneHotEncoder(sparse_output=False, handle_unknown="ignore"), CODES),
    "onehot_infrequent": (OneHotEncoder(min_frequency=2230, handle_unknown="infrequent_if_exist"), CODES),
    "target": (TargetEncoder(cv=KFold(3)), CODES),
    "target_labels": (TargetEncoder(cv=KFold(3), target_type="multiclass"), CODES),
    "standard": (StandardScaler(), X),
    "standard_no_mean": (StandardScaler(with_mean=False), HOLES),
    "minmax": (MinMaxScaler((-1, 2), clip=True), X),
    "maxabs": (MaxAbsScaler(), X),
    "robust": (RobustScaler(unit_variance=True), HOLES),
    "robust_in_place": (RobustScaler(copy=False), X),
    "power": (PowerTransformer(), HOLES),
    "power_plain": (PowerTransformer(standardize=False), X),
    "power_box_cox": (PowerTransformer("box-cox"), np.abs(HOLES) + 0.1),
    "polynomial": (PolynomialFeatures(2), X),
    "polynomial_fortran": (PolynomialFeatures(2, interaction_only=True, include_bias=False, order="F"), X),
    "spline": (SplineTransformer(), X),
    "spline_sparse": (SplineTransformer(sparse_output=True, extrapolation="linear"), X),
    "spline_periodic": (SplineTransformer(extrapolation="periodic", include_bias=False), X),
    "spline_error": (SplineTransformer(extrapolation="error"), X),
    "extra_tree": (ExtraTreeRegressor(max_depth=8, random_state=0), X),
    "extra_tree_labels": (ExtraTreeClassifier(max_depth=8, random_state=0), X),
    "forest": (RandomForestRegressor(4, max_depth=6, random_state=0), X),
    "forest_labels": (RandomForestClassifier(4, max_depth=6, random_state=0), X),
    "extra_trees": (ExtraTreesRegressor(4, max_depth=6, random_state=0), X),
    "extra_trees_labels": (ExtraTreesClassifier(4, max_depth=6, random_state=0), X),
    "isolation": (IsolationForest(n_estimators=5, random_state=0), X),
    "isolation_features": (IsolationForest(n_estimators=5, max_features=0.5, contamination=0.1, random_state=0), X),
    "ada": (AdaBoostRegressor(n_estimators=4, random_state=0), X),
    "ada_labels": (AdaBoostClassifier(n_estimators=4, random_state=0), X),
    "bagging": (BaggingRegressor(DecisionTreeRegressor(max_depth=5), 4, max_features=0.7, random_state=0), X),
    "bagging_labels": (BaggingClassifier(DecisionTreeClassifier(max_depth=5), 4, random_state=0), X),
    "bagging_ridge": (BaggingRegressor(Ridge(), 3, random_state=0), X),
    "near": (NearestNeighbors(n_neighbors=3, algorithm="kd_tree"), X[:, :3]),
    "near_labels": (KNeighborsClassifier(3, algorithm="ball_tree", weights="distance"), X[:5000, :3]),
    "near_numbers": (KNeighborsRegressor(3, algorithm="kd_tree"), X[:, :3]),
    "near_brute": (KNeighborsClassifier(3, algorithm="brute"), X[:3000, :3]),
}
METHODS = ("transform", "inverse_transform", "predict", "predict_proba", "decision_function", "score_samples", "kneighbors")
LABELLED = ("target_labels",)


@pytest.fixture(scope="module")
def fitted():
    made = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (estimator, data) in ESTIMATORS.items():
            labels = LABEL if name in LABELLED or sklearn.base.is_classifier(estimator) else NUMBER
            made[name] = clone(estimator).fit(data, labels[: len(data)])
    return made


def _sums():
    return [zlib.crc32(np.ascontiguousarray(x)) for x in (X, HOLES, CODES, NUMBER)]


SUMS = _sums()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    # All that can be shared is: test_threads_by_work has the limits.
    monkeypatch.setattr(turbosk._calls, "MIN_ITEMS", 1 << 12)
    monkeypatch.setattr(turbosk._calls, "HELD", {})
    turbosk.uninstall()
    turbosk.set_threads(4)
    yield
    turbosk.uninstall()
    turbosk.set_threads(0)
    assert _sums() == SUMS  # the tables are for all tests


def outcome(f):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            result = f()
        except Exception as error:
            return type(error).__name__, str(error)
    said = {str(w.message) for w in seen}
    if platform.system() == "Darwin":  # Apple's BLAS loses this one now and then, in scikit-learn alone too
        said -= {"invalid value encountered in matmul", "invalid value encountered in dot"}
    return result, sorted(said)


X86 = platform.machine().lower() in ("x86_64", "amd64")


def _difference(x, y):
    """How far apart two arrays of a kind are, in one line."""
    size, (x, y) = x.itemsize, (np.frombuffer(a.tobytes(), np.uint8).reshape(-1, a.itemsize) for a in (x, y))
    where = np.flatnonzero((x != y).any(axis=1))
    return f"{len(where)} of {len(x)} values of {size} bytes differ, the first at {where[0]}"


def same(x, y):
    """Equal down to types, bits, order of attributes and memory layout."""
    assert type(x) is type(y)
    if sparse.issparse(x):
        assert x.shape == y.shape and x.has_sorted_indices == y.has_sorted_indices
        x, y = (x.data, x.indices, x.indptr), (y.data, y.indices, y.indptr)
    if isinstance(x, BaseEstimator):
        x, y = vars(x), vars(y)
    if isinstance(x, np.random.RandomState):
        x, y = x.get_state(), y.get_state()
    if isinstance(x, pd.DataFrame):
        pd.testing.assert_frame_equal(x, y, check_exact=True)
        for a, b in zip(x.items(), y.items()):
            same(a[1].to_numpy(), b[1].to_numpy())
    elif isinstance(x, np.ndarray):
        assert x.dtype == y.dtype and x.shape == y.shape
        if x.flags.forc:  # a view into something larger may come back as an array of its own
            assert x.flags.c_contiguous == y.flags.c_contiguous and x.flags.f_contiguous == y.flags.f_contiguous
        if x.dtype == object:  # the bytes would be addresses
            same(x.ravel().tolist(), y.ravel().tolist())
        else:  # outside of the assert, which would print all of the bytes
            if not X86 and x.dtype.kind == "f":  # numpy's sort writes a NaN of its own there, and 0.0 and -0.0 in any order
                x, y = (np.where(a != a, np.nan, a + 0.0).astype(a.dtype) for a in (x, y))
            alike = x.tobytes() == y.tobytes()
            assert alike, _difference(x, y)
    elif isinstance(x, dict):
        same(list(x.items()), list(y.items()))
    elif isinstance(x, (list, tuple)):
        assert len(x) == len(y)
        for a, b in zip(x, y):
            same(a, b)
    elif not callable(x):
        assert repr(x) == repr(y)


def check(f):
    turbosk.uninstall()
    x, said = outcome(f)
    turbosk.install()
    y, says = outcome(f)
    assert said == says
    same(x, y)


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
        "named": pd.DataFrame(data, columns=list("abcdefghi")[: data.shape[1]]),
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


def test_boosting_unchecked(fitted):
    lost = X.copy()
    lost[::3, ::2] = np.nan

    def predict(model):
        with sklearn.config_context(assume_finite=True):
            return model.predict(lost)

    check(lambda: predict(fitted["boosting"]))
    check(lambda: list(fitted["boosting"].staged_predict(X)))
    check(lambda: GradientBoostingClassifier(n_estimators=6, max_depth=5, random_state=1).fit(X, LABEL).predict_proba(X))


def test_in_place(fitted):
    turbosk.install()
    x = HOLES.copy()
    assert fitted["imputer_in_place"].transform(x) is x or np.shares_memory(fitted["imputer_in_place"].transform(x), x)


def test_in_larger_models():
    check(lambda: make_pipeline(SimpleImputer(), QuantileTransformer(n_quantiles=50, random_state=0), GaussianNB()).fit(HOLES, LABEL).predict(HOLES))
    forest = RandomForestRegressor(5, max_depth=6, random_state=0).fit(X, NUMBER)
    check(lambda: forest.predict(X))


def test_subclass_and_pickle(fitted):
    class Mine(Binarizer):
        def transform(self, X):
            return super().transform(X) + len(X)

    check(lambda: Mine().fit(X).transform(X))
    turbosk.install()
    again = pickle.loads(pickle.dumps(fitted["tree"]))
    same(again.predict(X), fitted["tree"].predict(X))


def test_uninstall():
    held = lambda: [vars(owner).get(name) for owner, name, _ in turbosk._STEPS]
    before, steps = [getattr(c, n) for c, names in turbosk.METHODS.items() for n in names], held()
    own = "predict" in DecisionTreeRegressor.__dict__
    turbosk.install()
    assert all(a is not b for a, b in zip(steps, held()))
    turbosk.uninstall()
    assert all(a is b for a, b in zip(steps, held()))
    assert before == [getattr(c, n) for c, names in turbosk.METHODS.items() for n in names]
    assert own == ("predict" in DecisionTreeRegressor.__dict__) and not turbosk.installed()


WORDS = np.array(["pear", "fig", "a longer one", "", "kiwi"])[rng.integers(0, 5, (20_011, 9))]
FITS = {
    "robust": (RobustScaler(), "table"),
    "robust_range": (RobustScaler(quantile_range=(10, 80), unit_variance=True), "table"),
    "robust_center": (RobustScaler(with_scaling=False), "table"),
    "robust_scale": (RobustScaler(with_centering=False), "table"),
    "robust_wrong": (RobustScaler(quantile_range=(80, 10)), "table"),
    "robust_in_place": (RobustScaler(copy=False), "table"),
    "quantile": (QuantileTransformer(n_quantiles=50, random_state=3), "table"),
    "quantile_all": (QuantileTransformer(n_quantiles=50, subsample=None), "table"),
    "quantile_generator": (QuantileTransformer(n_quantiles=50, subsample=999, random_state=np.random.RandomState(5)), "table"),
    "quantile_global": (QuantileTransformer(n_quantiles=50, subsample=999), "table"),
    "quantile_wrong": (QuantileTransformer(random_state="no"), "table"),
    "standard": (StandardScaler(), "table"),
    "standard_no_mean": (StandardScaler(with_mean=False), "table"),
    "standard_no_std": (StandardScaler(with_std=False), "table"),
    "power": (PowerTransformer(), "table"),
    "power_plain": (PowerTransformer(standardize=False), "table"),
    "power_box_cox": (PowerTransformer("box-cox"), "positive"),
    "bins": (KBinsDiscretizer(5, random_state=1), "table"),
    "bins_dense": (KBinsDiscretizer(5, encode="onehot-dense", dtype=np.float32, subsample=999, random_state=1), "table"),
    "bins_ordinal": (KBinsDiscretizer(5, encode="ordinal", quantile_method="linear", subsample=999), "table"),
    "bins_uniform": (KBinsDiscretizer(5, encode="ordinal", strategy="uniform"), "table"),
    "bins_means": (KBinsDiscretizer(3, encode="ordinal", strategy="kmeans", subsample=500, random_state=1), "table"),
    "bins_listed": (KBinsDiscretizer([3, 4, 5, 6, 7, 8, 9, 2, 3]), "table"),
    "imputer": (SimpleImputer(), "table"),
    "imputer_median": (SimpleImputer(strategy="median"), "table"),
    "imputer_indicator": (SimpleImputer(strategy="median", add_indicator=True), "table"),
    "imputer_kept": (SimpleImputer(strategy="median", keep_empty_features=True), "table"),
    "imputer_common": (SimpleImputer(strategy="most_frequent"), "codes"),
    "imputer_code": (SimpleImputer(strategy="most_frequent", missing_values=3), "codes"),
    "ordinal": (OrdinalEncoder(), "codes"),
    "ordinal_unknown": (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, max_categories=4), "codes"),
    "ordinal_missing": (OrdinalEncoder(encoded_missing_value=-2, dtype=int), "codes"),
    "ordinal_clash": (OrdinalEncoder(encoded_missing_value=2), "codes"),
    "ordinal_given": (OrdinalEncoder(categories=[np.arange(9.0)] * 9), "codes"),
    "onehot": (OneHotEncoder(), "codes"),
    "onehot_infrequent": (OneHotEncoder(min_frequency=2230, handle_unknown="infrequent_if_exist"), "codes"),
    "onehot_drop": (OneHotEncoder(drop="first", max_categories=5), "codes"),
    "onehot_given": (OneHotEncoder(categories=[[0, 1, 2, 3, 4, 5, 6, 7, 8]] * 9, min_frequency=0.111), "codes"),
    "onehot_too_few": (OneHotEncoder(categories=[[0, 1]] * 4), "codes"),
    "target": (TargetEncoder(cv=KFold(3)), "codes"),
    "target_smooth": (TargetEncoder(smooth=3.0, cv=KFold(3, shuffle=True, random_state=0)), "codes"),
    "target_seed": (TargetEncoder(cv=3, random_state=2), "codes"),
}


def _tables(kind):
    data = {"table": HOLES, "positive": np.abs(HOLES) + 0.1, "codes": CODES}[kind]
    whole = data if kind == "codes" else np.where(np.isnan(data), 0.5, data)
    constant, infinite, missing, gone = whole.copy(), whole.copy(), whole.copy(), whole.copy()
    constant[:, 4] = 2.5
    infinite[3, 5] = np.inf
    missing[::5, 1] = np.nan
    gone[:, 6] = np.nan
    return {
        "holes": data,
        "whole": whole,
        "single": whole.astype("f4"),
        "half": whole.astype("f2"),
        "integers": (whole * 10).astype(int),
        "small_integers": (whole * 3).astype("i1"),
        "booleans": whole > 1,
        "fortran": np.asfortranarray(whole),
        "fortran_single": np.asfortranarray(data.astype("f4")),
        "strided": np.repeat(whole, 2, axis=0)[::2],
        "ties": np.where(np.isnan(data), np.nan, np.round(data, 1)),
        "constant": constant,
        "infinite": infinite,
        "missing": missing,
        "gone": gone,
        "pair": np.tile(whole[:, :2], (4, 1)),
        "column": np.tile(whole[:, :1], (8, 1)),
        "zeros": np.where(whole > 0.5, -0.0, 0.0),
        "small": whole[:10],
        "empty": whole[:0],
        "named": pd.DataFrame(whole, columns=list("abcdefghi")),
        "sparse": sparse.csr_matrix(whole),
        "words": WORDS,
        "word_objects": WORDS.astype(object),
        "word_frame": pd.DataFrame(WORDS),
        "list": whole[:20].tolist(),
    }


def _fitted(estimator, x, *args, method="fit", **kwargs):
    np.random.seed(7)
    estimator = clone(estimator)
    found = getattr(estimator, method)(x.copy() if hasattr(x, "copy") else x, *args, **kwargs)
    return None if found is estimator else found, vars(estimator), np.random.get_state()


@pytest.mark.parametrize("name", FITS)
def test_fit(name):
    estimator, kind = FITS[name]
    for shape, x in _tables(kind).items():
        if name.startswith("power") and shape not in ("holes", "single", "fortran_single", "constant", "infinite", "pair"):
            continue  # slow
        rows = len(x) if not sparse.issparse(x) else x.shape[0]
        y = np.resize(NUMBER, rows)
        check(lambda: _fitted(estimator, x, y))
        if name.startswith(("power", "target", "quantile_generator")):
            check(lambda: _fitted(estimator, x, y, method="fit_transform"))


@pytest.mark.parametrize("name", ["target", "target_smooth"])
def test_fit_labels(name):
    for y in (LABEL, LABEL == "low", LABEL.astype(object)):
        check(lambda: _fitted(FITS[name][0], CODES, y))
        check(lambda: _fitted(FITS[name][0], CODES, y, method="fit_transform"))


def test_fit_weights():
    weight = rng.integers(0, 4, len(X)).astype(float)
    for estimator in (
        KBinsDiscretizer(5, random_state=0),
        KBinsDiscretizer(5, subsample=500, random_state=0),
        KBinsDiscretizer(5, strategy="uniform", encode="ordinal"),
        QuantileTransformer(n_quantiles=20, random_state=0),
        QuantileTransformer(n_quantiles=20, subsample=None),
    ):
        for w in (weight, weight * 0.3, weight.astype("f4"), weight[:5], -weight):
            check(lambda: _fitted(estimator, X, sample_weight=w))


def test_fit_twice():
    def again(estimator, first, second):
        return vars(clone(estimator).fit(first).fit(second))

    named = pd.DataFrame(CODES, columns=list("abcdefghi"))
    for name in ("robust", "quantile", "power", "bins", "imputer_median", "onehot_infrequent", "ordinal_unknown"):
        check(lambda: again(FITS[name][0], named, CODES))
        check(lambda: again(FITS[name][0], CODES[:50, :3], CODES))
    check(lambda: vars(KBinsDiscretizer(3).fit(X).set_params(encode="ordinal").fit(X)))


def test_generator_continues():
    def twice():
        generator = np.random.RandomState(4)
        generator.normal()  # keeps the second of a pair for the next call
        models = [clone(QuantileTransformer(n_quantiles=9, subsample=99)).set_params(random_state=generator).fit(X) for _ in range(2)]
        return [m.quantiles_ for m in models], models[0].random_state is generator, generator.normal(size=5)

    check(twice)


def test_arguments():
    check(lambda: RobustScaler().fit())
    check(lambda: StandardScaler().fit(X).transform())
    check(lambda: vars(RobustScaler().fit(X=X)))
    check(lambda: StandardScaler().fit(X).transform(X=X))
    check(lambda: StandardScaler().fit(X).transform(X.copy(), copy=False))
    check(lambda: DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, NUMBER).predict(X=X))
    near = NearestNeighbors(n_neighbors=4, algorithm="kd_tree").fit(X[:, :3])
    check(lambda: near.kneighbors())
    check(lambda: near.kneighbors(X[:, :3], 2))
    check(lambda: near.kneighbors(X[:, :3], n_neighbors=2, return_distance=False))
    check(lambda: near.kneighbors(X[:, :3], n_neighbors=10**6))
    two = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, np.stack([LABEL, NUMBER > 0], 1))
    check(lambda: two.predict(X))
    check(lambda: two.predict_proba(X))


def test_inputs_and_encoder_stay(fitted):
    turbosk.install()
    for name in ("standard", "robust", "minmax", "power", "bins_sparse", "onehot"):
        estimator, data = fitted[name], ESTIMATORS[name][1]
        before, state = data.copy(), pickle.dumps(estimator)
        estimator.transform(data)
        clone(estimator).fit(data)
        stayed = data.tobytes() == before.tobytes() and pickle.dumps(estimator) == state
        assert stayed, name


def test_no_reference():
    turbosk.install()
    for name, (estimator, kind) in FITS.items():
        if "wrong" not in name and "clash" not in name and "few" not in name:
            made = clone(estimator).fit(_tables(kind)["whole"], NUMBER)
            found = b"turbosk" in pickle.dumps(made)
            assert not found, name
            same(vars(clone(made)).keys() - {"random_state"}, vars(clone(estimator)).keys() - {"random_state"})


def test_strings():
    for words in (WORDS, WORDS.astype(object)):
        for encoder in (OrdinalEncoder(), OneHotEncoder(), OneHotEncoder(handle_unknown="ignore")):
            check(lambda: clone(encoder).fit(words).transform(words))
            check(lambda: clone(encoder).fit(words[:, ::-1]).transform(np.where(words == "fig", "new", words)))
    holes = WORDS.astype(object)
    holes[::5, 2], holes[::7, 3], holes[1::7, 3] = np.nan, None, float("nan")
    check(lambda: OrdinalEncoder().fit(holes).transform(holes))
    check(lambda: OrdinalEncoder().fit_transform(pd.DataFrame(holes)))
    mixed = holes.copy()
    mixed[4, 4] = 3
    check(lambda: OrdinalEncoder().fit(mixed))
    check(lambda: OrdinalEncoder().fit(holes).transform(mixed))


def test_labels():
    many = rng.integers(0, 6, 200_000)
    other = np.where(rng.random(200_000) < 0.3, rng.integers(0, 6, 200_000), many)
    for y, z in ((many, other), (many.astype(float), other.astype(float)), (many * 3 - 5, other * 3 - 5)):
        check(lambda: classification_report(y, z))
        check(lambda: precision_recall_fscore_support(y, z, sample_weight=np.arange(200_000) % 3))
        check(lambda: LabelEncoder().fit(y[:100]).transform(z))
        check(lambda: LabelEncoder().fit(y[:100]).transform(z + (z == z[7])))
    check(lambda: LabelEncoder().fit([1.0, np.nan]).transform(np.where(many > 2, 1.0, np.nan)))


def test_scores():
    truth = rng.integers(0, 5, 30_000)
    scores = rng.random((30_000, 5))
    scores /= scores.sum(axis=1, keepdims=True)
    table, weight = np.eye(5, dtype=int)[truth], rng.random(30_000)
    for average in ("macro", "weighted", "micro", None):
        for w in (None, weight):
            check(lambda: roc_auc_score(truth, scores, multi_class="ovr", average=average, sample_weight=w))
            check(lambda: roc_auc_score(table, scores, average=average, sample_weight=w))
            check(lambda: average_precision_score(table, scores, average=average, sample_weight=w))
    check(lambda: roc_auc_score(truth, scores, multi_class="ovo"))
    check(lambda: roc_auc_score(np.where(table[:, :1] > 5, 1, table * [1, 1, 0, 1, 1]), scores))  # a class is missing
    check(lambda: roc_auc_score(table, np.where(scores > 0.9, np.nan, scores)))
    check(lambda: roc_auc_score(table * 2, scores))


class Watched:
    """turbosk._core, or an object from it, that notes which calls took their input."""

    def __init__(self, real, done):
        self._real, self._done = real, done

    def __getattr__(self, name):
        member = getattr(self._real, name)
        if not callable(member):
            return member

        def call(*args):
            found = member(*([a._real if type(a) is Watched else a for a in x] if type(x) is list else x for x in args))
            if isinstance(member, type):
                return Watched(found, self._done)
            if found is not None and found is not False:
                self._done.append(name)
            return found

        return call


turbosk._rounding.LEAST.update(dict.fromkeys(turbosk._rounding.LEAST, 0))  # here all calls are small


@pytest.fixture
def shared(monkeypatch):
    """What did the work: loops of turbosk by name, and "pieces" for each time
    that threads of Python shared it, or "whole" where they could not."""
    for name in turbosk._rounding.CHECKS:  # they use the loops as well
        turbosk._rounding.rounds_alike(name)
    done, original = [], split.pieces

    def pieces(job, ranges):
        found = original(job, ranges)
        if job.__name__ != "put" and not split.in_worker():
            done.append("whole" if found is None else "pieces")
        return found

    monkeypatch.setattr(split, "pieces", pieces)
    for module in (turbosk._kernels, turbosk._encode, turbosk._fit, turbosk._power, turbosk._columns, turbosk._compose):
        monkeypatch.setattr(module, "_core", Watched(turbosk._kernels._core, done))
    turbosk.install()
    return done


# The loops that each call takes, a line per method where they differ. With "pieces" the
# rest of the call is scikit-learn's own code on threads; without any, all of it.
# Loops that stand in for compiled code, and what they are compared by.
COMPARED = {"quantiles": "interpolation", "splines": "splines", "nearest": "distances", "target_means": "encodings", "fold_means": "encodings"}


def left_out(name, loops) -> bool:
    """Whether the installed libraries round in a way that a loop does not know,
    as builds for ARM may: scikit-learn then does the work."""
    wanted = {COMPARED[loop] for loop in loops if loop in COMPARED} | ({"boosting"} if name.startswith("boosting") else set())
    odd = "normalize" in loops and turbosk._kernels._lanes(X.shape[1], X.dtype) is None
    return odd or not all(map(turbosk._rounding.rounds_alike, wanted))


CALLS = {
    "binarizer imputer maxabs robust standard standard_no_mean": ["each"],
    "bins bins_sparse": ["bins"],
    "bins_dense": ["bins dense"],
    "onehot_dense": ["dense places"],
    "ordinal ordinal_unknown target": ["values"],
    "onehot onehot_infrequent": ["places"],
    "normalizer": ["normalize"],
    "quantile": ["quantiles"],
    "power_plain": ["power"],
    "polynomial": ["products"],
    "spline": ["splines"],
    "tree boosting extra_tree forest extra_trees bagging": ["predict"],
    "tree_labels extra_tree_labels forest_labels extra_trees_labels bagging_labels": ["labels", "predict"],
    "ada": ["medians"],
    "isolation isolation_features": ["scores"],
    "bayes": ["likelihoods", "likelihoods pieces"],
    "boosting_labels ada_labels": ["predict"],
    "near near_numbers": ["nearest pieces"],
    "normalizer_max quantile_normal imputer_indicator onehot_ignore target_labels minmax power power_box_cox "
    "polynomial_fortran spline_sparse spline_periodic spline_error near_labels": ["pieces"],
    "imputer_in_place robust_in_place boosting_from_ridge bagging_ridge near_brute": [""],
}


@pytest.mark.parametrize("name, wanted", [(name, wanted) for names, wanted in CALLS.items() for name in names.split()])
def test_is_split(name, wanted, fitted, shared):
    estimator, data = fitted[name], ESTIMATORS[name][1]
    methods = [m for m in turbosk.METHODS[type(estimator)] if m != "fit" and hasattr(estimator, m)]
    for method, loops in zip(methods, wanted * len(methods) if len(wanted) == 1 else wanted, strict=True):
        shared.clear()
        getattr(estimator, method)(data.copy())
        if not left_out(name, loops.split()):
            assert sorted(set(shared)) == loops.split(), method


FIT_CALLS = {
    "robust robust_range robust_center robust_scale imputer_median imputer_kept": "windows",
    "bins": "ordinary windows",
    "bins_dense quantile_all": "lines ordinary pieces",
    "quantile quantile_generator quantile_global": "drawn_quantiles ordinary",
    "standard standard_no_mean standard_no_std imputer": "moments",
    "power": "moments pieces power_line power_open power_search",
    "power_plain": "moments pieces power_open power_search",
    "imputer_common imputer_code ordinal ordinal_missing ordinal_given onehot": "count_values",
    "target target_smooth target_seed": "count_values target_means values",
    "power_box_cox": "moments pieces",
    "ordinal_unknown onehot_infrequent onehot_drop onehot_given": "pieces",
    "robust_in_place bins_means bins_listed bins_ordinal bins_uniform imputer_indicator": "",
}


@pytest.mark.parametrize("name, wanted", [(name, wanted) for names, wanted in FIT_CALLS.items() for name in names.split()])
def test_fit_is_split(name, wanted, shared):
    estimator, kind = FITS[name]
    clone(estimator).fit(_tables(kind)["whole"], NUMBER)
    if not left_out(name, wanted.split()):
        assert sorted(set(shared)) == wanted.split()
    if name in ("onehot", "ordinal"):
        shared.clear()
        clone(estimator).fit(WORDS)
        assert shared == ["pieces"]


def test_steps_are_split(shared):
    def taken(f):
        shared.clear()
        f()
        return sorted(set(shared))

    y = rng.integers(0, 6, 200_000)
    table, scores = np.eye(5, dtype=int)[y[:30_000] % 5], rng.random((30_000, 5))
    assert taken(lambda: LabelEncoder().fit(y[:99]).transform(y)) == ["values"]
    assert taken(lambda: classification_report(y, np.sort(y))) == ["agreement"]
    assert taken(lambda: roc_auc_score(table, scores)) == ["areas"]
    assert taken(lambda: roc_auc_score(table[:, 0], scores[:, 0])) == ["areas"]
    assert taken(lambda: roc_auc_score(table, scores, sample_weight=scores[:, 0])) == ["pieces"]
    assert taken(lambda: OrdinalEncoder().fit(WORDS[:99]).transform(WORDS)) == ["text_codes"]
    if left_out("target", ["fold_means"]):
        return
    for model, target in ((TargetEncoder(), NUMBER), (TargetEncoder(cv=3), LABEL == "low")):
        assert taken(lambda: model.fit_transform(CODES, target)) == ["count_values", "fold_means", "target_means", "values"]
