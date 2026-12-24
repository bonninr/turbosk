"""The loops of turbosk on shapes, sizes and values that test_parity leaves out."""
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, multilabel_confusion_matrix
from sklearn.naive_bayes import GaussianNB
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
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import turbosk
from test_parity import _clean, _fitted, check  # noqa: F401

rng = np.random.default_rng(1)
WIDE = rng.normal(size=(70_001, 30))


def tables(rows, columns):
    """Numbers in rows without gaps, in rows with gaps, and with gaps in the rows."""
    yield WIDE[:rows, :columns].copy()
    yield WIDE[:rows, :columns]
    if columns <= 14:
        yield WIDE[:rows, 1 : 2 * columns + 1 : 2]


SHAPES = [(1, 3), (7, 1), (255, 4), (257, 9), (1025, 30), (60_003, 5), (70_001, 28)]
TRANSFORMS = [
    StandardScaler(),
    StandardScaler(with_std=False),
    StandardScaler(with_mean=False),
    MinMaxScaler((-1, 3)),
    MinMaxScaler(clip=True),
    MaxAbsScaler(),
    MaxAbsScaler(clip=True),
    RobustScaler(),
    RobustScaler(with_centering=False),
    RobustScaler(with_scaling=False),
    Normalizer(),
    Normalizer("l1"),
    Binarizer(threshold=1),
    Binarizer(threshold=np.float64(0.3)),
    SimpleImputer(),
    SimpleImputer(strategy="median"),
    SimpleImputer(strategy="constant", fill_value=2.0),
    PolynomialFeatures(1),
    PolynomialFeatures(2, include_bias=False),
    PolynomialFeatures(2, interaction_only=True),
    PolynomialFeatures((2, 2)),
    *(SplineTransformer(n_knots=k, degree=d) for k, d in ((2, 1), (5, 0), (4, 2), (5, 3), (9, 4), (25, 5), (3, 8))),
    SplineTransformer(knots="quantile"),
    SplineTransformer(include_bias=False),
    SplineTransformer(extrapolation="linear"),
    KBinsDiscretizer(4, encode="ordinal"),
    KBinsDiscretizer(40, encode="ordinal", strategy="uniform"),
    KBinsDiscretizer(30),
    PowerTransformer(),
    PowerTransformer(standardize=False),
]


@pytest.mark.parametrize("shape", SHAPES)
def test_transform(shape):
    holes = WIDE[:2000, : shape[1]].copy()
    holes[::5, 0] = np.nan
    for estimator in TRANSFORMS:
        for kind in ("f8", "f4"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                data = holes if isinstance(estimator, SimpleImputer) else WIDE[:2000, : shape[1]]
                fitted = clone(estimator).fit(data.astype(kind))
            for x in tables(*shape):
                check(lambda: fitted.transform(x.astype(kind) if kind == "f4" else x))
            if len(x) > 1:
                odd = x.astype(kind)
                odd[-1, -1] = np.nan
                check(lambda: fitted.transform(odd))
                odd[-1, -1], odd[0, 0] = 1e30, -0.0
                check(lambda: fitted.transform(odd))


def test_long_products():
    for model in (PolynomialFeatures(3, include_bias=False), PolynomialFeatures((0, 4), interaction_only=True), PolynomialFeatures((2, 3))):
        for x in tables(30_001, 5):
            check(lambda: model.fit(x).transform(x))


def test_values_at_the_edges():
    for estimator in (SplineTransformer(), KBinsDiscretizer(5, encode="ordinal"), KBinsDiscretizer(5, encode="ordinal", strategy="uniform")):
        fitted = estimator.fit(WIDE[:500, :3])
        edges = fitted.bin_edges_ if hasattr(fitted, "bin_edges_") else [s.t for s in fitted.bsplines_]
        marks = np.unique(np.concatenate([[e, np.nextafter(e, -9), np.nextafter(e, 9)] for e in edges], axis=None))
        check(lambda: fitted.transform(np.resize(marks[np.isfinite(marks)], (3 * len(marks), 3))))


def test_trouble():
    """Overflow and the like warn as they do in scikit-learn."""
    x = np.where(rng.random((60_000, 3)) < 0.001, 1e308, WIDE[:60_000, :3])
    scaler = StandardScaler().fit(WIDE[:99, :3])
    scaler.scale_ = np.array([1e-9, 1.0, 1.0])
    for f in (scaler.transform, Normalizer().fit(x).transform, PolynomialFeatures().fit(x).transform):
        check(lambda: f(x))
        check(lambda: f(x[:50] * 0 + 1e200))
    tree = DecisionTreeRegressor(max_depth=3, random_state=0).fit(WIDE[:99, :3], WIDE[:99, 3])
    check(lambda: tree.predict(x))
    with np.errstate(under="raise"):
        check(lambda: Normalizer().fit(x).transform(WIDE[:60_000, :3] * 1e-300))


@pytest.mark.parametrize("threads", [1, 3])
def test_trees(threads):
    turbosk.set_threads(threads)
    holes = np.where(rng.random((3000, 6)) < 0.1, np.nan, WIDE[:3000, :6])
    y, kinds = WIDE[:3000, 6] * WIDE[:3000, 0], np.digitize(WIDE[:3000, 1], [-1, 0, 1])
    for x in (WIDE[:3000, :6], holes):
        for model, target in (
            (DecisionTreeRegressor(random_state=0), y),
            (DecisionTreeRegressor(max_depth=1, random_state=0), y),
            (DecisionTreeRegressor(random_state=0), np.stack([y, y], axis=1)),
            (DecisionTreeClassifier(random_state=0), kinds),
            (RandomForestRegressor(7, random_state=0), y),
            (ExtraTreesRegressor(3, min_samples_leaf=5, random_state=0), y),
            (RandomForestClassifier(5, random_state=0), kinds == 2),
            (BaggingRegressor(DecisionTreeRegressor(), 5, max_features=3, random_state=0), y),
            (BaggingClassifier(DecisionTreeClassifier(max_depth=4), 5, max_features=0.5, random_state=0), kinds),
            (IsolationForest(n_estimators=7, max_features=4, random_state=0), None),
            (AdaBoostRegressor(n_estimators=7, random_state=0), y),
            (AdaBoostRegressor(n_estimators=30, random_state=0), y),
            (GradientBoostingRegressor(n_estimators=9, max_depth=7, init="zero", random_state=0), y),
            (GradientBoostingRegressor(n_estimators=9, loss="huber", random_state=0), y),
            (GradientBoostingClassifier(n_estimators=4, random_state=0), kinds),
            (GradientBoostingClassifier(n_estimators=4, random_state=0), kinds > 1),
        ):
            try:
                model.fit(x, target)
            except ValueError:
                continue  # does not take NaN
            for part in (WIDE[:1, :6], WIDE[:77, :6], WIDE[:, :6], WIDE[:9000, :6].astype("f4"), np.resize(holes, (30_000, 6))):
                for method in ("predict", "predict_proba", "decision_function", "score_samples"):
                    if hasattr(model, method):
                        check(lambda: getattr(model, method)(part))


@pytest.mark.parametrize("columns", [1, 5, 8, 23, 30, 150])
def test_bayes(columns):
    x = np.resize(WIDE, (9000, columns))
    model = GaussianNB().fit(x[:500], np.arange(500) % 3)
    check(lambda: model.predict_proba(x))
    check(lambda: model.predict_log_proba(x))


def test_categories():
    base = rng.integers(0, 40, (30_001, 6))
    kinds = base, base.astype("i4"), base * 1000 - 7, base / 8, (base * 0.1).astype("f4"), base * 1e12, base > 3, -base * 1.0, base.astype("i2")
    for values in kinds:
        for x in (values, values[:, ::2], np.asfortranarray(values)):
            check(lambda: _fitted(OrdinalEncoder(), x))
            for model in (OrdinalEncoder(dtype="f4"), OrdinalEncoder(), OneHotEncoder(), OneHotEncoder(dtype=int), TargetEncoder(cv=3)):
                model.fit(x[:4000], base[:4000, 0] * 0.3)
                check(lambda: model.transform(x))
            check(lambda: _fitted(SimpleImputer(strategy="most_frequent"), x))
            check(lambda: _fitted(SimpleImputer(strategy="most_frequent", missing_values=x[0, 0].item()), x))
            check(lambda: LabelEncoder().fit(x[:, 1]).transform(x[:, 1]))
    with_gaps = np.where(base == 5, np.nan, base)
    for model in (OrdinalEncoder(), OrdinalEncoder(encoded_missing_value=-9), OneHotEncoder(), TargetEncoder(cv=3)):
        model.fit(with_gaps, base[:, 0] * 0.3)
        check(lambda: model.transform(with_gaps))
        check(lambda: model.transform(np.where(base == 6, np.inf, with_gaps)))
    check(lambda: _fitted(TargetEncoder(cv=3), with_gaps, base[:, 0] % 2, method="fit_transform"))
    check(lambda: _fitted(TargetEncoder(cv=3), with_gaps, base[:, 0] % 3, method="fit_transform"))


def test_words():
    many = np.array([f"w{i}" * (i % 5 + 1) for i in range(3000)] + ["", "\0a", "ab", "ab\0c", "\u65e5\u672c", "a" * 40])
    x = many[rng.integers(0, len(many), (40_000, 2))]
    model = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(x[:9000])
    for values in (x, x.astype("U60"), x.astype("U3"), x[:, ::-1], x.astype(object)):
        check(lambda: model.transform(values))
    check(lambda: LabelEncoder().fit(x[:, 0]).transform(x[:, 0]))
    check(lambda: LabelEncoder().fit(x[:, 0]).transform(np.where(x[:, 1] == "ab", "new", x[:, 0])))


def test_label_counts():
    y, z = rng.integers(0, 7, (2, 50_000))
    for a, b in ((y, z), (y % 2, z % 2), (y % 3, z + 9), (y * 1.0, z * 1.0), (y, z.astype("i4")), (y > 3, z > 3), (y, y), (y * 0, z * 0)):
        check(lambda: multilabel_confusion_matrix(a, b))
        check(lambda: classification_report(a, b, zero_division=0))
        check(lambda: classification_report(a, b, output_dict=True))
        check(lambda: classification_report(a, b, labels=[1, 0], zero_division=1))
        check(lambda: confusion_matrix(a, b))


@pytest.mark.parametrize("rows", [5001, 30_000])
def test_fit(rows):
    x = WIDE[:rows]
    signs = np.stack([np.abs(x[:, 0]), -np.abs(x[:, 1]), x[:, 2], x[:, 3] * 1e5, x[:, 4] * 1e-5, np.round(x[:, 5]) + 0.0], axis=1)
    for data in (x, signs, x.astype("f4"), np.asfortranarray(x), np.where(x > 2, np.nan, x)):
        for estimator in (
            RobustScaler(quantile_range=(1, 99)),
            QuantileTransformer(subsample=3000, random_state=2),
            QuantileTransformer(n_quantiles=77, subsample=None),
            KBinsDiscretizer(7, subsample=2000, random_state=2),
            KBinsDiscretizer(np.arange(2, 2 + data.shape[1]), encode="ordinal", quantile_method="linear"),
            KBinsDiscretizer(7, strategy="uniform"),
            SimpleImputer(strategy="median"),
        ):
            check(lambda: _fitted(estimator, data))
    check(lambda: _fitted(PowerTransformer(), signs))
    check(lambda: _fitted(PowerTransformer(), signs, method="fit_transform"))
