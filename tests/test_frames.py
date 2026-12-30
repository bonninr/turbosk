"""Data frames, pipelines and n_jobs, against scikit-learn itself."""
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector, make_column_transformer
from sklearn.ensemble import (
    BaggingClassifier,
    BaggingRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    KBinsDiscretizer,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    StandardScaler,
    TargetEncoder,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeRegressor

import turbosk
import test_parity
from test_parity import FITS, LABELLED, METHODS, _clean, _fitted, check, left_out, same, shared  # noqa: F401

rng = np.random.default_rng(1)
NAMES = list("abcdefghi")
ROWS = 6007
ESTIMATORS = {name: (model, data[:ROWS]) for name, (model, data) in test_parity.ESTIMATORS.items()}
NUMBER, LABEL = test_parity.NUMBER[:ROWS], test_parity.LABEL[:ROWS]


def _frames(data):
    """The table in all sorts of frames, for a model that saw NAMES."""
    named = pd.DataFrame(data, columns=NAMES[: data.shape[1]])
    mixed, odd = named.copy(), named.copy()
    mixed["a"], mixed["b"] = mixed["a"].astype("f4"), np.nan_to_num(mixed["b"] * 3).astype("i4")
    odd.iloc[7, 1], odd.iloc[3, 2] = np.inf, np.nan
    flags = named.copy()
    flags["c"] = flags["c"] > 0
    return {
        "named": named,
        "single": named.astype("f4"),
        "integers": (named.fillna(0) * 3).astype("i8"),
        "bytes": (named.fillna(0) * 3).astype("i1"),
        "mixed": mixed,
        "flags": flags,
        "taken apart": pd.DataFrame({name: named[name].to_numpy().copy() for name in named}),
        "other order": named[named.columns[::-1]],
        "one less": named.iloc[:, 1:],
        "one more": named.assign(extra=1.0),
        "no names": pd.DataFrame(data),
        "some names": named.rename(columns={"a": 0}),
        "same names": named.rename(columns={"a": "b"}),
        "index": named.set_index(np.arange(len(named))[::-1] * 2),
        "strided": named.iloc[::3],
        "odd values": odd,
        "nullable": named.convert_dtypes(),
        "nullable floats": named.astype("Float64"),
        "categories": named.round().astype("category"),
        "objects": named.astype(object),
        "one row": named.iloc[:1],
        "few": named.iloc[:300],
        "empty": named.iloc[:0],
        "array": data,
    }


def _unfitted(name):
    estimator, data = ESTIMATORS[name]
    return clone(estimator), data, LABEL if name in LABELLED or sklearn.base.is_classifier(estimator) else NUMBER


@pytest.fixture(scope="module")
def named():
    """The models of test_parity, fitted to a frame."""
    turbosk.uninstall()
    made = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ESTIMATORS:
            model, data, y = _unfitted(name)
            made[name] = model.fit(pd.DataFrame(data, columns=NAMES[: data.shape[1]]), y[: len(data)])
    return made


@pytest.mark.parametrize("name", ESTIMATORS)
def test_estimator(name, named):
    model, data = named[name], ESTIMATORS[name][1]
    for method in METHODS:
        if hasattr(model, method):
            for kind, x in _frames(data).items():
                if name != "near_brute" or kind in ("named", "other order"):  # all of it is scikit-learn's
                    check(lambda: getattr(model, method)(x.copy()))


@pytest.mark.parametrize("name", [name for name, (model, _) in ESTIMATORS.items() if hasattr(model, "transform")])
def test_containers(name, named):
    model, data = named[name], ESTIMATORS[name][1]
    if not hasattr(model, "set_output"):
        return
    frames = _frames(data)
    for kind in ("named", "index", "mixed", "other order", "array"):

        def by_model():
            np.random.seed(3)
            made = clone(model).set_output(transform="pandas").fit(frames[kind].copy(), LABEL[: len(data)])
            return _held(made, frames[kind].copy())

        def by_setting():
            with sklearn.config_context(transform_output="pandas"):
                return model.transform(frames[kind].copy())

        check(by_model)
        check(by_setting)


def _held(model, x):
    """The result, and the model after it."""
    return model.transform(x), vars(model)


@pytest.mark.parametrize("name", FITS)
def test_fit(name):
    estimator, kind = FITS[name]
    whole = test_parity._tables(kind)["whole"][:ROWS]
    for shape, x in _frames(whole).items():
        if name.startswith("power") and shape not in ("named", "mixed", "taken apart", "nullable", "odd values", "same names"):
            continue  # slow
        y = np.resize(NUMBER, len(x))
        check(lambda: _fitted(estimator, x, y))
        if name.startswith("target"):
            check(lambda: _fitted(estimator, x, y, method="fit_transform"))
            check(lambda: _fitted(estimator, x, pd.Series(y, index=x.index if shape == "index" else None), method="fit_transform"))


def test_fit_again():
    named = pd.DataFrame(ESTIMATORS["bins"][1], columns=NAMES)
    for name in ("robust", "quantile", "power", "bins", "imputer_median", "onehot_infrequent", "ordinal_unknown", "standard"):
        for first, second in ((named, named[NAMES[::-1]]), (named.to_numpy(), named), (named, named.set_axis(range(9), axis=1))):
            check(lambda: vars(clone(FITS[name][0]).fit(first.round()).fit(second.round())))
            check(lambda: vars(clone(FITS[name][0]).fit(first.round()).fit(second.round().astype("Float64"))))


# ---- Text --------------------------------------------------------------------------


def _text(n=ROWS):
    """Columns of all types, with few different values."""
    pick = lambda values: np.array(values, dtype=object)[rng.integers(0, len(values), n)]
    words, holes = pick(["pear", "fig", "a longer one", "", "kiwi", "żółw", "🐢", "Ä"]), pick(["x", "yy", None, "zzz"])
    gaps = pick(["x", "yy", np.nan, float("nan"), "zzz"])
    return pd.DataFrame(
        {
            "str": pd.Series(words, dtype="str"),
            "holes": pd.Series(np.where(holes == None, np.nan, holes), dtype="str"),  # noqa: E711
            "object": pd.Series(words, dtype=object),
            "none": pd.Series(holes, dtype=object),
            "nan": pd.Series(gaps, dtype=object),
            "new": pd.Series(["".join(w) for w in words], dtype=object),  # each an object of its own
            "category": pd.Series(words).astype("category"),
            "gone": pd.Series(np.where(holes == None, np.nan, holes)).astype(pd.CategoricalDtype(["zzz", "yy", "not there", "x"])),  # noqa: E711
            "grades": pd.Series(rng.integers(0, 4, n)).astype("category"),
            "int": rng.integers(-3, 9, n),
            "byte": rng.integers(0, 9, n).astype("u1"),
            "float": np.where(rng.random(n) < 0.1, np.nan, rng.integers(0, 5, n) / 2),
            "single": rng.integers(0, 5, n).astype("f4") / 3,
            "bool": rng.random(n) < 0.3,
        }
    )


TEXT = _text()
ENCODERS = {
    "ordinal": OrdinalEncoder(),
    "ordinal unknown": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-5),
    "ordinal f4": OrdinalEncoder(dtype="f4", max_categories=4),
    "ordinal i2": OrdinalEncoder(dtype="i2", encoded_missing_value=99, handle_unknown="use_encoded_value", unknown_value=98),
    "ordinal clash": OrdinalEncoder(encoded_missing_value=1),
    "one-hot": OneHotEncoder(),
    "one-hot dense": OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
    "one-hot ignore": OneHotEncoder(handle_unknown="ignore"),
    "one-hot dropped": OneHotEncoder(drop="first", handle_unknown="ignore", dtype="f4"),
    "one-hot binary": OneHotEncoder(drop="if_binary", sparse_output=False, dtype=int),
    "one-hot rare": OneHotEncoder(min_frequency=0.2, handle_unknown="infrequent_if_exist"),
    "one-hot few": OneHotEncoder(max_categories=3, handle_unknown="warn", sparse_output=False),
    "target": TargetEncoder(cv=KFold(3)),
    "target smooth": TargetEncoder(smooth=2.5, cv=3, random_state=0),
}


def _kinds(frame):
    """The frame with other values, orders and columns."""
    parts = []
    for _, column in frame.items():
        column = column.copy()
        if isinstance(column.dtype, pd.CategoricalDtype):
            column = column.cat.add_categories(["never seen"])
        if column.dtype.kind in "iO":
            column.iloc[5::977] = 77 if column.dtype.kind == "i" else "never seen"
        parts.append(column)
    other = pd.concat(parts, axis=1)
    return {
        "same": frame,
        "other values": other,
        "other order": frame[frame.columns[::-1]],
        "without names": frame.set_axis(range(frame.shape[1]), axis=1),
        "one more": frame.assign(extra=1),
        "one less": frame.iloc[:, 1:],
        "part": frame.iloc[4:5000:2],
        "few": frame.iloc[:40],
        "one": frame.iloc[:1],
        "none": frame.iloc[:0],
    }


COLUMNS = [["str"], ["str", "object", "new"], ["holes", "nan"], ["none"], ["category", "str"], ["gone", "bool"], ["grades", "int", "str"], ["int", "byte", "float", "single", "bool"], ["float"], ["str", "str"]]


@pytest.mark.parametrize("name", ENCODERS)
def test_text(name):
    for labels in (NUMBER, LABEL == "low", LABEL) if name.startswith("target") else (NUMBER,):
        for some in COLUMNS:
            frame = TEXT[some]
            y = pd.Series(labels)
            check(lambda: _fitted(ENCODERS[name], frame, y))
            if name.startswith("target"):
                check(lambda: _fitted(ENCODERS[name], frame, y, method="fit_transform"))
                check(lambda: _fitted(ENCODERS[name], frame, labels, method="fit_transform"))
            turbosk.uninstall()
            try:
                model = clone(ENCODERS[name]).fit(frame, y)
            except ValueError:
                continue
            for x in _kinds(frame).values():
                check(lambda: model.transform(x))
                check(lambda: _held(model, x))


def test_text_settings():
    frame = TEXT[["str", "category", "int"]]
    given = [["", "pear", "fig", "a longer one", "kiwi", "żółw", "🐢", "Ä"], ["fig", "pear"], np.arange(-3, 9)]
    for encoder in (OneHotEncoder, OrdinalEncoder):
        check(lambda: _fitted(encoder(categories=given), frame))
        check(lambda: _fitted(encoder(categories=[given[0], sorted(given[0]), given[2]], max_categories=3), frame))
        check(lambda: _fitted(encoder(categories=given[:2]), frame))
        check(lambda: _fitted(encoder(categories=[given[0], given[0], given[2]], min_frequency=2000), frame, method="fit_transform"))
    for output in ("pandas", "default"):
        for encoder in (OneHotEncoder(sparse_output=False), OneHotEncoder(), OrdinalEncoder(), TargetEncoder(cv=KFold(3))):
            check(lambda: clone(encoder).set_output(transform=output).fit(frame, NUMBER).transform(frame))
            check(lambda: clone(encoder).set_output(transform=output).fit_transform(frame, NUMBER))

    def fails_on_warnings():
        model = OneHotEncoder(max_categories=3, handle_unknown="warn").fit(frame)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return model.transform(_kinds(frame)["other values"])

    check(fails_on_warnings)
    many = pd.DataFrame({"many": [str(i % 700) for i in range(5000)], "all": [str(i) for i in range(5000)]})
    for some in (["many"], ["many", "all"]):
        for name in ENCODERS:
            check(lambda: _fitted(ENCODERS[name], many[some], np.arange(5000) % 2, method="fit_transform"))


def test_deprecated_parameters():
    """scikit-learn warns of them, each time from the same line."""
    frame, y = TEXT[["str", "int"]], LABEL == "low"
    for settings in ({"random_state": 3}, {"shuffle": False}, {"shuffle": True, "random_state": None}, {"random_state": np.random.RandomState(4)}, {"shuffle": 5}, {"random_state": -1}):
        for x in (frame, frame[["int"]].to_numpy().astype(float).repeat(2, axis=1)):
            for target in (y, NUMBER):
                check(lambda: _fitted(TargetEncoder(**settings), x, target, method="fit_transform"))

    def lines(action):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter(action)
            for _ in range(3):
                TargetEncoder(random_state=0).fit_transform(frame, y)
        return [(str(w.message), w.filename, w.lineno, w.category) for w in seen]

    check(lambda: lines("always"))
    check(lambda: lines("once"))
    check(lambda: lines("error"))


def test_text_of_others():
    class Word(str):
        pass

    for odd in (3, b"pear", Word("pear"), np.str_("pear"), True, 2.5, pd.NA, pd.Timestamp(0), ("a",)):
        frame = TEXT[["object"]].copy()
        frame.iloc[100, 0] = odd
        for name in ("ordinal unknown", "one-hot", "target"):
            check(lambda: _fitted(ENCODERS[name], frame, NUMBER, method="fit_transform"))
    for kind in ("string", "datetime64[ns]", "timedelta64[ns]"):
        frame = pd.DataFrame({"a": TEXT["str"].astype(kind) if kind == "string" else TEXT["int"].astype(kind)})
        for name in ("ordinal unknown", "one-hot", "target"):
            check(lambda: _fitted(ENCODERS[name], frame, NUMBER, method="fit_transform"))


def test_arrow():
    pa = pytest.importorskip("pyarrow")
    kinds = [pd.StringDtype("pyarrow", na_value=np.nan), pd.StringDtype("pyarrow"), pd.ArrowDtype(pa.string()), pd.ArrowDtype(pa.large_string())]
    for kind in kinds:
        frame = pd.DataFrame({"str": TEXT["str"].astype(kind), "holes": TEXT["holes"].astype(kind), "int": TEXT["int"]})
        parts = pd.concat([frame, frame.iloc[5:99]], ignore_index=True)
        for name in ENCODERS:
            for some in (["str"], ["str", "int"], ["holes", "str"]):
                for x in (frame[some], frame[some].iloc[3:], parts[some]):
                    check(lambda: _fitted(ENCODERS[name], x, np.resize(NUMBER, len(x)), method="fit_transform"))
                turbosk.uninstall()
                try:
                    model = clone(ENCODERS[name]).fit(frame[some], NUMBER)
                except Exception:
                    continue
                for x in _kinds(frame[some]).values():
                    check(lambda: model.transform(x))
    numbers = pd.DataFrame(ESTIMATORS["standard"][1], columns=NAMES).astype(pd.ArrowDtype(pa.float64()))
    check(lambda: StandardScaler().fit(numbers).transform(numbers))


def test_arrow_is_read_as_it_is(shared):  # noqa: F811
    pytest.importorskip("pyarrow")
    frame = TEXT[["str"]].astype(pd.StringDtype("pyarrow", na_value=np.nan))
    OrdinalEncoder().fit(frame).transform(frame)
    assert set(shared) == {"number_strings", "spread"}


# ---- Pipelines ---------------------------------------------------------------------


class Greedy(TransformerMixin, BaseEstimator):
    """Works in the table that it gets."""

    def fit(self, X, y=None):
        X.iloc[:, 0] = X.iloc[::-1, 0].to_numpy()
        return self

    def transform(self, X):
        X.iloc[3, 0] = X.iloc[4, 0]
        return X


def _people():
    numbers = pd.DataFrame(ESTIMATORS["imputer"][1][:, :3], columns=["age", "fare", "size"])
    return pd.concat([numbers, TEXT[["str", "object", "category", "int", "float"]]], axis=1)


PEOPLE = _people()
AMOUNTS, KINDS = ["age", "fare", "size"], ["str", "object", "category"]


def _steps(**settings):
    median = lambda: SimpleImputer(strategy="median")
    return [
        ("scaled", make_pipeline(median(), StandardScaler()), AMOUNTS),
        ("ranks", make_pipeline(median(), QuantileTransformer(n_quantiles=50, random_state=0)), AMOUNTS),
        ("bins", make_pipeline(median(), KBinsDiscretizer(5, encode="ordinal", quantile_method="averaged_inverted_cdf")), AMOUNTS),
        ("codes", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), KINDS),
        ("flags", OneHotEncoder(handle_unknown="ignore", **settings), KINDS),
        ("rates", TargetEncoder(random_state=0), KINDS + ["int"]),
    ]


TRANSFORMERS = {
    "dense": lambda: ColumnTransformer(_steps(sparse_output=False)),
    "sparse": lambda: ColumnTransformer(_steps()),
    "always sparse": lambda: ColumnTransformer(_steps(), sparse_threshold=1.0),
    "weights": lambda: ColumnTransformer(_steps(sparse_output=False), transformer_weights={"flags": 0.3, "codes": 2.0}),
    "passthrough": lambda: ColumnTransformer([("a", StandardScaler(), AMOUNTS), ("b", "drop", ["str"]), ("c", "passthrough", ["int", "float"])]),
    "remainder": lambda: ColumnTransformer([("a", OrdinalEncoder(), KINDS)], remainder="passthrough"),
    "remainder scaled": lambda: ColumnTransformer([("a", OrdinalEncoder(), KINDS)], remainder=MinMaxScaler()),
    "by place": lambda: ColumnTransformer([("a", StandardScaler(), [0, 2]), ("b", OrdinalEncoder(), slice(3, 6)), ("c", MinMaxScaler(), slice("age", "size"))]),
    "by mask": lambda: ColumnTransformer([("a", StandardScaler(), [True, False, True] + [False] * 5), ("b", OrdinalEncoder(), "str".split())]),
    "by type": lambda: make_column_transformer((StandardScaler(), make_column_selector(dtype_include="float")), (OneHotEncoder(), make_column_selector(dtype_exclude="number"))),
    "one name": lambda: ColumnTransformer([("a", FunctionTransformer(lambda s: s.str.len().to_numpy()[:, None]), "str"), ("b", StandardScaler(), AMOUNTS)]),
    "all": lambda: ColumnTransformer([("a", FunctionTransformer(lambda x: x[AMOUNTS] * 2), slice(None)), ("b", OrdinalEncoder(), KINDS)]),
    "greedy": lambda: ColumnTransformer([("a", Greedy(), AMOUNTS), ("b", StandardScaler(), AMOUNTS), ("c", Greedy(), KINDS[:1] + ["int"]), ("d", OrdinalEncoder(), KINDS[:1] + ["int"])]).set_output(transform="pandas"),
    "singles": lambda: ColumnTransformer([("a", FunctionTransformer(lambda x: x.to_numpy("f4")), AMOUNTS), ("b", StandardScaler(), AMOUNTS)]),
    "columns first": lambda: ColumnTransformer([("a", OrdinalEncoder(), KINDS), ("b", StandardScaler(), AMOUNTS), ("c", TargetEncoder(cv=KFold(3)), KINDS)]),
    "nothing": lambda: ColumnTransformer([("a", "drop", AMOUNTS), ("b", StandardScaler(), [])]),
}


@pytest.mark.parametrize("name", TRANSFORMERS)
def test_column_transformer(name):
    y = pd.Series(LABEL == "low")
    for output in ("default", "pandas"):

        def made(method):
            np.random.seed(3)
            model, x = TRANSFORMERS[name]().set_output(transform=output), PEOPLE.copy()
            return getattr(model, method)(x, y), x

        check(lambda: made("fit_transform"))
        check(lambda: _plain(made("fit")[0]))
        turbosk.uninstall()
        try:
            model = made("fit")[0]
        except ValueError:
            continue
        for kind, x in _kinds(PEOPLE).items():
            check(lambda: _held(model, x.copy())[0])


def _plain(model):
    """The attributes of all the parts of a model."""
    if isinstance(model, ColumnTransformer):
        kept = {name: value for name, value in vars(model).items() if name not in ("transformers", "transformers_")}
        return kept, [(name, _plain(part), columns) for name, part, columns in getattr(model, "transformers_", ())]
    if isinstance(model, Pipeline):
        return [(name, _plain(part)) for name, part in model.steps]
    return vars(model) if isinstance(model, BaseEstimator) else model


def test_pipelines():
    y = LABEL == "low"
    for last in (RandomForestClassifier(5, max_depth=6, random_state=0), GradientBoostingClassifier(n_estimators=4, random_state=0)):
        for output in ("default", "pandas"):
            pipe = Pipeline([("prepare", TRANSFORMERS["dense"]()), ("model", clone(last))]).set_output(transform=output)
            check(lambda: clone(pipe).fit(PEOPLE, y).predict_proba(PEOPLE))
            turbosk.uninstall()
            pipe.fit(PEOPLE, y)
            for x in _kinds(PEOPLE).values():
                check(lambda: pipe.predict(x))


def test_inputs_stay():
    turbosk.install()
    before = PEOPLE.copy(deep=True)
    model = TRANSFORMERS["dense"]().fit(PEOPLE, LABEL == "low")
    first = model.transform(PEOPLE)
    kept = first.copy()
    first[:] = 0  # the result is nobody else's
    same(model.transform(PEOPLE), kept)
    pd.testing.assert_frame_equal(PEOPLE, before)
    scaled = StandardScaler().fit(PEOPLE[AMOUNTS]).transform(PEOPLE[AMOUNTS])
    assert scaled.flags.writeable and not np.shares_memory(scaled, PEOPLE[AMOUNTS].to_numpy())


def test_a_changed_column():
    """The codes of a column hold for one call only."""
    turbosk.install()
    frame = PEOPLE[KINDS].copy()
    model = ColumnTransformer([("a", OrdinalEncoder(), KINDS[:2]), ("b", OrdinalEncoder(), KINDS)]).fit(frame)
    model.transform(frame)
    frame.loc[::3, "str"] = "fig"
    found = model.transform(frame)
    turbosk.uninstall()
    same(model.transform(frame), found)


def test_who_does_the_work(shared):  # noqa: F811
    """Frames must not end up with scikit-learn unnoticed: the results are the same."""

    def taken(f):
        shared.clear()
        f()
        return set(shared)

    numbers = PEOPLE[AMOUNTS].fillna(0.5)
    y = LABEL == "low"
    assert "each" in taken(lambda: StandardScaler().fit(numbers).transform(numbers))
    assert "windows" in taken(lambda: SimpleImputer(strategy="median").fit(PEOPLE[AMOUNTS]))
    forest = RandomForestClassifier(5, max_depth=6, random_state=0, n_jobs=3).fit(numbers, y)
    assert taken(lambda: forest.predict_proba(numbers)) == {"predict"}
    assert taken(lambda: forest.predict(numbers)) == {"labels"}
    for encoder in (OrdinalEncoder(), OneHotEncoder(sparse_output=False)):
        assert taken(lambda: clone(encoder).fit(PEOPLE[KINDS]).transform(PEOPLE[KINDS])) >= {"number_objects", "spread"}
    assert "places" in taken(lambda: OneHotEncoder().fit(PEOPLE[KINDS]).transform(PEOPLE[KINDS]))
    found = taken(lambda: TRANSFORMERS["dense"]().fit_transform(PEOPLE, y))
    assert found >= {"number_objects", "spread", "beside", "windows", "each", "bins"}
    if not left_out("quantile", ["quantiles"]):
        assert "quantiles" in found
    if not left_out("target", ["fold_means"]):
        assert "fold_means" in found


# ---- n_jobs ------------------------------------------------------------------------

FORESTS = {
    "forest": RandomForestRegressor(7, max_depth=6, random_state=0),
    "forest labels": RandomForestClassifier(7, max_depth=6, random_state=0),
    "extra trees": ExtraTreesRegressor(7, max_depth=6, random_state=0),
    "extra trees labels": ExtraTreesClassifier(7, max_depth=6, random_state=0),
}
JOBS = {
    "bagging": BaggingRegressor(DecisionTreeRegressor(max_depth=5), 7, max_features=0.7, random_state=0),
    "bagging labels": BaggingClassifier(DecisionTreeClassifier(max_depth=5), 7, random_state=0),
    "bagging others": BaggingRegressor(KNeighborsRegressor(3), 3, max_samples=300, random_state=0),
    "bagging extra": BaggingRegressor(ExtraTreeRegressor(max_depth=5), 10, random_state=0),
    "isolation": IsolationForest(n_estimators=7, random_state=0),
    "near": NearestNeighbors(n_neighbors=3, algorithm="kd_tree"),
    "near labels": KNeighborsClassifier(3, algorithm="kd_tree"),
    "near ball": KNeighborsClassifier(3, algorithm="ball_tree", weights="distance"),
    "near numbers": KNeighborsRegressor(3, algorithm="kd_tree"),
}
WANTED = ("predict", "predict_proba", "score_samples", "kneighbors")


@pytest.mark.parametrize("name", FORESTS)
def test_forests_with_jobs(name):
    """scikit-learn adds the trees up in the order in which its threads finish,
    so that its results differ from call to call. The loops give that of one."""
    x = ESTIMATORS["forest"][1]
    model = clone(FORESTS[name]).fit(x, LABEL if "labels" in name else NUMBER)
    for method in WANTED:
        if hasattr(model, method):
            turbosk.uninstall()
            expected = getattr(model.set_params(n_jobs=None), method)(x)
            for jobs in (2, 3, -1):
                turbosk.uninstall()
                theirs = getattr(model.set_params(n_jobs=jobs), method)(x)
                turbosk.install()
                for table in (x, np.asfortranarray(x)):
                    same(getattr(model, method)(table), expected)
                if theirs.dtype.kind == "f":
                    np.testing.assert_allclose(theirs, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("name", JOBS)
def test_jobs(name):
    x = ESTIMATORS["forest"][1][:, :3 if "near" in name else 9]
    model = clone(JOBS[name]).fit(x, LABEL if "labels" in name or "ball" in name else NUMBER)
    for jobs in (None, 1, 2, 3, 5, 7, 20, -1, -2, 0):
        model.set_params(n_jobs=jobs)
        for method in WANTED:
            if hasattr(model, method):
                check(lambda: getattr(model, method)(x))


def test_jobs_of_a_column_transformer():
    y = LABEL == "low"
    with sklearn.config_context(enable_metadata_routing=False):
        for jobs in (2, -1):
            model = TRANSFORMERS["dense"]().set_params(n_jobs=jobs)
            check(lambda: clone(model).fit_transform(PEOPLE[:3000], y[:3000]))


def test_signatures():
    """What programs ask about a method stays."""
    turbosk.uninstall()
    before = {(c, n): inspect.signature(getattr(c, n)) for c, names in turbosk.METHODS.items() for n in names}
    turbosk.install()
    assert before == {(c, n): inspect.signature(getattr(c, n)) for c, n in before}
