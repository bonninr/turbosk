"""Ties, thresholds, small and odd inputs, and arrays that change between two
calls, for the ways through turbosk that do without scikit-learn's code."""
import os
import platform
import subprocess
import sys
import threading
import warnings

import numpy as np
import pytest
from scipy import optimize
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    KBinsDiscretizer,
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
    TargetEncoder,
)

import turbosk
from turbonum import split
from test_parity import _clean, _fitted, check, shared  # noqa: F401

rng = np.random.default_rng(2)
X = rng.normal(size=(40_003, 8))
CODES = rng.integers(0, 20, X.shape).astype(float)


def single(x):
    return np.clip(x, -1e30, 1e30).astype("f4")


def lined_up():
    """Columns that are hard on searches among sorted values and on samples of the rows."""
    n = len(X)
    return np.stack(
        [
            np.round(X[:, 0]),
            np.zeros(n),
            np.arange(n) * 1.0,
            np.arange(n)[::-1] % 97 - 50.0,
            np.where(np.arange(n) < n - 3, 1.0, X[:, 1]),
            np.where(X[:, 2] > 0, 1e300, -1e300),
            X[:, 3] * 5e-324 * 2**40,
            np.repeat(X[:, 4], 2)[:n],
        ],
        axis=1,
    )


@pytest.mark.parametrize("threads", [1, 3, 24])
@pytest.mark.parametrize("kind", ["plain", "lined up", "gaps", "zeros"])
def test_quantiles(threads, kind):
    turbosk.set_threads(threads)
    x = {
        "plain": X,
        "lined up": lined_up(),
        "gaps": np.where(rng.random(X.shape) < 0.01, np.nan, X),
        "zeros": np.where(X > 1, X, np.where(X < -1, 0.0, -0.0)),
    }[kind]
    for model in (
        QuantileTransformer(n_quantiles=2),
        QuantileTransformer(n_quantiles=3, subsample=None),
        QuantileTransformer(n_quantiles=100, subsample=777, random_state=1),
        QuantileTransformer(output_distribution="normal"),
    ):
        check(lambda: _fitted(model, x))
        model.fit(x)
        marks = np.nan_to_num(model.quantiles_)
        around = np.concatenate([marks, np.nextafter(marks, -np.inf), np.nextafter(marks, np.inf), [[-np.inf] * 8, [np.inf] * 8]])
        for part in (x, x[:5], np.resize(around[:-2], X.shape), np.resize(around, X.shape), np.asfortranarray(x), single(x)):
            check(lambda: model.transform(part))
            check(lambda: model.inverse_transform(np.resize(np.linspace(-0.2, 1.2, 1001), part.shape).astype(part.dtype)))
            check(lambda: model.inverse_transform(np.clip(part, 0, 1)))
    for model in (
        RobustScaler(),
        RobustScaler(quantile_range=(0, 100)),
        RobustScaler(quantile_range=(0.01, 99.99)),
        SimpleImputer(strategy="median"),
        KBinsDiscretizer(3, encode="ordinal"),
        KBinsDiscretizer(60, encode="ordinal", quantile_method="linear", subsample=None),
        KBinsDiscretizer(4, encode="ordinal", strategy="uniform", subsample=None),
    ):
        for part in (x, single(x), x[:999], x[:1000], np.resize(x, (300_007, 2))):
            check(lambda: _fitted(model, part))


@pytest.mark.parametrize("threads", [1, 24])
def test_scalers(threads):
    turbosk.set_threads(threads)
    for columns in (1, 2, 3, 7, 8, 9, 16, 17, 31, 64, 129, 500):
        for kind in ("f8", "f4"):
            x = np.resize(X, (300_000 // columns + 1, columns)).astype(kind)
            for model in (StandardScaler(), MinMaxScaler(), MaxAbsScaler(), RobustScaler(), Normalizer()):
                model.fit(x[:50])
                check(lambda: model.transform(x))
                check(lambda: model.transform(x[:3]))


@pytest.mark.parametrize("threads", [1, 24])
def test_bayes_labels(threads):
    turbosk.set_threads(threads)
    kinds = np.digitize(X[:, 0], [-1, 0, 1])
    for y in (kinds, kinds * 1.0, kinds.astype("i4"), kinds > 1, np.array(["a", "b", "cc", "d"])[kinds]):
        model = GaussianNB().fit(X[:900], y[:900])
        for x in (X, X[:7], X.astype("f4"), np.resize(X[:2], X.shape), np.where(X > 3, np.nan, X), X * 1e200):
            check(lambda: model.predict(x))
    even = GaussianNB().fit(np.array([[-1.0], [1.0], [-1.0], [1.0]]), [0, 0, 1, 1])  # every row is a tie
    check(lambda: even.predict(X[:, :1]))


@pytest.mark.parametrize("threads", [1, 24])
def test_neighbours(threads):
    turbosk.set_threads(threads)
    known, query = X[:3000, :3], X[3000:8000, :3]
    grid, twice = np.round(known * 2), np.concatenate([known[:900], known[:900], known[:900]])
    y = np.digitize(X[:3000, 4], [-0.5, 0.5])
    for points in (known, grid, twice, known[:40], np.zeros((200, 3)), known[:, :1]):
        q, own = query[:, : points.shape[1]], y[: len(points)]
        for k in (1, 2, 5, 40):
            for model in (
                KNeighborsClassifier(k, algorithm="kd_tree"),
                KNeighborsClassifier(k, algorithm="kd_tree", leaf_size=3, weights="distance"),
                KNeighborsRegressor(k, algorithm="kd_tree"),
                NearestNeighbors(n_neighbors=k, algorithm="kd_tree", leaf_size=1),
            ):
                model.fit(points, own)
                for x in (q, np.round(q * 2), points[rng.integers(0, len(points), 2500)], q.astype("f4")):
                    if hasattr(model, "predict"):
                        check(lambda: model.predict(x))
                    check(lambda: model.kneighbors(x))
                    check(lambda: model.kneighbors(x, 3, return_distance=False))
    for model in (
        KNeighborsClassifier(65, algorithm="kd_tree"),
        KNeighborsClassifier(4, algorithm="kd_tree", p=1),
        KNeighborsClassifier(4, algorithm="kd_tree", metric="minkowski", p=3),
    ):
        check(lambda: model.fit(known, y).predict(query))
    names, pairs = np.array(["x", "y", "zz"])[y], np.stack([y, y > 0], axis=1)
    for labels in (names, y * 1.0, y > 0, pairs):
        check(lambda: KNeighborsClassifier(6, algorithm="kd_tree").fit(known, labels).predict(query))
    lost = query.copy()
    lost[77, 1] = np.nan
    check(lambda: KNeighborsClassifier(algorithm="kd_tree").fit(known, y).predict(lost))
    check(lambda: KNeighborsClassifier(algorithm="kd_tree").fit(known, y).predict(query * 1e200))


@pytest.mark.parametrize("threads", [1, 3, 24])
def test_areas(threads):
    turbosk.set_threads(threads)
    n = 50_000
    truth, scores = rng.integers(0, 4, n), rng.random((n, 4))
    odd = scores.copy()
    odd[5, 2] = np.inf
    for s in (
        scores,
        np.round(scores, 1),
        np.where(scores > 0.5, 0.0, -0.0),
        scores - 0.5,
        np.sort(scores, axis=0),
        np.asfortranarray(scores),
        scores.astype("f4"),
        scores**40,
        odd,
    ):
        for average in ("macro", "weighted", None):
            check(lambda: roc_auc_score(np.eye(4, dtype=int)[truth], s, average=average))
            check(lambda: roc_auc_score(np.eye(4, dtype="i4")[truth], s, average=average))
            check(lambda: roc_auc_score(truth, s / s.sum(axis=1, keepdims=True), multi_class="ovr", average=average))
        for y in (truth > 1, (truth > 1) * 1, np.where(truth > 2, "yes", "no"), truth * 0, (truth > 1) * 2 - 1):
            check(lambda: roc_auc_score(y, s[:, 0]))
            check(lambda: roc_auc_score(y, s[:, 1], max_fpr=0.3))
            check(lambda: roc_auc_score(y, s[:, 1], sample_weight=scores[:, 2]))
    check(lambda: roc_auc_score(np.eye(4, dtype=int)[truth][:, :1], scores[:, :1]))
    check(lambda: roc_auc_score(truth[:9] > 1, scores[:9, 0]))


@pytest.mark.parametrize("threads", [1, 24])
def test_target_folds(threads):
    turbosk.set_threads(threads)
    number, few = X[:, 0] * X[:, 1], CODES.copy()
    few[:, 3] = np.where(np.arange(len(few)) < 5, np.arange(len(few)) + 100, few[:, 3])  # rare ones: missing in some folds
    few[::13, 5] = np.nan
    models = [
        TargetEncoder(smooth=smooth, cv=cv)
        for smooth, cv in (
            ("auto", 2),
            ("auto", 5),
            (0.0, 8),
            (7.3, 9),
            (2, KFold(4)),
            ("auto", KFold(3, shuffle=True, random_state=1)),
            ("auto", StratifiedKFold(3, shuffle=True, random_state=1)),
        )
    ]
    models.append(TargetEncoder(categories=[np.arange(10.0)] * 8))  # the others are unknown
    models.append(TargetEncoder(target_type="continuous"))
    for model in models:
        for y in (number, (number > 0) * 1, number > 0, np.where(number > 0, "b", "a"), number.astype("f4"), np.round(number), number * 0 - 0.0):
            if isinstance(model.cv, StratifiedKFold) and y.dtype.kind == "f":
                continue
            check(lambda: _fitted(model, few, y, method="fit_transform"))
    check(lambda: _fitted(TargetEncoder(), few, np.digitize(number, [-1, 0, 1]), method="fit_transform"))
    check(lambda: _fitted(TargetEncoder(), few, np.where(number > 3, np.nan, number), method="fit_transform"))
    check(lambda: _fitted(TargetEncoder(), few, number[:-1], method="fit_transform"))
    check(lambda: _fitted(TargetEncoder(cv=1), few, number, method="fit_transform"))


def test_categories_as_they_are():
    gaps = np.where(CODES == 3, np.nan, CODES)
    for model in (
        OneHotEncoder(),
        OneHotEncoder(dtype="f4"),
        OneHotEncoder(max_categories=6),
        OneHotEncoder(categories=[np.arange(25.0)] * 8),
        OneHotEncoder(categories=[np.arange(12.0)] * 8, handle_unknown="ignore"),
        OrdinalEncoder(encoded_missing_value=-5),
        OrdinalEncoder(dtype="i8", encoded_missing_value=-5),
        OrdinalEncoder(max_categories=6),
        OrdinalEncoder(categories=[np.arange(12.0)] * 8, handle_unknown="use_encoded_value", unknown_value=np.nan),
        SimpleImputer(strategy="most_frequent"),
        SimpleImputer(strategy="most_frequent", missing_values=0.0),
        SimpleImputer(strategy="most_frequent", keep_empty_features=True),
    ):
        for x in (CODES, gaps, np.where(np.arange(8) == 2, np.nan, CODES), CODES.astype("i4"), CODES * -1.0, np.asfortranarray(gaps)):
            check(lambda: _fitted(model, x))
            check(lambda: clone(model).fit(x[:500]).transform(x))


@pytest.mark.parametrize("rows", [150, 2000, 30_000])
def test_powers(rows):
    x = X[:rows] * [1, 1e-9, 1e4, 1, 1, 1, 1, 1]
    x[:, 3], x[:, 4], x[:, 5] = np.abs(x[:, 3]), -np.abs(x[:, 4]) - 0.1, 7.5
    x[:, 6], x[:, 7] = np.round(x[:, 6]), np.exp(3 * x[:, 7]) - 0.2
    for data in (x, np.asfortranarray(x), x.astype("f4"), np.where(x > 2, np.nan, x), x * 1e300):
        for model in (PowerTransformer(), PowerTransformer(standardize=False)):
            check(lambda: _fitted(model, data))
            check(lambda: _fitted(model, data, method="fit_transform"))


def test_searches_of_others():
    for f in (np.cos, lambda v: (v - 2) ** 2, lambda v: float("nan")):
        check(lambda: optimize.fminbound(f, 0, 9, xtol=1e-9))
        check(lambda: optimize.fminbound(lambda v, w: f(v) + w, 0, 9, (1,), 1e-3, 9, True, 0))


def test_nothing_is_remembered():
    """Every call reads its arrays and the fitted numbers anew."""
    y = np.digitize(X[:, 0], [-0.5, 0.5])
    number = X[:, 0] * X[:, 1]

    def scaler():
        x, model = X.copy(), StandardScaler().fit(X)
        first = model.transform(x)
        x *= 2
        model.mean_[1] = 5.0
        return first, model.transform(x)

    def encoders():
        x, found = CODES.copy(), []
        for model in (OneHotEncoder(), OrdinalEncoder(), TargetEncoder()):
            model.fit(x, number)
            found.append(model.transform(x))
            x[:, 0] = x[::-1, 0]
            model.categories_[2][-1] = 1000.0
            found.append(model.transform(np.where(x == 19, 1000.0 if model.categories_[2][-1] in x[:, 2] else x, x)))
            if hasattr(model, "encodings_"):
                model.encodings_[0][3] = -1.0
                found.append(model.transform(x[:, :]) if 19 not in x[:, 2] else None)
        return found

    def models():
        found = []
        for model in (GaussianNB(), KNeighborsClassifier(algorithm="kd_tree"), QuantileTransformer(n_quantiles=30, random_state=0), RobustScaler()):
            x, target = X[:20_000].copy(), y[:20_000].copy()
            model.fit(x, target)
            f = model.predict if hasattr(model, "predict") else model.transform
            found.append(f(x))
            x[:, 1] = 0.25
            for name in ("theta_", "quantiles_", "center_"):
                if hasattr(model, name):
                    getattr(model, name)[0] = -9.0
            found.append(f(x))
        return found

    def fits():
        x, found = X.copy(), []
        for model in (RobustScaler(), KBinsDiscretizer(4), PowerTransformer(), OrdinalEncoder()):
            x[:] = np.round(X, 1)
            found.append(vars(clone(model).fit(x)))
            x[:, 0] = np.round(x[:, 0])
            found.append(vars(clone(model).fit(x)))
        return found

    def metrics():
        a, b, found = y.copy(), y[::-1].copy(), []
        for _ in range(3):
            found += [classification_report(a, b), confusion_matrix(a, b), accuracy_score(a, b), f1_score(a, b, average=None)]
            a[:9000] = b[:9000]
            b[-20_000:] = 1
        scores = np.abs(X[:, :3]) / np.abs(X[:, :3]).sum(axis=1, keepdims=True)
        found.append(roc_auc_score(a, scores, multi_class="ovr"))
        scores[:] = scores[::-1]
        found.append(roc_auc_score(a, scores, multi_class="ovr"))
        return found

    for f in (scaler, encoders, models, fits, metrics):
        check(f)


def test_results_are_new():
    """What a call returns stays as it is when others follow."""
    turbosk.install()
    trees = RandomForestRegressor(3, max_depth=4, random_state=0).fit(X[:500], X[:500, 0])
    for f in (
        StandardScaler().fit(X).transform,
        OneHotEncoder(handle_unknown="ignore").fit(X[:20]).transform,
        QuantileTransformer(n_quantiles=9).fit(X).transform,
        KBinsDiscretizer(4, encode="ordinal").fit(X).transform,
        trees.predict,
    ):
        first = f(X)
        data = first.data if hasattr(first, "indptr") else first
        held = np.array(data)
        again = f(X[::-1].copy())
        stayed = np.array_equal(data, held)
        assert stayed and not np.shares_memory(data, again.data if hasattr(again, "indptr") else again)


@pytest.mark.parametrize("threads", [1, 2, 24])
def test_forests_of_all_sizes(threads):
    turbosk.set_threads(threads)
    y = X[:, 0] * X[:, 1]
    for model in (RandomForestRegressor(9, random_state=0), ExtraTreesClassifier(6, max_depth=3, random_state=0), AdaBoostRegressor(n_estimators=8, random_state=0)):
        model.fit(X[:700], np.digitize(y[:700], [0]) if hasattr(model, "predict_proba") else y[:700])
        for rows in (1, 2, 63, 64, 65, 127, 128, 129, 1000, 40_003):
            check(lambda: model.predict(X[:rows]))


def _python(code, **changed):
    environment = {**os.environ, "TURBOSK_SIMD": "", "TURBOSK_BASELINE": "", **changed}
    done = subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


def test_instructions():
    """The set that nobody has tried yet is not in use unless asked for."""
    code = "import turbosk._core as c; print(c.simd())"
    usual = _python(code)
    assert usual[0] in ("avx2", "sse4", "baseline")
    assert _python(code, TURBOSK_SIMD="sse4") == ["baseline" if usual == ["baseline"] else "sse4"]
    assert _python(code, TURBOSK_SIMD="unheard of") == usual
    assert _python(code, TURBOSK_SIMD="baseline") == _python(code, TURBOSK_BASELINE="1") == ["baseline"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
def test_fork():
    code = """
import os, warnings
import numpy as np, turbosk
from sklearn.preprocessing import StandardScaler
warnings.simplefilter("ignore")
turbosk.install(); turbosk.set_threads(8)
x = np.random.default_rng(0).normal(size=(50_000, 9)); model = StandardScaler().fit(x); wanted = model.transform(x)
child = os.fork()
if not child:
    os._exit(0 if np.array_equal(model.transform(x), wanted) else 1)
print(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), int(np.array_equal(model.transform(x), wanted)))
"""
    assert _python(code) == ["0", "1"]


FEW_THREADS = """
import os, sys, threading, warnings
import numpy as np, pandas as pd, turbosk
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import *
warnings.simplefilter("ignore")
turbosk.set_threads(8)
r = np.random.default_rng(0)
x = r.normal(size=(40_000, 12)); y = (x[:, 0] > x[:, 1]).astype(int); some = slice(0, 500)
frame = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": r.choice(["x", "y", "z"], len(x)), "d": r.integers(0, 9, len(x))})
parts = make_column_transformer((make_pipeline(StandardScaler(), KBinsDiscretizer(5, encode="ordinal", quantile_method="averaged_inverted_cdf")), ["a", "b"]), (OneHotEncoder(sparse_output=False), ["c", "d"]), (TargetEncoder(cv=3), ["c", "d"]))
forest, trees = RandomForestClassifier(9, random_state=0).fit(x[some], y[some]), GradientBoostingRegressor(n_estimators=9).fit(x[some], x[some, 0])
near = KNeighborsClassifier(3, algorithm="ball_tree").fit(x[some, :3], y[some])

def results():
    before = x.tobytes(), frame.to_csv()
    fits = [QuantileTransformer(n_quantiles=50, random_state=0), RobustScaler(), PowerTransformer(), Normalizer("l1"), SplineTransformer(), PolynomialFeatures(2), KBinsDiscretizer(4, encode="onehot-dense")]
    found = [f.fit(x).transform(x) for f in fits] + [np.asarray(m.predict_proba(x)) if hasattr(m, "predict_proba") else m.predict(x) for m in (forest, trees)]
    np.random.seed(0)
    found += [near.predict(x[:, :3]), parts.fit_transform(frame, y), parts.transform(frame), np.array(classification_report(y, forest.predict(x)))]
    assert before == (x.tobytes(), frame.to_csv())
    return [np.asarray(f).tobytes() for f in found]

wanted = results()
turbosk.install()
if sys.argv[1] == "fork":
    alike = results() == wanted
    child = os.fork()
    if not child:
        try:
            alike = results() == wanted
        finally:
            os._exit(not alike)
    alike = alike and not os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
else:
    try:
        threading.Thread(target=int).start()
        sys.exit(77)
    except RuntimeError:
        pass
    alike = results() == wanted
sys.exit(not alike)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="other systems have no such limits")
@pytest.mark.parametrize("way", ["fork", "none"])
def test_without_threads(way):
    """In a process made by fork, and where the system gives no threads at all:
    none has room for a stack of 2^47 bytes."""
    import resource

    if way == "none" and sys.platform == "darwin":
        pytest.skip("macOS refuses such a limit")

    def limit():
        if way == "none":
            resource.setrlimit(resource.RLIMIT_STACK, (1 << 47, resource.getrlimit(resource.RLIMIT_STACK)[1]))

    alone = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    done = subprocess.run([sys.executable, "-c", FEW_THREADS, way], env={**os.environ, **alone}, preexec_fn=limit, capture_output=True, text=True, timeout=240)
    if done.returncode == 77:
        pytest.skip("this system gives threads all the same")
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.parametrize("given", [0, 1, 3])
def test_with_few_threads(given, monkeypatch):
    """A system may refuse a new thread at any point: the results stay the same."""
    start, left = threading.Thread.start, [given]

    def refuse(self):
        if not left[0]:
            raise RuntimeError("can't start new thread")
        left[0] -= 1
        start(self)

    turbosk.set_threads(8)
    monkeypatch.setattr(threading.Thread, "start", refuse)
    monkeypatch.setattr(split, "_threads", split._Threads())
    model = make_pipeline(Normalizer("max"), SplineTransformer(order="F"), RobustScaler(copy=True))
    check(lambda: model.fit(X[:9000]).transform(X[:9000]))
    check(lambda: PowerTransformer().fit_transform(X[:9000]))
    check(lambda: KNeighborsClassifier(3, algorithm="ball_tree").fit(X[:500, :2], X[:500, 3] > 0).predict(X[:9000, :2]))
    check(lambda: OneHotEncoder(sparse_output=False).fit_transform(X[:40_000, :3].round()))


@pytest.mark.parametrize("kind, method", [(GradientBoostingRegressor, "predict"), *((GradientBoostingClassifier, m) for m in ("predict", "predict_proba", "decision_function"))])
def test_first_calls_are_small(kind, method, monkeypatch):
    """A comparison of the rounding takes longer than a few small calls: until
    it pays, scikit-learn does the work. Its own calls count once."""
    y, alike = X[:500, 0] * X[:500, 1], turbosk._rounding.rounds_alike("boosting")
    model, asked = kind(n_estimators=10, random_state=0).fit(X[:500], y if kind is GradientBoostingRegressor else y > 0), []
    monkeypatch.setattr(turbosk._rounding, "LEAST", {"boosting": 10 * 2500})
    monkeypatch.setattr(turbosk._rounding, "_asked", {"boosting": 0})
    monkeypatch.setattr(turbosk._kernels, "rounds_alike", lambda name: asked.append(name) or alike)
    for calls in (0, 0, 1, 2):
        check(lambda: getattr(model, method)(X[:1000]))
        assert len(asked) == calls if alike else bool(asked) == bool(calls)  # else scikit-learn asks within its own code too


def test_filters_of_warnings():
    """Threads that run scikit-learn's own Parallel leave the filters of the others alone."""
    model = KNeighborsClassifier(3, algorithm="ball_tree").fit(X[:500, :2], X[:500, 3] > 0)
    forest = RandomForestRegressor(3, max_depth=3, random_state=0).fit(X[:500], X[:500, :2])
    turbosk.set_threads(24)
    for _ in range(20):
        check(lambda: model.predict(X[:3000, :2]))
        check(lambda: forest.predict(X[:20_000]))


MOMENTS = (StandardScaler(), StandardScaler(with_std=False), SimpleImputer(), SimpleImputer(keep_empty_features=True))


@pytest.mark.parametrize("threads", [1, 24])
@pytest.mark.parametrize("model", MOMENTS, ids=str)
def test_moments(model, threads):
    turbosk.set_threads(threads)

    def fitted(x, **weights):
        check(lambda: vars(clone(model).fit(x, **weights)))

    for columns in (1, 2, 3, 4, 5, 8, 21, 300):
        for scale in (1, 1e-160, 1e160, 1e300):
            x = np.resize(X, (240_000 // columns, columns)) * scale + (scale == 1)
            x[:, 0] = 0.1
            for part in (x, x[:2], x[:1], x[:100], np.asfortranarray(x), x[::2], np.round(x), single(x)):
                fitted(part)
            if type(model) is StandardScaler:
                fitted(x, sample_weight=np.arange(len(x)) % 3)
                check(lambda: vars(clone(model).partial_fit(x).partial_fit(x[:99])))
    x = x[:, :7] / 1e300
    fitted(np.ascontiguousarray(np.where(np.abs(x) > 1, np.nan, x)))
    for odd in (np.nan, -np.inf):
        wide = np.resize(X, (20_000, 9))
        wide[7, 1] = odd
        fitted(wide)
        wide[:, 1] = odd
        fitted(wide)
    fitted(np.where(X > 0, 0.0, -0.0))
    fitted(np.full((20_000, 9), -0.0))


def test_text():
    names = np.array(["pear", "fig", "a longer one", "", "kiwi", "\u00e9t\u00e9"])[rng.integers(0, 6, (20_001, 4))]
    y = X[: len(names), 0]
    for x in (names, np.asfortranarray(names), names[:, ::-1], names[::2], names.astype("U40"), names[:, :1], names.astype(">U12")):
        for model in (
            OrdinalEncoder(),
            OrdinalEncoder(dtype="i4", handle_unknown="use_encoded_value", unknown_value=-1),
            OrdinalEncoder(max_categories=3),
            OneHotEncoder(handle_unknown="ignore", drop="first"),
            OneHotEncoder(sparse_output=False),
            OneHotEncoder(categories=[["", "a longer one", "fig", "kiwi", "pear", "\u00e9t\u00e9"]] * x.shape[1]),
            TargetEncoder(),
        ):
            check(lambda: _fitted(model, x, y[: len(x)], method="fit_transform"))
            check(lambda: clone(model).fit(x, y[: len(x)]).transform(np.where(x == "fig", "new", x)))
            check(lambda: clone(model).fit(x, y[: len(x)]).transform(x[:, :1]))


def test_threads_by_work(monkeypatch):
    """Threads that would only wait for each other are not asked."""
    monkeypatch.undo()
    turbosk.set_threads(8)
    asked, original = [], split.pieces

    def pieces(job, ranges):
        asked.append(len(ranges))
        return original(job, ranges)

    monkeypatch.setattr(split, "pieces", pieces)
    clipped = MinMaxScaler(clip=True).fit(X[:, :8])
    dropped = OneHotEncoder(drop="first").fit(np.round(X[:, :8]))
    turbosk.install()
    for model, items, wanted in (
        (clipped, 1 << 16, []),
        (clipped, 1 << 17, [2]),
        (clipped, 1 << 19, [5]),
        (clipped, 1 << 21, [8]),
        (dropped, 1 << 20, []),
        (dropped, 1 << 21, [8]),
    ):
        x = np.resize(X[:, :8] if model is clipped else np.round(X[:, :8]), (items // 8, 8))
        asked.clear()
        model.transform(x)
        assert [n for n in asked if n > 1][:1] == wanted, (model, items)  # then those that join the results


SMALL = (
    OrdinalEncoder(),
    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-5, encoded_missing_value=-2),
    OrdinalEncoder(dtype="i4"),
    OneHotEncoder(),
    OneHotEncoder(handle_unknown="ignore"),
    OneHotEncoder(drop="if_binary"),
    TargetEncoder(),
    KBinsDiscretizer(4, encode="ordinal", strategy="uniform"),
    KBinsDiscretizer(4, strategy="uniform", subsample=1500, random_state=0),
    KBinsDiscretizer(4, quantile_method="linear"),
    RobustScaler(with_scaling=False),
    RobustScaler(with_centering=False, quantile_range=(50, 90)),
    RobustScaler(quantile_range=(0, 100)),
    SimpleImputer(),
    SimpleImputer(strategy="median"),
    SimpleImputer(strategy="most_frequent"),
    QuantileTransformer(n_quantiles=40, random_state=0),
)


@pytest.mark.parametrize("model", SMALL, ids=str)
def test_small(model):
    """Tables from one row on, where a loop has little to win."""
    for rows in (1, 2, 40, 300, 1100, 3300, 9000):
        x, y = X[:rows, :5], X[:rows, 5]
        for own in (np.round(3 * x), x, np.where(x > 1.5, np.nan, x), np.round(x) + 0.0, single(x)):
            if type(model) in (OrdinalEncoder, OneHotEncoder, TargetEncoder) and len(np.unique(own)) > 40:
                own = np.round(own * 9)
            check(lambda: _fitted(model, own, y))
            for new in (own[: 1 + rows // 3], np.where(own == own[0, 0], 77, own), own.astype("f4")):
                check(lambda: clone(model).fit(own, y).transform(new))


@pytest.mark.parametrize("name", turbosk._rounding.CHECKS)
def test_rounding(name):
    """No library for x86-64 makes one operation of a product and a sum."""
    turbosk.install()
    ours, theirs = turbosk._rounding.CHECKS[name](np.random.default_rng(3))
    assert [a.shape for a in ours] == [b.shape for b in theirs]
    if platform.machine() in ("x86_64", "AMD64"):
        assert turbosk._rounding.rounds_alike(name)


@pytest.fixture
def other_rounding(monkeypatch):
    """Libraries that differ from the loops in the last bit."""
    ask = turbosk._rounding.rounds_alike
    for name, compare in list(turbosk._rounding.CHECKS.items()):

        def apart(rng, compare=compare):
            ours, theirs = compare(rng)
            return [np.nextafter(ours[0], 9.0), *ours[1:]], theirs

        monkeypatch.setitem(turbosk._rounding.CHECKS, name, apart)
    ask.cache_clear()
    yield ask
    ask.cache_clear()


def test_other_rounding(other_rounding, shared):  # noqa: F811
    assert not any(map(other_rounding, turbosk._rounding.CHECKS))
    y = X[:, 5]
    shared.clear()
    for model in (
        QuantileTransformer(n_quantiles=50, random_state=0).fit(X),
        SplineTransformer().fit(X[:500]),
        GradientBoostingRegressor(n_estimators=4, random_state=0).fit(X[:500], y[:500]),
        GradientBoostingClassifier(n_estimators=4, random_state=0).fit(X[:500], y[:500] > 0),
        KNeighborsClassifier(algorithm="kd_tree").fit(X[:500, :3], y[:500] > 0),
        KNeighborsRegressor(algorithm="kd_tree").fit(X[:500, :3], y[:500]),
    ):
        x = X[:, : model.n_features_in_]
        for method in ("transform", "inverse_transform", "predict", "predict_proba", "kneighbors"):
            if hasattr(model, method) and not (method == "inverse_transform" and type(model) is SplineTransformer):
                check(lambda: getattr(model, method)(x))
    for model in (TargetEncoder(), TargetEncoder(smooth=3.0), TargetEncoder(cv=3, target_type="multiclass")):
        target = CODES[:, 0] % 3 if model.target_type == "multiclass" else y
        check(lambda: _fitted(model, CODES, target))
        check(lambda: _fitted(model, CODES, target, method="fit_transform"))
    assert not {"quantiles", "splines", "nearest", "predict", "labels", "target_means", "fold_means"} & set(shared)


@pytest.mark.parametrize("threads", [1, 24])
def test_dense_one_hot(threads):
    turbosk.set_threads(threads)
    for n in (1, 130, len(X)):
        for x in (CODES[:n], np.asfortranarray(CODES[:n].astype(int)), CODES[:n, :1], CODES[:n].astype("f4")):
            for unknown in ("ignore", "error", "infrequent_if_exist", "warn"):
                for fitted in (CODES.astype(x.dtype)[:, : x.shape[1]], CODES.astype(x.dtype)[CODES[:, 0] < 9, : x.shape[1]]):
                    for more in ({}, {"dtype": np.float32}, {"drop": "first"}):
                        model = OneHotEncoder(sparse_output=False, handle_unknown=unknown, **more).fit(fitted)
                        check(lambda: model.transform(x))
        for bins in (2, 40):
            model = KBinsDiscretizer(bins, encode="onehot-dense", strategy="uniform").fit(X)
            check(lambda: model.transform(X[:n]))
            check(lambda: model.transform(X[:n].astype("f4")))
    assert not np.shares_memory(model.transform(X), model.transform(X))


def test_reports():
    """The averages of a report share one count, which is for these labels only."""
    y, z = CODES[:, 0], np.where(X[:, 0] > 0, CODES[:, 0], CODES[:, 1])
    for n in (1, 2, 30, 45, 3000, len(y)):
        for a, b in ((y, z), (y.astype(int), z.astype(int)), (y > 5, z > 5), ((y > 5).astype(int), z > 5), (y.astype(np.uint8), z.astype(np.int32)), (y > 99, y < 99)):
            for more in ({}, {"labels": [0, 1]}, {"labels": [3, 1, 0], "zero_division": 0}, {"labels": range(25), "zero_division": 1}):
                check(lambda: np.array(classification_report(a[:n], b[:n], **more)))
                check(lambda: f1_score(a[:n], b[:n], average="macro", **more))
    check(lambda: np.array(classification_report(y.astype(str), z.astype(str))))
    a, b = y.astype(int), z.astype(int)
    assert classification_report(a, b) != classification_report(a, b[::-1]) != classification_report(b, a)


def test_repeated_warnings():
    """As many as without turbosk, also where each step of a report has one."""
    y = np.arange(40)
    for a, b in ((y, y[::-1]), (y % 25, y % 24), (y % 3, y % 2)):
        counts = []
        for on in (False, True):
            turbosk.install() if on else turbosk.uninstall()
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                classification_report(a, b)
            counts.append([str(w.message) for w in seen])
        assert counts[0] == counts[1]


def test_parameters_are_known():
    """The names of the parameters of a class, also for one made later or changed."""

    class Own(StandardScaler):
        def __init__(self, one=1, *, two=2):
            self.one, self.two = one, two

    def names():
        return Own._get_param_names(), StandardScaler._get_param_names(), str(clone(Own(two=3)))

    turbosk.uninstall()
    wanted = names()
    turbosk.install()
    assert names() == names() == wanted
    StandardScaler._get_param_names().clear()
    assert names() == wanted
    Own.__init__ = lambda self, three=3: setattr(self, "three", three)
    assert Own._get_param_names() == ["three"]
    turbosk.uninstall()
    assert "_get_param_names" not in vars(StandardScaler) and Own._get_param_names() == ["three"]
