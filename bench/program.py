"""The steps of a program that learns from a data frame of numbers and words,
scikit-learn as it is against turbosk, engines taking turns.
Args: [rows, rows, ...] [rounds]"""
import statistics
import sys
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, QuantileTransformer, StandardScaler, TargetEncoder

import turbosk

SIZES = [int(n) for n in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1_300, 50_000, 200_000]
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 7
TRAINED = 20_000  # rows the trees learn from
NUMBERS, WORDS = ["age", "fare", "family"], ["sex", "port", "title", "deck"]


def table(n):
    rng = np.random.default_rng(0)

    def words(count):
        return np.array([f"kind {i}" for i in range(count)])[np.minimum(rng.geometric(0.4, n) - 1, count - 1)]

    age = rng.normal(30, 14, n).clip(0.1).round(1)
    x = pd.DataFrame({
        "class": rng.integers(1, 4, n),
        "sex": words(2),
        "age": np.where(rng.random(n) < 0.2, np.nan, age),
        "fare": rng.lognormal(3, 1, n).round(2),
        "family": rng.geometric(0.6, n).astype(float),
        "port": words(4),
        "title": words(18),
        "deck": words(9),
    })
    return x, ((x["sex"] == "kind 0") * 1.5 - x["class"] * 0.5 + rng.normal(size=n) > 0).to_numpy().astype(int)


def preparation():
    return ColumnTransformer([
        ("scaled", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMBERS),
        ("ranks", make_pipeline(SimpleImputer(strategy="median"), QuantileTransformer(n_quantiles=100, random_state=0)), NUMBERS),
        ("bins", make_pipeline(SimpleImputer(strategy="median"), KBinsDiscretizer(8, encode="ordinal", quantile_method="averaged_inverted_cdf")), NUMBERS),
        ("codes", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), WORDS),
        ("flags", OneHotEncoder(handle_unknown="ignore", sparse_output=False), WORDS),
        ("rates", TargetEncoder(random_state=0), [*WORDS, "class"]),
    ])


def steps(n):
    x, y = table(n)
    ready = preparation().fit(x, y)
    data = ready.transform(x)
    few, target = data[:TRAINED], y[:TRAINED]
    forest = RandomForestClassifier(100, min_samples_leaf=3, random_state=0).fit(few, target)
    shared = RandomForestClassifier(100, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(few, target)
    boosted = GradientBoostingClassifier(random_state=0).fit(few, target)
    guess = forest.predict(data)

    def whole():
        model = RandomForestClassifier(100, min_samples_leaf=3, max_samples=min(n, TRAINED), random_state=0, n_jobs=-1)
        return make_pipeline(preparation(), model).fit(x, y).predict_proba(x)

    return {
        "ColumnTransformer, fit": lambda: preparation().fit(x, y),
        "ColumnTransformer, transform": lambda: ready.transform(x),
        "RandomForestClassifier, predict": lambda: forest.predict_proba(data),
        "the same with n_jobs=-1": lambda: shared.predict_proba(data),
        "GradientBoostingClassifier, predict": lambda: boosted.predict_proba(data),
        "classification_report": lambda: classification_report(y, guess),
        "Pipeline, fit and predict": whole,
    }


def once(f):
    start = time.perf_counter()
    f()
    return (time.perf_counter() - start) * 1e3


warnings.simplefilter("ignore")
print(f"median of {ROUNDS} rounds   scikit-learn {sklearn.__version__}   {turbosk.threads()} threads")
for n in SIZES:
    print(f"{f'{n:,} rows':38s}{'plain ms':>10s}{'turbo ms':>10s}{'faster':>9s}")
    for name, f in steps(n).items():
        plain, turbo = [], []
        for _ in range(ROUNDS + 1):
            for kind, times in ((turbosk.uninstall, plain), (turbosk.install, turbo)):
                kind()
                times.append(once(f))
        turbosk.uninstall()
        p, t = statistics.median(plain[1:]), statistics.median(turbo[1:])
        print(f"{name:38s}{p:10.2f}{t:10.2f}{p / t:8.2f}x", flush=True)
