"""scikit-learn as it is against turbosk, engines taking turns. Args: [rows] [rounds]"""
import statistics
import sys
import time
import warnings

import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import Binarizer, KBinsDiscretizer, Normalizer, OrdinalEncoder, QuantileTransformer
from sklearn.tree import DecisionTreeRegressor

import turbosk

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
rng = np.random.default_rng(0)
x = rng.normal(size=(N, 20))
holes = x.copy()
holes[::7, ::3] = np.nan
codes = rng.integers(0, 30, (N, 20)).astype(float)
number, few = x[:, 0] * x[:, 1], slice(0, 10_000)

models = {
    "QuantileTransformer": (QuantileTransformer(), x),
    "KBinsDiscretizer": (KBinsDiscretizer(encode="ordinal"), x),
    "OrdinalEncoder": (OrdinalEncoder(), codes),
    "SimpleImputer": (SimpleImputer(), holes),
    "Normalizer": (Normalizer(), x),
    "Binarizer": (Binarizer(), x),
    "DecisionTreeRegressor": (DecisionTreeRegressor(max_depth=12), x),
    "RandomForestRegressor": (RandomForestRegressor(10, max_depth=10), x),
    "GradientBoostingRegressor": (GradientBoostingRegressor(n_estimators=30), x),
    "GaussianNB": (GaussianNB(), x),
}


def once(f):
    start = time.perf_counter()
    f()
    return (time.perf_counter() - start) * 1e3


print(f"N={N:,}   median of {ROUNDS} rounds   scikit-learn {sklearn.__version__}   {turbosk.threads()} threads")
print(f"{'transform or predict':28s}{'plain ms':>10s}{'turbo ms':>10s}{'faster':>9s}")
ratios = []
for name, (model, data) in models.items():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(data[few], number[few] > 0 if sklearn.base.is_classifier(model) else number[few])
    plain, turbo = [], []
    for _ in range(ROUNDS + 1):
        for kind, times in ((turbosk.uninstall, plain), (turbosk.install, turbo)):
            kind()
            f = model.predict if hasattr(model, "predict") else model.transform
            times.append(once(lambda: f(data)))
    p, t = statistics.median(plain[1:]), statistics.median(turbo[1:])
    ratios.append(p / t)
    print(f"{name:28s}{p:10.2f}{t:10.2f}{p / t:8.2f}x")
print(f"{'geometric mean':28s}{statistics.geometric_mean(ratios):28.2f}x")
