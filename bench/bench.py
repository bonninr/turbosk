"""scikit-learn as it is against turbosk, engines taking turns.
Args: [rows] [rounds] [group: transform, predict, fit or other]"""
import statistics
import sys
import time
import warnings

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    ExtraTreesClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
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
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

import turbosk

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
GROUPS = sys.argv[3:] or ["transform", "predict", "fit", "other"]
rng = np.random.default_rng(0)
x = rng.normal(size=(N, 20))
holes = x.copy()
holes[::7, ::3] = np.nan
codes = rng.integers(0, 30, (N, 20)).astype(float)
number, few = x[:, 0] * x[:, 1], slice(0, 10_000)

CALLS = {
    "transform": {
        "QuantileTransformer": (QuantileTransformer(), x),
        "KBinsDiscretizer": (KBinsDiscretizer(encode="ordinal"), x),
        "KBinsDiscretizer, one-hot": (KBinsDiscretizer(), x),
        "OrdinalEncoder": (OrdinalEncoder(), codes),
        "OneHotEncoder": (OneHotEncoder(), codes),
        "OneHotEncoder, dense": (OneHotEncoder(sparse_output=False), codes[:, :5]),
        "TargetEncoder": (TargetEncoder(), codes),
        "PowerTransformer": (PowerTransformer(), x),
        "SplineTransformer": (SplineTransformer(), x[:, :5]),
        "PolynomialFeatures": (PolynomialFeatures(), x[:, :8]),
        "SimpleImputer": (SimpleImputer(), holes),
        "StandardScaler": (StandardScaler(), x),
        "MinMaxScaler": (MinMaxScaler(), x),
        "MaxAbsScaler": (MaxAbsScaler(), x),
        "RobustScaler": (RobustScaler(), x),
        "Normalizer": (Normalizer(), x),
        "Binarizer": (Binarizer(), x),
    },
    "predict": {
        "DecisionTreeRegressor": (DecisionTreeRegressor(max_depth=12), x),
        "ExtraTreeRegressor": (ExtraTreeRegressor(max_depth=12), x),
        "RandomForestRegressor": (RandomForestRegressor(10, max_depth=10), x),
        "RandomForestClassifier": (RandomForestClassifier(10, max_depth=10), x),
        "ExtraTreesClassifier": (ExtraTreesClassifier(10, max_depth=10), x),
        "BaggingRegressor": (BaggingRegressor(DecisionTreeRegressor(max_depth=10)), x),
        "AdaBoostRegressor": (AdaBoostRegressor(n_estimators=10), x),
        "GradientBoostingRegressor": (GradientBoostingRegressor(n_estimators=30), x),
        "IsolationForest": (IsolationForest(n_estimators=10), x),
        "GaussianNB": (GaussianNB(), x),
        "KNeighborsClassifier, tree": (KNeighborsClassifier(algorithm="kd_tree"), x[: N // 5, :4]),
    },
}
FITS = {
    "RobustScaler": (RobustScaler(), x),
    "QuantileTransformer": (QuantileTransformer(), x),
    "KBinsDiscretizer": (KBinsDiscretizer(), x),
    "PowerTransformer": (PowerTransformer(), x[: N // 5]),
    "SimpleImputer, median": (SimpleImputer(strategy="median"), holes[: N // 2]),
    "SimpleImputer, most frequent": (SimpleImputer(strategy="most_frequent"), codes),
    "OrdinalEncoder": (OrdinalEncoder(), codes),
    "OneHotEncoder": (OneHotEncoder(), codes),
    "TargetEncoder": (TargetEncoder(), codes),
}


def others():
    label = rng.integers(0, 5, 5 * N)
    guess = np.where(rng.random(5 * N) < 0.3, rng.integers(0, 5, 5 * N), label)
    chance = rng.random((N, 5))
    chance /= chance.sum(axis=1, keepdims=True)
    letters = np.array(list("abcdefghijklmnopqrstuvwxyz"))
    words = np.array(["".join(rng.choice(letters, rng.integers(2, 10))) for _ in range(20_000)])
    often = 1 / np.arange(1, len(words) + 1)
    texts = [" ".join(rng.choice(words, 100, p=often / often.sum())) for _ in range(1500)]
    names = words[:50][rng.integers(0, 50, (N, 2))]
    objects = names.astype(object)
    encoder, labels = OrdinalEncoder().fit(names), LabelEncoder().fit(label)
    return {
        "TargetEncoder, fit_transform": lambda: TargetEncoder().fit_transform(codes, number),
        "OrdinalEncoder, strings": lambda: encoder.transform(names),
        "OrdinalEncoder, objects": lambda: encoder.transform(objects),
        "LabelEncoder, transform": lambda: labels.transform(guess),
        "CountVectorizer, words": lambda: CountVectorizer().fit_transform(texts),
        "CountVectorizer, pairs": lambda: CountVectorizer(ngram_range=(1, 2)).fit_transform(texts),
        "classification_report": lambda: classification_report(label, guess),
        "roc_auc_score, 5 classes": lambda: roc_auc_score(label[:N], chance, multi_class="ovr"),
    }


def calls(group):
    if group == "fit":
        return {name: (lambda model=model, data=data: clone(model).fit(data, number[: len(data)])) for name, (model, data) in FITS.items()}
    if group == "other":
        return others()
    found = {}
    for name, (model, data) in CALLS[group].items():
        target = number[few] > 0 if sklearn.base.is_classifier(model) else number[few]
        method = "score_samples" if name == "IsolationForest" else group
        found[name] = lambda f=getattr(model.fit(data[few], target), method), data=data: f(data)
    return found


def once(f):
    start = time.perf_counter()
    f()
    return (time.perf_counter() - start) * 1e3


print(f"N={N:,}   median of {ROUNDS} rounds   scikit-learn {sklearn.__version__}   {turbosk.threads()} threads")
ratios = []
for group in GROUPS:
    print(f"{group:32s}{'plain ms':>10s}{'turbo ms':>10s}{'faster':>9s}")
    for name, f in calls(group).items():
        plain, turbo = [], []
        for _ in range(ROUNDS + 1):
            for kind, times in ((turbosk.uninstall, plain), (turbosk.install, turbo)):
                kind()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    times.append(once(f))
        p, t = statistics.median(plain[1:]), statistics.median(turbo[1:])
        ratios.append(p / t)
        print(f"{name:32s}{p:10.2f}{t:10.2f}{p / t:8.2f}x", flush=True)
print(f"{'geometric mean':32s}{statistics.geometric_mean(ratios):28.2f}x")
