"""Whether the loops round as the installed libraries do.

A compiler may make one operation of a product and a sum, which then rounds
once: those for ARM do so unless told otherwise. Loops that stand in for
compiled code of scikit-learn, scipy or numpy are compared with it on random
numbers before their first use in a process, and left out if a bit differs.
"""
from __future__ import annotations

import functools
import inspect

import numpy as np
from sklearn.ensemble._gradient_boosting import predict_stages
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer, SplineTransformer
from sklearn.preprocessing._target_encoder_fast import _fit_encoding_fast, _fit_encoding_fast_auto_smooth
from sklearn.tree import DecisionTreeRegressor

from . import _core


def interpolation(rng):
    from . import _kernels

    model = QuantileTransformer(n_quantiles=60, random_state=0).fit(rng.normal(size=(300, 3)))
    x = rng.normal(size=(500, 3))
    there = inspect.unwrap(QuantileTransformer.transform)(model, x)
    back = inspect.unwrap(QuantileTransformer.inverse_transform)(model, there)
    return [_kernels.to_uniform(model, x), _kernels.from_uniform(model, there)], [there, back]


def splines(rng):
    from . import _kernels

    ours, theirs = [], []
    for degree in (2, 3):
        x = rng.normal(size=(500, 2))
        model = SplineTransformer(degree=degree, n_knots=6).fit(x[:300])
        ours.append(_kernels.spline(model, x))
        theirs.append(inspect.unwrap(SplineTransformer.transform)(model, x))
    return ours, theirs


def boosting(rng):
    from . import _kernels

    x, y = rng.normal(size=(300, 3)), rng.normal(size=(4, 300))
    trees = [DecisionTreeRegressor(max_depth=4, random_state=0).fit(x, target) for target in y]
    sums = np.full((len(x), 1), 0.3)
    predict_stages(np.array(trees, dtype=object)[:, None], x.astype(np.float32), 0.1, sums)
    ours = _kernels.arrange(trees, 1 << 20)
    return [_kernels.votes(ours, x, _kernels.SCALED, _kernels.FINITE, 1, len(trees), 0.0, 0.1, 0.3)], [sums]


def distances(rng):
    from . import _kernels

    model = NearestNeighbors(n_neighbors=5, algorithm="kd_tree").fit(rng.normal(size=(500, 5)))
    x = rng.normal(size=(400, 5))
    places, far = np.empty((len(x), 5), np.int64), np.empty((len(x), 5))
    _kernels.points(model, x, 5).nearest(x, 5, places, far, None, None, 1)
    return [far, places], model._tree.query(x, 5)


def encodings(rng):
    codes, y = np.asfortranarray(rng.integers(0, 9, (900, 3))), rng.normal(size=900)
    counts, mean, variance = np.full(3, 9, np.int64), y.mean(), y.var()
    theirs = _fit_encoding_fast_auto_smooth(codes, y, counts, mean, variance) + _fit_encoding_fast(codes, y, counts, 7.3, mean)
    codes = codes.astype(np.uint8)
    ours = [_core.target_means(codes, y, counts.tolist(), smooth, mean, variance, None, 1) for smooth in (-1.0, 7.3)]
    return ours[0] + ours[1], theirs


CHECKS = {check.__name__: check for check in (interpolation, splines, boosting, distances, encodings)}


# How much a loop is asked to do before a comparison pays, in numbers of X or
# in rows for each tree. Up to there scikit-learn does the work.
LEAST = {"interpolation": 1 << 16, "splines": 1 << 15, "boosting": 1 << 19}
_asked = dict.fromkeys(LEAST, 0)


def too_early(name, work, inner=False) -> bool:
    """Whether the comparison would take longer than the loops have saved with
    this call of so much work and all before it. `inner`: scikit-learn's own
    code asks once more, through another method, and is counted there."""
    asked = _asked[name] + work
    early = asked < LEAST[name]
    if not (early and inner):
        _asked[name] = asked
    return early


@functools.cache
def rounds_alike(name) -> bool:
    try:
        with np.errstate(all="ignore"):
            ours, theirs = CHECKS[name](np.random.default_rng(0))
        return all(a.dtype == b.dtype and a.tobytes() == b.tobytes() for a, b in zip(ours, theirs, strict=True))
    except Exception:
        return False
