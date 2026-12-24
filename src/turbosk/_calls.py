"""Transforms and predictions, which treat the rows of X one by one: each
thread runs scikit-learn's own method on some of the rows."""
from __future__ import annotations

import functools
import threading

import numpy as np
import scipy.sparse as sparse
from joblib import effective_n_jobs
from sklearn import config_context, get_config
from sklearn.ensemble import BaggingClassifier, BaggingRegressor
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures, SplineTransformer, TargetEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor
from turbonum import split

MIN_ITEMS = 1 << 17
MIN_QUERIES = 1 << 11  # rows, for a search in a tree: far more work per item
CHUNK = 1 << 18  # items worked on at a time, to stay within the cache
TREES = (DecisionTreeClassifier, DecisionTreeRegressor, ExtraTreeClassifier, ExtraTreeRegressor)
# How many times MIN_ITEMS it takes where most of a call holds the lock.
HELD = {**dict.fromkeys((OneHotEncoder, OrdinalEncoder, PolynomialFeatures, SplineTransformer), 12), TargetEncoder: float("inf")}


def ours() -> bool:
    """Whether the cores are free: a thread of somebody else, joblib's for one,
    shares them already. Array API dispatch may leave numpy."""
    return threading.current_thread() is threading.main_thread() and not get_config()["array_api_dispatch"]


def is_table(X, kinds="biuf") -> bool:
    return type(X) is np.ndarray and X.ndim == 2 and X.dtype.kind in kinds


def first(args, kwargs):
    """X, wherever it was given, and the arguments with X in front."""
    if not args and "X" in kwargs:
        kwargs = dict(kwargs)
        args = (kwargs.pop("X"),)
    return (args[0] if args else None), args, kwargs


def pieces(job, count, most=None, work=None):
    """[job(lo, hi) for ranges of count], under the configuration of the
    calling thread, or None if the call has to run in one piece. `most` threads
    where the jobs hardly hold the lock of the interpreter, else one more for
    each MIN_ITEMS of `work`: with little to do they only wait for the lock."""
    config = get_config()  # kept per thread

    def configured(lo, hi):
        with config_context(**config):
            return job(lo, hi)

    if most is None:
        return split.pieces(configured, split.bounds(count, None if work is None else 1 + work // MIN_ITEMS))
    parts = min(count, most)
    return split.pieces(configured, [(count * k // parts, count * (k + 1) // parts) for k in range(parts)])


def shell(estimator, **changed):
    """The same estimator for one thread, to change attributes of."""
    twin = object.__new__(type(estimator))
    twin.__dict__.update(estimator.__dict__, **changed)
    return twin


def join(parts):
    """The pieces of a result below each other, or None if they are of a kind
    that is not known here."""
    first = parts[0]
    if type(first) in (tuple, list):
        joined = [join(part) for part in zip(*parts)]
        return None if any(x is None for x in joined) else type(first)(joined)
    if type(first) is np.ndarray and all(p.dtype == first.dtype for p in parts):
        return _stack(parts)
    if type(first) in (sparse.csr_array, sparse.csr_matrix):
        return _stack_csr(parts)
    return None


def _stack(parts):
    """np.concatenate on threads: most of its time goes to memory touched for
    the first time."""
    first = parts[0]
    columns_first = all(p.flags.f_contiguous and not p.flags.c_contiguous for p in parts)
    plain = columns_first or all(p.flags.c_contiguous for p in parts)
    if not plain or first.dtype.kind not in "biuf" or sum(p.nbytes for p in parts) < 1 << 21:
        return np.concatenate(parts)
    ends = np.cumsum([len(p) for p in parts]).tolist()
    joined = np.empty((ends[-1], *first.shape[1:]), first.dtype, order="F" if columns_first else "C")

    def put(k, _):
        joined[ends[k] - len(parts[k]) : ends[k]] = parts[k]

    if split.pieces(put, [(k, k + 1) for k in range(len(parts))]) is None:
        return np.concatenate(parts)
    return joined


def _stack_csr(parts):
    starts = np.cumsum([0, *(p.indptr[-1] for p in parts)], dtype=np.int64)
    indptr = np.concatenate([[0], *(p.indptr[1:] + start for p, start in zip(parts, starts))])
    shape = (sum(p.shape[0] for p in parts), parts[0].shape[1])
    data, indices = _stack([p.data for p in parts]), _stack([p.indices for p in parts])
    # The constructor picks the index type for this size, as for the whole.
    return type(parts[0])((data, indices, indptr), shape=shape)


def _one_by_one(estimator) -> bool:
    """Whether the parts of a model add up in a fixed order."""
    jobs = getattr(estimator, "n_jobs", None)
    if getattr(estimator, "verbose", 0) or not (jobs is None or (type(jobs) is int and jobs != 0)):
        return False
    # Other models may use BLAS, whose last bits depend on the number of rows.
    if getattr(estimator, "init", None) not in (None, "zero"):  # of gradient boosting
        return False
    members = getattr(estimator, "estimators_", [])
    return all(type(e) in TREES for e in (members.ravel() if isinstance(members, np.ndarray) else members))


def plain(estimator, cls, X) -> bool:
    """Whether the call is an ordinary one: X an array of numbers, the result
    another array, and the cores free."""
    if not is_table(X) or type(estimator) is not cls:
        return False
    if getattr(estimator, "copy", True) is not True:
        return False  # the result may have to be X itself
    if hasattr(estimator, "_sklearn_output_config") or hasattr(estimator, "feature_names_in_"):
        return False
    return ours() and get_config()["transform_output"] == "default" and _one_by_one(estimator)


def _work(estimator, X) -> int:
    """The size of a call in simple items; more members of an ensemble count."""
    if hasattr(estimator, "_fit_method"):  # neighbours
        return MIN_ITEMS * (len(X) // MIN_QUERIES)
    return X.size * max(1, len(getattr(estimator, "estimators_", ())) // 8)


def _fits(estimator, cls, X, kwargs) -> bool:
    if not is_table(X) or type(estimator) is not cls or not set(kwargs) <= {"check_input", "n_neighbors", "return_distance"}:
        return False
    if hasattr(estimator, "_fit_method") and (estimator._fit_method not in ("kd_tree", "ball_tree") or callable(estimator.metric)):
        return False
    if _work(estimator, X) < MIN_ITEMS * HELD.get(cls, 1):
        return False
    if getattr(estimator, "encode", "") == "onehot-dense" or (cls is OneHotEncoder and not estimator.sparse_output):
        return False  # nearly all of the time goes to writing the large result
    if not plain(estimator, cls, X):
        return False
    # In bagging the jobs add up what is theirs first.
    return cls not in (BaggingClassifier, BaggingRegressor) or effective_n_jobs(estimator.n_jobs) == 1


def by_rows(cls, original, prepare=lambda estimator, X, **_: {}):
    """`prepare` gives attributes that the threads share."""

    @functools.wraps(original)
    def method(self, *args, **kwargs):
        X, args, kwargs = first(args, kwargs)
        if len(args) == 1 and _fits(self, cls, X, kwargs):
            if hasattr(self, "_fit_method"):
                X = np.ascontiguousarray(X)  # as the search in a tree needs it
            shared = prepare(self, X, **kwargs)
            if hasattr(self, "n_jobs"):
                # Forests add up their trees in the order in which the jobs end.
                # One job gives one of these results, the same for all parts.
                shared["n_jobs"] = 1

            def job(lo, hi):
                # KBinsDiscretizer changes its encoder for the time of a call.
                own = shell(self, _encoder=shell(self._encoder)) if hasattr(self, "_encoder") else self
                own = shell(self, **shared) if shared else own
                return original(own, X[lo:hi], **kwargs)

            found = pieces(job, len(X), work=_work(self, X))
            found = found and join(found)
            if found is not None:
                return found
        return original(self, *args, **kwargs)

    return method


def in_place(cls, original):
    """For methods that copy X and then work in the copy: here each thread
    copies as much as fits into its cache and works on that."""
    whole = by_rows(cls, original)

    @functools.wraps(original)
    def method(self, *args, **kwargs):
        X, args, kwargs = first(args, kwargs)
        if len(args) == 1 and not kwargs and _fits(self, cls, X, kwargs) and X.dtype in (np.float32, np.float64):
            out, twin = np.empty_like(X), shell(self, copy=False)
            step = max(1, CHUNK // X.shape[1])

            def job(lo, hi):
                for at in range(lo, hi, step):
                    part = out[at : min(at + step, hi)]
                    part[...] = X[at : at + len(part)]
                    done = original(twin, part)
                    if done is not part:
                        part[...] = done

            if pieces(job, len(X), work=_work(self, X)) is not None:
                return out
            return original(self, X)
        return whole(self, *args, **kwargs)

    return method


def in_turn(original):
    """Parallel of scikit-learn, which changes the warning filters around each
    job. They belong to all threads: in one of ours a single job at a time goes
    without, under the configuration that `pieces` has set."""

    @functools.wraps(original, updated=())
    def parallel(n_jobs=None, **kwargs):
        if n_jobs == 1 and split.in_worker():
            return lambda jobs: [job.function(*args, **own) for job, args, own in jobs]
        return original(n_jobs, **kwargs)

    return parallel
