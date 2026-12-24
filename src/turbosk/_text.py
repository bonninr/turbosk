"""Vocabularies. Python keeps the text in one thread, so these are the same
steps with fewer of them in Python: they count once the vocabulary is large,
as with n-grams."""
from __future__ import annotations

import functools
from itertools import compress

import numpy as np
from sklearn.feature_extraction.text import _document_frequency


def word_ngrams(original):
    @functools.wraps(original)
    def _word_ngrams(self, tokens, stop_words=None):
        low, high = self.ngram_range
        if high == 1 or type(tokens) is not list:
            return original(self, tokens, stop_words)
        if stop_words is not None:
            tokens = [w for w in tokens if w not in stop_words]
        found = list(tokens) if low == 1 else []
        for n in range(max(low, 2), min(high, len(tokens)) + 1):
            found.extend(map(" ".join, zip(*(tokens[i:] for i in range(n)))))
        return found

    return _word_ngrams


def sort_features(original):
    @functools.wraps(original)
    def _sort_features(self, X, vocabulary):
        terms = sorted(vocabulary)  # no two are equal: their numbers never decide
        places = np.fromiter(map(vocabulary.__getitem__, terms), np.intp, len(terms))
        map_index = np.empty(len(terms), dtype=X.indices.dtype)
        map_index[places] = np.arange(len(terms))
        vocabulary.update(zip(terms, range(len(terms))))
        X.indices = map_index.take(X.indices, mode="clip")
        return X

    return _sort_features


def limit_features(original):
    @functools.wraps(original)
    def _limit_features(self, X, vocabulary, high=None, low=None, limit=None):
        if limit is not None or (high is None and low is None):
            return original(self, X, vocabulary, high, low, limit)
        dfs = _document_frequency(X)
        mask = np.ones(len(dfs), dtype=bool)
        if high is not None:
            mask &= dfs <= high
        if low is not None:
            mask &= dfs >= low
        places = np.fromiter(vocabulary.values(), np.intp, len(vocabulary))
        keep, renumbered = mask[places], (np.cumsum(mask) - 1)[places]
        terms = list(vocabulary)
        if not keep.all():
            vocabulary.clear()
            terms, renumbered = list(compress(terms, keep.tolist())), renumbered[keep]
        vocabulary.update(zip(terms, renumbered))
        kept = np.where(mask)[0]
        if len(kept) == 0:
            raise ValueError("After pruning, no terms remain. Try a lower min_df or a higher max_df.")
        return X[:, kept]

    return _limit_features
