"""Okapi BM25 over the evidence store (sparse, vectorized).

Collection statistics (IDF, average length) are computed once over the whole
store and reused for every retrieval scope. For within-document retrieval
this is more stable than recomputing IDF over a single paper's ~50
paragraphs, and it keeps document- and corpus-scope scores comparable.

IDF uses the non-negative Lucene form ``log(1 + (N - df + 0.5) / (df + 0.5))``.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

import numpy as np
from scipy import sparse

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small English stopword list (kept explicit for reproducibility).
STOPWORDS = frozenset(
    """a an and are as at be but by for from has have how if in into is it its of on or
    that the their there these they this to was were what when where which who why will
    with do does did can could would should than then them we our you your i""".split()
)


def tokenize(text: str, stopwords: frozenset[str] = STOPWORDS) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in stopwords]


class BM25Index:
    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75):
        if k1 < 0 or not 0.0 <= b <= 1.0:
            raise ValueError("Require k1 >= 0 and 0 <= b <= 1")
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        indptr, indices, data = [0], [], []
        for text in texts:
            counts = Counter(tokenize(text))
            for tok, c in counts.items():
                j = self.vocab.setdefault(tok, len(self.vocab))
                indices.append(j)
                data.append(c)
            indptr.append(len(indices))
        n = len(texts)
        self.tf = sparse.csr_matrix(
            (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int64), np.asarray(indptr)),
            shape=(n, max(1, len(self.vocab))),
        )
        self.doc_len = np.asarray(self.tf.sum(axis=1)).ravel()
        avgdl = float(self.doc_len.mean()) if n else 0.0
        self.avgdl = avgdl if avgdl > 0 else 1.0
        df = np.bincount(self.tf.indices, minlength=self.tf.shape[1]).astype(np.float64)
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5))
        # length normalization term k1 * (1 - b + b * dl / avgdl), per row
        self._norm = self.k1 * (1.0 - self.b + self.b * self.doc_len / self.avgdl)
        self._tf_csc = self.tf.tocsc()

    def scores(self, query: str, rows: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        """BM25 score of ``query`` for each row (all rows if ``rows`` is None)."""
        rows_arr = np.arange(self.tf.shape[0]) if rows is None else np.asarray(rows, dtype=np.int64)
        out = np.zeros(len(rows_arr), dtype=np.float64)
        q_counts = Counter(t for t in tokenize(query) if t in self.vocab)
        if not q_counts or len(rows_arr) == 0:
            return out
        cols = [self.vocab[t] for t in q_counts]
        sub = self._tf_csc[:, cols].tocsr()[rows_arr].toarray()  # (len(rows), n_terms)
        norm = self._norm[rows_arr][:, None]
        weights = np.array([self.idf[c] * q_counts[t] for t, c in zip(q_counts, cols)])
        tf_part = sub * (self.k1 + 1.0) / (sub + norm)
        return tf_part @ weights
