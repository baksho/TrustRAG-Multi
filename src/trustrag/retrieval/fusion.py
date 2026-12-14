r"""Score fusion for hybrid retrieval.

Candidate pool for query q: C_q = Top-k_dense(q) ∪ Top-k_BM25(q).
Both retrievers score every candidate in C_q, so each score is min-max
normalized over the pool:

    S~_r(d, q) = (S_r(d, q) - min_{d' in C_q} S_r(d', q))
                 / (max_{d' in C_q} S_r(d', q) - min_{d' in C_q} S_r(d', q) + eps)

    Score(d, q) = alpha * S~_dense(d, q) + (1 - alpha) * S~_BM25(d, q)

Reciprocal rank fusion (ranks over the full retrieval scope, k_rrf = 60):

    RRF(d, q) = sum_r 1 / (k_rrf + rank_r(d, q))
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def candidate_pool(dense: np.ndarray, bm25: np.ndarray, k: int) -> np.ndarray:
    """Positions in the union of each retriever's top-k (sorted, unique)."""
    if dense.shape != bm25.shape:
        raise ValueError("Score arrays must have the same shape")
    k = min(k, len(dense))
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    top_d = np.argsort(-dense, kind="stable")[:k]
    top_b = np.argsort(-bm25, kind="stable")[:k]
    return np.union1d(top_d, top_b)


def minmax(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x.astype(np.float64)
    lo, hi = float(np.min(x)), float(np.max(x))
    return (x - lo) / (hi - lo + EPS)


def convex_fusion(dense: np.ndarray, bm25: np.ndarray, alpha: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (pool positions, fused scores) for the min-max convex combination."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    pool = candidate_pool(dense, bm25, k)
    fused = alpha * minmax(dense[pool]) + (1.0 - alpha) * minmax(bm25[pool])
    return pool, fused


def ranks(scores: np.ndarray) -> np.ndarray:
    """1-based ranks (ties broken by position, deterministic)."""
    order = np.argsort(-scores, kind="stable")
    r = np.empty(len(scores), dtype=np.int64)
    r[order] = np.arange(1, len(scores) + 1)
    return r


def rrf_fusion(dense: np.ndarray, bm25: np.ndarray, k: int, k_rrf: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Return (pool positions, RRF scores); ranks are over the full scope."""
    pool = candidate_pool(dense, bm25, k)
    rd, rb = ranks(dense), ranks(bm25)
    fused = 1.0 / (k_rrf + rd[pool]) + 1.0 / (k_rrf + rb[pool])
    return pool, fused
