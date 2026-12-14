r"""Retrieval-side evidence metrics.

Citation recall (project definition, retrieval side):

    CitationRecall@k = |Retrieved@k ∩ Gold_needed| / |Gold_needed|

QASPER has several annotators per question with different gold evidence
sets; every metric is computed per annotator and the maximum is taken
(the QASPER evaluation convention). Questions without gold evidence are
excluded by the caller.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np


def _valid(gold_sets: Iterable[Sequence[str]]) -> list[set[str]]:
    return [set(g) for g in gold_sets if len(g) > 0]


def citation_recall_at_k(ranked: Sequence[str], gold_sets: Iterable[Sequence[str]], k: int) -> float:
    gs = _valid(gold_sets)
    if not gs:
        return float("nan")
    top = set(ranked[:k])
    return max(len(top & g) / len(g) for g in gs)


def full_recall_at_k(ranked: Sequence[str], gold_sets: Iterable[Sequence[str]], k: int) -> float:
    """1 if every unit of some annotator's gold set is in the top-k."""
    gs = _valid(gold_sets)
    if not gs:
        return float("nan")
    top = set(ranked[:k])
    return float(any(g <= top for g in gs))


def hit_at_k(ranked: Sequence[str], gold_sets: Iterable[Sequence[str]], k: int) -> float:
    gs = _valid(gold_sets)
    if not gs:
        return float("nan")
    top = set(ranked[:k])
    return float(any(top & g for g in gs))


def mrr(ranked: Sequence[str], gold_sets: Iterable[Sequence[str]]) -> float:
    gs = _valid(gold_sets)
    if not gs:
        return float("nan")
    union = set().union(*gs)
    for i, u in enumerate(ranked, start=1):
        if u in union:  # first hit for any annotator == max over annotators
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], gold_sets: Iterable[Sequence[str]], k: int) -> float:
    gs = _valid(gold_sets)
    if not gs:
        return float("nan")
    best = 0.0
    for g in gs:
        dcg = sum(1.0 / math.log2(i + 2) for i, u in enumerate(ranked[:k]) if u in g)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(g), k)))
        best = max(best, dcg / idcg)
    return best


def recall_by_type(
    ranked: Sequence[str], gold_sets: Iterable[Sequence[str]], unit_type: dict[str, str], k: int
) -> dict[str, float]:
    """Citation recall@k restricted to gold units of each evidence type.

    For each type, only annotators whose gold set contains that type count.
    Types absent from all gold sets are omitted.
    """
    gs = _valid(gold_sets)
    top = set(ranked[:k])
    out: dict[str, float] = {}
    for t in sorted({unit_type[u] for g in gs for u in g}):
        vals = [len(top & gt) / len(gt) for g in gs if (gt := {u for u in g if unit_type[u] == t})]
        out[t] = max(vals)
    return out


def per_question_metrics(
    ranked: Sequence[str],
    gold_sets: Iterable[Sequence[str]],
    unit_type: dict[str, str],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    gold_sets = list(gold_sets)
    m: dict[str, float] = {"mrr": mrr(ranked, gold_sets)}
    for k in ks:
        m[f"recall@{k}"] = citation_recall_at_k(ranked, gold_sets, k)
        m[f"full_recall@{k}"] = full_recall_at_k(ranked, gold_sets, k)
        m[f"hit@{k}"] = hit_at_k(ranked, gold_sets, k)
        m[f"ndcg@{k}"] = ndcg_at_k(ranked, gold_sets, k)
        for t, v in recall_by_type(ranked, gold_sets, unit_type, k).items():
            m[f"recall@{k}_{t}"] = v
    return m


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap of mean(b - a) over questions.

    Returns the mean difference, a 95% percentile CI and a two-sided
    bootstrap p-value. Pairs where either value is NaN are dropped.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must be paired (same length)")
    mask = ~(np.isnan(a) | np.isnan(b))
    d = b[mask] - a[mask]
    n = len(d)
    if n == 0:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    chunk = max(1, 2_000_000 // n)  # bound memory to ~16 MB of indices per chunk
    means = np.concatenate(
        [d[rng.integers(0, n, size=(min(chunk, n_boot - i), n))].mean(axis=1) for i in range(0, n_boot, chunk)]
    )
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {
        "diff": float(d.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "p": float(min(1.0, p)),
        "n": int(n),
    }


def bootstrap_mean_ci(values: Sequence[float], n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap CI (NaNs dropped)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(v)
    chunk = max(1, 2_000_000 // n)
    means = np.concatenate(
        [v[rng.integers(0, n, size=(min(chunk, n_boot - i), n))].mean(axis=1) for i in range(0, n_boot, chunk)]
    )
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
