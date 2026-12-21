r"""Statistics for comparing retrieval configurations.

Why clusters
------------
Questions about the same document are not independent: they share the same
retrieval pool, so an easy or hard document moves all of its questions
together. A bootstrap that resamples *questions* treats them as independent
and gives intervals that are too narrow. The functions here resample whole
**documents** (QASPER papers, TopoGraphRAG-Bench documents) and keep every
question of a drawn document.

For a statistic that is a mean over questions, the cluster bootstrap needs only
two numbers per document c: the sum S_c of the per-question values and the
question count N_c. One bootstrap draw picks C documents with replacement and
reports  sum(S_c) / sum(N_c)  over the drawn documents, so a document with more
questions weighs more, exactly as in the plain mean.

Multiple comparisons
--------------------
:func:`holm_adjust` applies Holm's step-down correction, which controls the
probability of at least one false positive among the tested comparisons and is
never less powerful than Bonferroni.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

_NAN_CI = {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0, "n_clusters": 0}


def _cluster_sums(values: np.ndarray, clusters: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster (sum, count) of ``values`` (NaNs must already be removed)."""
    labels = np.asarray(list(clusters))
    uniq, inv = np.unique(labels, return_inverse=True)
    s = np.bincount(inv, weights=values, minlength=len(uniq)).astype(float)
    n = np.bincount(inv, minlength=len(uniq)).astype(float)
    return s, n


def _boot_means(s: np.ndarray, n: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = len(s)
    chunk = max(1, 2_000_000 // c)
    out = []
    for i in range(0, n_boot, chunk):
        idx = rng.integers(0, c, size=(min(chunk, n_boot - i), c))
        out.append(s[idx].sum(axis=1) / n[idx].sum(axis=1))
    return np.concatenate(out)


def cluster_bootstrap_mean_ci(
    values: Sequence[float], clusters: Sequence, n_boot: int = 10_000, seed: int = 0
) -> dict:
    """Mean of ``values`` with a 95% percentile CI from resampling clusters."""
    v = np.asarray(values, dtype=float)
    lab = np.asarray(list(clusters))
    if v.shape != lab.shape:
        raise ValueError("values and clusters must have the same length")
    m = ~np.isnan(v)
    v, lab = v[m], lab[m]
    if len(v) == 0:
        return dict(_NAN_CI)
    s, n = _cluster_sums(v, lab)
    means = _boot_means(s, n, n_boot, seed)
    return {
        "mean": float(v.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "n": int(len(v)),
        "n_clusters": int(len(s)),
    }


def cluster_paired_bootstrap(
    a: Sequence[float], b: Sequence[float], clusters: Sequence, n_boot: int = 10_000, seed: int = 0
) -> dict:
    """Paired cluster bootstrap of mean(b - a).

    ``a[i]`` and ``b[i]`` are the values of two configurations on the same
    question i, ``clusters[i]`` is that question's document. Pairs with a NaN
    are dropped. Returns the mean difference, a 95% percentile CI and a
    two-sided p-value

        p = min(1, 2 * (min(#draws <= 0, #draws >= 0) + 1) / (n_boot + 1)),

    which is never exactly 0 (the observed data counts as one more draw).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    lab = np.asarray(list(clusters))
    if not (a.shape == b.shape == lab.shape):
        raise ValueError("a, b and clusters must have the same length")
    m = ~(np.isnan(a) | np.isnan(b))
    d, lab = (b - a)[m], lab[m]
    if len(d) == 0:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p": float("nan"),
                "n": 0, "n_clusters": 0}
    s, n = _cluster_sums(d, lab)
    means = _boot_means(s, n, n_boot, seed)
    k_le, k_ge = int((means <= 0).sum()), int((means >= 0).sum())
    p = min(1.0, 2 * (min(k_le, k_ge) + 1) / (n_boot + 1))
    return {
        "diff": float(d.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "p": float(p),
        "n": int(len(d)),
        "n_clusters": int(len(s)),
    }


def holm_adjust(pvalues: Sequence[float] | Mapping[str, float]):
    """Holm step-down adjusted p-values (same order / keys as the input).

    Sort the m p-values ascending; the i-th smallest (i = 0..m-1) is multiplied
    by (m - i), then a running maximum keeps the adjusted values monotone, and
    values are capped at 1. NaN p-values are left as NaN and do not count in m.
    """
    if isinstance(pvalues, Mapping):
        keys = list(pvalues)
        adj = holm_adjust([pvalues[k] for k in keys])
        return dict(zip(keys, adj))
    p = np.asarray(list(pvalues), dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    m = len(ok)
    if m == 0:
        return out.tolist()
    order = ok[np.argsort(p[ok], kind="stable")]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out.tolist()
