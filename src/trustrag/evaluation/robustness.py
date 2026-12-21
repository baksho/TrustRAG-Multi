r"""Robustness study: several encoders, several rerankers, repeated tuning, cluster statistics.

Phase 1 used one encoder, one reranker and one tuning sample. This module
repeats the retrieval comparison for a grid of encoders and rerankers, on any
dataset that is a list of units plus questions with gold units, with the
following protocol (fixed before any result was computed):

1. **Per-encoder fusion weight.** For each encoder separately, alpha (the weight
   of the dense score in ``alpha * dense + (1 - alpha) * BM25`` after min-max
   normalisation) is chosen on a tuning pool of documents that is disjoint from
   the test documents. The dense and BM25 scores of every tuning question are
   computed once and re-fused for all alphas, giving a (question x alpha)
   matrix of the primary metric.
2. **Repeated tuning.** The pool is subsampled ``n_tune_samples`` times (each
   sample draws ``tune_size`` documents with ``random.Random(seed + i)``); alpha
   is chosen on each sample (ties go to the alpha nearest 0.5). The alpha used
   on the test set is the median of the sample choices (snapped to the grid),
   and the test result under every distinct sampled alpha is reported as a
   sensitivity check. How much alpha moves between samples shows how reliable
   a single tuning run is.
3. **Configurations.** BM25; and, per encoder, Dense, Hybrid (convex, tuned
   alpha) and Hybrid (RRF, k=60). Each is run without a reranker and with each
   reranker (top ``rerank_depth`` candidates).
4. **Statistics.** All intervals and tests resample *documents*, not questions
   (see :mod:`trustrag.evaluation.stats`). One comparison is declared primary:
   Hybrid (convex) + rerank versus Dense + rerank, one per (encoder, reranker)
   cell, with Holm correction over those cells. Everything else is secondary
   (each family has its own Holm correction) or descriptive.
"""

from __future__ import annotations

import random
import re
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ..retrieval.bm25 import BM25Index
from ..retrieval.pipeline import HybridRetriever, RetrievalConfig
from ..schema import QAExample
from ..store import DocumentStore
from ..utils import Checkpoint, ensure_dir, save_json, stable_hash
from .retrieval_metrics import per_question_metrics
from .runner import evaluate_config
from .stats import cluster_bootstrap_mean_ci, cluster_paired_bootstrap, holm_adjust

METHODS = ("bm25", "dense", "hybrid", "rrf")
METHOD_LABEL = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid (convex)", "rrf": "Hybrid (RRF)"}
NO_ENCODER = "-"
NO_RERANKER = "none"
Cell = tuple  # (encoder, method, reranker)


@dataclass(frozen=True)
class GridSpec:
    encoders: tuple[str, ...]
    rerankers: tuple[str, ...]
    alpha_grid: tuple[float, ...] = tuple(float(a) for a in np.round(np.linspace(0.0, 1.0, 11), 2))
    n_tune_samples: int = 5
    tune_size: int = 300          # documents per tuning sample
    tune_seed: int = 13
    metric: str = "recall@5"      # primary metric; also the tuning target
    ks: tuple[int, ...] = (1, 3, 5, 10)
    k_candidates: int = 50
    rerank_depth: int = 30
    n_boot: int = 10_000
    boot_seed: int = 0
    flush_reranker_every: int = 400

    def __post_init__(self) -> None:
        if not re.search(r"@\d+", self.metric):
            raise ValueError("metric must look like 'recall@5'")
        if int(re.search(r"@(\d+)", self.metric).group(1)) not in self.ks:
            raise ValueError("the metric's k must be in ks")
        if len(set(self.encoders)) != len(self.encoders) or len(set(self.rerankers)) != len(self.rerankers):
            raise ValueError("duplicate encoder or reranker names")


# --------------------------------------------------------------------------- #
# Tuning: sweep matrix, repeated samples, consensus
# --------------------------------------------------------------------------- #
def alpha_sweep_matrix(
    retriever: HybridRetriever,
    examples: Sequence[QAExample],
    spec: GridSpec,
    out_dir: str | Path,
    progress: bool = True,
) -> tuple[list[str], list[str], np.ndarray]:
    """(qids, doc_ids, matrix) with matrix[i, j] = primary metric of question i at alpha_grid[j].

    Resumable: finished questions are stored every 200 questions.
    """
    exs = [e for e in examples if e.has_gold_evidence]
    grid = [float(a) for a in spec.alpha_grid]
    k = int(re.search(r"@(\d+)", spec.metric).group(1))
    tag = stable_hash(retriever.signature, grid, spec.metric, spec.k_candidates, sorted(e.qid for e in exs), length=16)
    ckpt = Checkpoint(Path(ensure_dir(out_dir)) / f"alpha_sweep_{tag}.json")
    unit_type = {u.unit_id: u.evidence_type for u in retriever.store.units}
    base = RetrievalConfig(method="hybrid_minmax", k_candidates=spec.k_candidates, name="sweep")
    it = exs
    if progress:
        try:
            from tqdm.auto import tqdm

            it = tqdm(exs, desc="alpha sweep", leave=False)
        except ImportError:
            pass
    pending = 0
    for ex in it:
        if ckpt.done(ex.qid):
            continue
        ranked = retriever.retrieve_alpha_sweep(ex, base, grid)
        vals = [per_question_metrics(ranked[a], ex.gold_evidence, unit_type, (k,))[spec.metric] for a in grid]
        ckpt.put(ex.qid, vals, flush=False)
        pending += 1
        if pending >= 200:
            ckpt.flush()
            pending = 0
    ckpt.flush()
    matrix = np.array([ckpt.get(e.qid) for e in exs], dtype=float).reshape(len(exs), len(grid))
    return [e.qid for e in exs], [e.doc_id for e in exs], matrix


def draw_tuning_samples(pool: Sequence[str], n_samples: int, size: int, seed: int = 13) -> list[list[str]]:
    """``n_samples`` subsets of ``size`` documents from ``pool``.

    Sample i: sort the pool, shuffle it with ``random.Random(seed + i)``, keep
    the first ``size``. Sample 0 with seed 13 and size 300 over the QASPER
    training papers is exactly the Phase 1 tuning set. If the pool is not larger
    than ``size`` every sample is the whole pool (and a warning says so).
    """
    ids = sorted(pool)
    if size >= len(ids):
        warnings.warn(
            f"tune_size={size} >= pool size {len(ids)}: all tuning samples are identical, "
            "so the spread of alpha across samples will be zero by construction.",
            stacklevel=2,
        )
        return [list(ids) for _ in range(n_samples)]
    samples = []
    for i in range(n_samples):
        r = random.Random(seed + i)
        shuffled = list(ids)
        r.shuffle(shuffled)
        samples.append(shuffled[:size])
    return samples


def best_alpha(curve: Sequence[float], grid: Sequence[float]) -> float:
    """Alpha with the highest value; ties go to the alpha nearest 0.5 (then the lower one)."""
    c = np.asarray(curve, dtype=float)
    top = [float(a) for a, v in zip(grid, c) if np.isclose(v, np.nanmax(c), rtol=0, atol=1e-12)]
    return float(min(top, key=lambda a: (abs(a - 0.5), a)))


def tune_repeated(
    doc_ids: Sequence[str], matrix: np.ndarray, samples: Sequence[Sequence[str]], grid: Sequence[float]
) -> tuple[list[float], np.ndarray]:
    """For each sample of documents: the mean-metric curve over alpha and its best alpha."""
    docs = np.asarray(list(doc_ids))
    curves = []
    for s in samples:
        mask = np.isin(docs, list(s))
        if not mask.any():
            raise ValueError("a tuning sample contains no question")
        curves.append(np.nanmean(matrix[mask], axis=0))
    curves = np.asarray(curves)
    return [best_alpha(c, grid) for c in curves], curves


def consensus_alpha(alphas: Sequence[float], grid: Sequence[float]) -> float:
    """Median of the sampled alphas, snapped to the grid (ties to the point nearest 0.5)."""
    med = float(np.median(alphas))
    dist = [(abs(g - med), abs(g - 0.5), g) for g in grid]
    return float(min(dist)[2])


# --------------------------------------------------------------------------- #
# Configurations
# --------------------------------------------------------------------------- #
def make_config(method: str, spec: GridSpec, alpha: float = 0.5, rerank: bool = False, name: str = "") -> RetrievalConfig:
    m = {"bm25": "bm25", "dense": "dense", "hybrid": "hybrid_minmax", "rrf": "hybrid_rrf"}[method.split("@")[0]]
    return RetrievalConfig(method=m, alpha=float(alpha), k_candidates=spec.k_candidates, rerank=rerank,
                           rerank_depth=spec.rerank_depth, name=name)


def cell_name(cell: Cell) -> str:
    enc, method, rr = cell
    base = METHOD_LABEL.get(method, method)
    return " | ".join([enc, base] + ([] if rr == NO_RERANKER else [f"+ {rr}"]))


@dataclass
class DatasetRun:
    name: str
    spec: GridSpec
    results: dict[Cell, dict] = field(default_factory=dict)
    tuning: dict[str, dict] = field(default_factory=dict)
    doc_of: dict[str, str] = field(default_factory=dict)
    out_dir: Path | None = None

    # ---- tables ------------------------------------------------------------
    def qids(self, subset: Sequence[str] | None = None) -> list[str]:
        any_res = next(iter(self.results.values()))
        keys = sorted(any_res["per_question"])
        return keys if subset is None else [q for q in keys if q in set(subset)]

    def summary_table(
        self, subset: Sequence[str] | None = None, methods: Sequence[str] = METHODS,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """One row per configuration: means plus a document-cluster 95% CI of the primary metric."""
        spec = self.spec
        cols = list(columns) if columns else ["recall@5", "full_recall@5", "hit@5", "ndcg@10", "mrr",
                                              "recall@5_text", "recall@5_table", "recall@5_figure"]
        qids = self.qids(subset)
        rows = []
        for cell, res in self.results.items():
            enc, method, rr = cell
            if method not in methods:
                continue
            pq = res["per_question"]
            row = {"encoder": enc, "method": METHOD_LABEL.get(method, method), "reranker": rr, "n": len(qids)}
            for c in cols:
                v = np.array([pq[q].get(c, np.nan) for q in qids], dtype=float)
                row[c] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
            ci = cluster_bootstrap_mean_ci([pq[q][spec.metric] for q in qids], [self.doc_of[q] for q in qids],
                                           spec.n_boot, spec.boot_seed)
            row[f"{spec.metric}_ci_low"], row[f"{spec.metric}_ci_high"] = ci["ci_low"], ci["ci_high"]
            row["n_documents"] = ci["n_clusters"]
            rows.append(row)
        df = pd.DataFrame(rows)
        order = {m: i for i, m in enumerate(METHOD_LABEL.values())}
        df["_m"] = df["method"].map(order).fillna(99)
        df["_e"] = df["encoder"].map({e: i for i, e in enumerate([NO_ENCODER, *spec.encoders])})
        df["_r"] = df["reranker"].map({r: i for i, r in enumerate([NO_RERANKER, *spec.rerankers])})
        return df.sort_values(["_e", "_r", "_m"]).drop(columns=["_m", "_e", "_r"]).reset_index(drop=True)

    def compare(self, a: Cell, b: Cell, subset: Sequence[str] | None = None) -> dict:
        """Cluster paired bootstrap of mean(B - A) on the primary metric."""
        ra, rb = self.results[a]["per_question"], self.results[b]["per_question"]
        qids = [q for q in self.qids(subset) if q in ra and q in rb]
        m = self.spec.metric
        return cluster_paired_bootstrap([ra[q][m] for q in qids], [rb[q][m] for q in qids],
                                        [self.doc_of[q] for q in qids], self.spec.n_boot, self.spec.boot_seed)

    def family(self, pairs: Sequence[tuple[Cell, Cell]], label: str, subset: Sequence[str] | None = None) -> pd.DataFrame:
        """Compare B against A for each pair; add Holm-adjusted p-values over this family."""
        rows = []
        for a, b in pairs:
            r = self.compare(a, b, subset)
            rows.append({"family": label, "encoder": b[0] if b[0] != NO_ENCODER else a[0],
                         "A": cell_name(a), "B": cell_name(b), **r})
        df = pd.DataFrame(rows)
        if len(df):
            df["p_holm"] = holm_adjust(df["p"].tolist())
            df["significant_holm_0.05"] = df["p_holm"] < 0.05
        return df

    def primary_family(self, subset: Sequence[str] | None = None) -> pd.DataFrame:
        """PRIMARY (pre-declared): Hybrid (convex) + rerank vs Dense + rerank, per encoder x reranker."""
        pairs = [((e, "dense", r), (e, "hybrid", r)) for e in self.spec.encoders for r in self.spec.rerankers]
        return self.family(pairs, "primary: hybrid+rerank vs dense+rerank", subset)

    def secondary_families(self, subset: Sequence[str] | None = None) -> dict[str, pd.DataFrame]:
        s = self.spec
        out = {
            "S1 hybrid vs dense, no reranker": self.family(
                [((e, "dense", NO_RERANKER), (e, "hybrid", NO_RERANKER)) for e in s.encoders],
                "S1 hybrid vs dense, no reranker", subset),
            "S2 effect of reranking on hybrid": self.family(
                [((e, "hybrid", NO_RERANKER), (e, "hybrid", r)) for e in s.encoders for r in s.rerankers],
                "S2 effect of reranking on hybrid", subset),
        }
        if len(s.rerankers) > 1:
            first, rest = s.rerankers[0], s.rerankers[1:]
            out["S3 other rerankers vs first, hybrid"] = self.family(
                [((e, "hybrid", first), (e, "hybrid", r)) for e in s.encoders for r in rest],
                "S3 other rerankers vs first, hybrid", subset)
        return out

    def tuning_table(self) -> pd.DataFrame:
        rows = []
        for enc, t in self.tuning.items():
            row = {"encoder": enc, **{f"sample {i}": a for i, a in enumerate(t["alphas"])},
                   "used (median)": t["consensus"], "min": min(t["alphas"]), "max": max(t["alphas"])}
            rows.append(row)
        return pd.DataFrame(rows)

    def sensitivity_table(self) -> pd.DataFrame:
        """Test metric of the first-stage hybrid under each distinct tuned alpha."""
        rows = []
        for enc, t in self.tuning.items():
            for a in sorted(set(t["alphas"]) | {t["consensus"]}):
                cell = (enc, f"hybrid@{a:.2f}", NO_RERANKER)
                res = self.results.get(cell) or self.results[(enc, "hybrid", NO_RERANKER)]
                rows.append({"encoder": enc, "alpha": a, self.spec.metric: res["summary"][self.spec.metric],
                             "used": a == t["consensus"]})
        return pd.DataFrame(rows)


def add_joint_holm(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack per-dataset comparison tables and Holm-correct all their p-values together.

    A stricter reading of the primary family: every (dataset, encoder, reranker)
    comparison counts toward one correction.
    """
    df = pd.concat([t.assign(dataset=name) for name, t in tables.items()], ignore_index=True)
    df["p_holm_joint"] = holm_adjust(df["p"].tolist())
    return df


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_dataset(
    name: str,
    store: DocumentStore,
    tune_examples: Sequence[QAExample],
    test_examples: Sequence[QAExample],
    tune_pool: Sequence[str],
    spec: GridSpec,
    make_encoder: Callable[[str], object],
    make_reranker: Callable[[str, Path], object],
    out_dir: str | Path,
    verbose: bool = True,
) -> DatasetRun:
    """Run the whole grid on one dataset (resumable at every level).

    ``store`` holds the units of the tuning *and* test documents (retrieval is
    always within one document, so they do not interact). ``tune_pool`` lists
    the document ids available for tuning; they must be disjoint from the
    test questions' documents. ``make_encoder(model_name)`` returns a
    :class:`DenseEncoder`; ``make_reranker(model_name, cache_dir)`` returns a
    :class:`CrossEncoderReranker`. A repeated call with the same arguments
    finds every result on disk and computes nothing new.
    """
    log = print if verbose else (lambda *a, **k: None)
    root = ensure_dir(Path(out_dir) / name)
    runs, tun_dir, rr_dir = ensure_dir(root / "runs"), ensure_dir(root / "tuning"), ensure_dir(root / "rerank")
    tune_ex = [e for e in tune_examples if e.has_gold_evidence and e.doc_id in set(tune_pool)]
    test_ex = [e for e in test_examples if e.has_gold_evidence]
    if {e.doc_id for e in test_ex} & set(tune_pool):
        raise ValueError("tuning pool and test documents overlap")
    if {e.qid for e in tune_ex} & {e.qid for e in test_ex}:
        raise ValueError("a question appears in both the tuning and the test set")
    all_ex = tune_ex + test_ex

    run = DatasetRun(name=name, spec=spec, out_dir=root, doc_of={e.qid: e.doc_id for e in test_ex})
    shared_bm25 = BM25Index([u.text for u in store.units])
    rerankers = {}
    for rname in spec.rerankers:
        rr = make_reranker(rname, rr_dir)
        rr.flush_every = max(rr.flush_every, spec.flush_reranker_every)
        rerankers[rname] = rr

    def evaluate(retriever, cell: Cell, cfg: RetrievalConfig) -> None:
        run.results[cell] = evaluate_config(
            retriever, test_ex, replace(cfg, name=cell_name(cell)), runs, spec.ks,
            flush_every=100, progress=verbose, flush_reranker_every=spec.flush_reranker_every)

    # BM25 does not depend on an encoder: one retriever without one.
    bm = HybridRetriever(store, None, root / "cache", bm25=shared_bm25)
    evaluate(bm, (NO_ENCODER, "bm25", NO_RERANKER), make_config("bm25", spec))
    for rname, rr in rerankers.items():
        bm.set_reranker(rr)
        evaluate(bm, (NO_ENCODER, "bm25", rname), make_config("bm25", spec, rerank=True))

    samples = draw_tuning_samples(tune_pool, spec.n_tune_samples, spec.tune_size, spec.tune_seed)
    for enc_name in spec.encoders:
        log(f"[{name}] encoder {enc_name}")
        enc = make_encoder(enc_name)
        r = HybridRetriever(store, enc, root / "cache", bm25=shared_bm25)
        r.prepare(all_ex)
        qids, docs, matrix = alpha_sweep_matrix(r, tune_ex, spec, tun_dir, progress=verbose)
        alphas, curves = tune_repeated(docs, matrix, samples, spec.alpha_grid)
        used = consensus_alpha(alphas, spec.alpha_grid)
        run.tuning[enc_name] = {
            "alphas": alphas, "consensus": used, "grid": list(spec.alpha_grid), "samples": [list(s) for s in samples],
            "sample_curves": curves.tolist(), "pool_curve": np.nanmean(matrix, axis=0).tolist(),
            "n_tune_questions": len(qids), "n_tune_documents": len(set(docs)),
        }
        save_json(run.tuning[enc_name], tun_dir / f"alpha_{re.sub(r'[^A-Za-z0-9]+', '_', enc_name)}.json")
        log(f"[{name}] {enc_name}: tuned alphas {alphas} -> used {used}")

        for rname in [NO_RERANKER, *spec.rerankers]:
            r.set_reranker(None if rname == NO_RERANKER else rerankers[rname])
            rerank = rname != NO_RERANKER
            evaluate(r, (enc_name, "dense", rname), make_config("dense", spec, rerank=rerank))
            evaluate(r, (enc_name, "hybrid", rname), make_config("hybrid", spec, used, rerank=rerank))
            evaluate(r, (enc_name, "rrf", rname), make_config("rrf", spec, rerank=rerank))
        r.set_reranker(None)
        for a in sorted(set(alphas) - {used}):  # sensitivity: other alphas the samples chose (first stage only)
            evaluate(r, (enc_name, f"hybrid@{a:.2f}", NO_RERANKER), make_config("hybrid", spec, a))
        del r, enc
    for rr in rerankers.values():
        rr.flush()
    return run
