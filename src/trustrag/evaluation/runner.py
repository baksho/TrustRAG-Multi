"""Resumable experiment runner for retrieval ablations.

Each configuration's results (per-question metrics + summary) are written to
``<out_dir>/<config.key>.json`` as soon as that configuration finishes.
Within a configuration, per-question results are checkpointed every
``flush_every`` questions. Re-running after a disconnect skips finished
configurations and finished questions.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ..retrieval.pipeline import HybridRetriever, RetrievalConfig
from ..schema import QAExample
from ..utils import Checkpoint, ensure_dir, load_json, save_json, stable_hash
from .retrieval_metrics import per_question_metrics

DEFAULT_KS = (1, 3, 5, 10)


def run_key(retriever: HybridRetriever, examples: Sequence[QAExample], cfg: RetrievalConfig, ks) -> str:
    return stable_hash(cfg.key, retriever.signature, sorted(e.qid for e in examples), list(ks), length=16)


def evaluate_config(
    retriever: HybridRetriever,
    examples: Sequence[QAExample],
    cfg: RetrievalConfig,
    out_dir: str | Path,
    ks: Sequence[int] = DEFAULT_KS,
    flush_every: int = 50,
    keep_rankings: int = 20,
    progress: bool = True,
    flush_reranker_every: int | None = None,
) -> dict:
    """Evaluate one config on examples with gold evidence (resumable).

    The result file is keyed by the config *and* the retriever signature
    and question set, so results are never reused across splits, encoders
    or stores.

    ``flush_reranker_every`` (default: same as ``flush_every``) sets how often
    the reranker score cache is written. That cache is one JSON file, so with
    many configs and a large corpus a rarely-written cache avoids rewriting a
    big file hundreds of times.
    """
    out_dir = ensure_dir(out_dir)
    exs = [e for e in examples if e.has_gold_evidence]
    key = run_key(retriever, exs, cfg, ks)
    final = out_dir / f"{key}.json"
    if final.exists():
        return load_json(final)
    ckpt = Checkpoint(out_dir / f"{key}.partial.json")
    unit_type = {u.unit_id: u.evidence_type for u in retriever.store.units}
    it = exs
    if progress:
        try:
            from tqdm.auto import tqdm

            it = tqdm(exs, desc=cfg.name or cfg.method, leave=False)
        except ImportError:
            pass
    flush_rr = flush_every if flush_reranker_every is None else flush_reranker_every
    pending = 0
    pending_rr = 0
    for ex in it:
        if ckpt.done(ex.qid):
            continue
        ranked = [u for u, _ in retriever.retrieve(ex, cfg)]
        m = per_question_metrics(ranked, ex.gold_evidence, unit_type, ks)
        m["top"] = ranked[:keep_rankings]
        ckpt.put(ex.qid, m, flush=False)
        pending += 1
        pending_rr += 1
        if pending >= flush_every:
            ckpt.flush()
            pending = 0
        if pending_rr >= flush_rr:
            if retriever.reranker is not None:
                retriever.reranker.flush()
            pending_rr = 0
    ckpt.flush()
    if retriever.reranker is not None:
        retriever.reranker.flush()

    per_q = {e.qid: ckpt.get(e.qid) for e in exs}
    metric_names = sorted({k for m in per_q.values() for k in m if k != "top"})
    summary = {
        k: float(np.nanmean([m.get(k, np.nan) for m in per_q.values()])) if per_q else float("nan")
        for k in metric_names
    }
    result = {
        "config": cfg.to_dict(),
        "name": cfg.name,
        "signature": retriever.signature,
        "n_questions": len(per_q),
        "summary": summary,
        "per_question": per_q,
    }
    save_json(result, final)
    ckpt.path.unlink(missing_ok=True)
    return result


def run_grid(
    retriever: HybridRetriever,
    examples: Sequence[QAExample],
    configs: Sequence[RetrievalConfig],
    out_dir: str | Path,
    ks: Sequence[int] = DEFAULT_KS,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Run every config (skipping finished ones); return a summary table."""
    results = {}
    for cfg in configs:
        res = evaluate_config(retriever, examples, cfg, out_dir, ks)
        results[cfg.name or cfg.key] = res
    rows = [{"config": name, "n": r["n_questions"], **r["summary"]} for name, r in results.items()]
    return pd.DataFrame(rows).set_index("config"), results


def tune_alpha(
    retriever: HybridRetriever,
    examples: Sequence[QAExample],
    base_cfg: RetrievalConfig,
    out_dir: str | Path,
    grid: Sequence[float] = tuple(np.round(np.linspace(0.0, 1.0, 11), 2)),
    metric: str = "recall@5",
) -> tuple[float, pd.DataFrame]:
    """Grid-search alpha for hybrid_minmax on tuning data (resumable).

    Ties are broken toward alpha = 0.5 (the most balanced fusion), so a
    plateau does not silently collapse the hybrid into a single retriever.
    Returns the best alpha and the full table, which should be reported
    alongside the choice.
    """
    if base_cfg.method != "hybrid_minmax":
        raise ValueError("alpha tuning applies to hybrid_minmax only")
    out_dir = ensure_dir(out_dir)
    base_key = replace(base_cfg, alpha=0.0, name="").key  # alpha is the searched variable
    tag = stable_hash(base_key, retriever.signature, sorted(e.qid for e in examples if e.has_gold_evidence))
    ckpt = Checkpoint(Path(out_dir) / f"alpha_search_{tag}.json")
    for a in grid:
        key = f"{float(a):.4f}"
        if ckpt.done(key):
            continue
        cfg = replace(base_cfg, alpha=float(a), name=f"alpha={float(a):.2f}")
        res = evaluate_config(retriever, examples, cfg, Path(out_dir) / "alpha_runs", progress=False)
        ckpt.put(key, res["summary"])
    table = pd.DataFrame({float(k): v for k, v in ckpt.state.items() if float(k) in {float(a) for a in grid}}).T
    table.index.name = "alpha"
    table = table.sort_index()
    top = table.index[np.isclose(table[metric], table[metric].max(), rtol=0, atol=1e-12)]
    best = float(min(top, key=lambda a: (abs(a - 0.5), a)))  # tie -> most balanced fusion
    save_json(
        {"best_alpha": best, "metric": metric, "signature": retriever.signature, "base_config": base_cfg.to_dict()},
        Path(out_dir) / f"best_alpha_{tag}.json",
    )
    return best, table


def compare_pair(
    res_a: dict, res_b: dict, metric: str, qids: Sequence[str] | None = None, n_boot: int = 10_000
) -> dict:
    """Paired bootstrap of mean(B - A) on ``metric`` over shared (or given) questions."""
    from .retrieval_metrics import paired_bootstrap

    pa, pb = res_a["per_question"], res_b["per_question"]
    common = sorted(set(pa) & set(pb) if qids is None else set(qids) & set(pa) & set(pb))
    a = [pa[q].get(metric, np.nan) for q in common]
    b = [pb[q].get(metric, np.nan) for q in common]
    return {"A": res_a.get("name"), "B": res_b.get("name"), "metric": metric, **paired_bootstrap(a, b, n_boot)}


def compare(
    results: dict[str, dict], baseline: str, metric: str, n_boot: int = 10_000, qids: Sequence[str] | None = None
) -> pd.DataFrame:
    """Paired bootstrap of each config against ``baseline`` on ``metric``."""
    rows = []
    for name, r in results.items():
        if name == baseline:
            continue
        rows.append({"config": name, **compare_pair(results[baseline], r, metric, qids, n_boot)})
    return pd.DataFrame(rows).set_index("config")


def metric_ci(result: dict, metric: str, qids: Sequence[str] | None = None, n_boot: int = 5000) -> tuple[float, float, float]:
    """(mean, ci_low, ci_high) of a metric over all or selected questions."""
    from .retrieval_metrics import bootstrap_mean_ci

    pq = result["per_question"]
    keys = pq.keys() if qids is None else [q for q in qids if q in pq]
    return bootstrap_mean_ci([pq[q].get(metric, np.nan) for q in keys], n_boot=n_boot)
