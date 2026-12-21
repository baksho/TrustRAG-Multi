"""Re-score a finished Phase 1 run under the current QASPER loader, without re-running retrieval.

Why: the evidence loader was fixed after the first real run (section headings, false-positive
"contained" matches). Only questions whose gold evidence changed need new numbers, and their
metrics depend only on the saved rankings (the run stores the top-20 per question).

What it does
  1. Rebuilds gold evidence with the current loader and finds the questions whose gold changed.
  2. VALIDATES the method: recomputes every k<=10 metric from the saved top-20 under the run's
     *old* gold and requires an exact match with the stored values.
  3. Replays the notebook's tables/figures on the unmodified results and requires the CSVs to match
     the run's own CSVs (``--check``).
  4. Re-scores the changed questions and writes corrected tables and serif figures to ``--out``.

MRR depends on the full ranking: if a re-scored question has no gold unit in the saved top-20 its
MRR is only bounded (0 <= RR <= 1/21); such cases are counted in the report.

Usage::

    python scripts/rescore_phase1.py --run-dir /path/to/phase1 \\
        --test-parquet test.parquet --train-parquet train.parquet --out results/phase1 [--check]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustrag.evaluation import compare_pair, metric_ci  # noqa: E402
from trustrag.evaluation.plots import alpha_curve, grouped_bars  # noqa: E402
from trustrag.evaluation.retrieval_metrics import per_question_metrics  # noqa: E402
from trustrag.ingestion import build_qasper, load_qasper_papers, mapping_report, normalize_paper  # noqa: E402
from trustrag.utils import save_json  # noqa: E402

KS = (1, 3, 5, 10)
METRIC = "recall@5"
SEED, TUNE_MAX_PAPERS = 13, 300
COLS = ["recall@1", "recall@3", "recall@5", "recall@10", "full_recall@10", "mrr", "ndcg@10"]
# notebook label -> the ``name`` stored in the result file
LABELS = {
    "BM25": "BM25", "BM25 + rerank": "BM25 + rerank", "Dense": "Dense", "Dense + rerank": "Dense + rerank",
    "Hybrid-RRF": "Hybrid-RRF", "Hybrid-RRF + rerank": "Hybrid-RRF + rerank",
    "Hybrid-MinMax": "Hybrid-MinMax", "Hybrid-MinMax + rerank": "Hybrid-MinMax + rerank",
    "Baseline A (dense, text-only)": "Baseline A", "Baseline B (hybrid+rerank, text-only)": "Baseline B",
    "Dense + rerank, text-only": "Dense + rerank, text-only",
}
METHODS = ["BM25", "Dense", "Hybrid-RRF", "Hybrid-MinMax"]
PAIRS = {
    "Dense": ("Baseline A (dense, text-only)", "Dense"),
    "Dense + rerank": ("Dense + rerank, text-only", "Dense + rerank"),
    "Hybrid-MinMax + rerank": ("Baseline B (hybrid+rerank, text-only)", "Hybrid-MinMax + rerank"),
}
TRUSTRAG = "TrustRAG (hybrid+rerank, multimodal)"
DENSE_MODELS = ["BAAI/bge-small-en-v1.5", "intfloat/e5-small-v2", "sentence-transformers/all-MiniLM-L6-v2"]


# --------------------------------------------------------------------------- I/O
def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def _load_papers(split: str, parquet: str | None, max_papers: int | None) -> list[dict]:
    if parquet:
        import pyarrow.parquet as pq

        papers = [normalize_paper(r) for r in pq.read_table(parquet).to_pylist()]
    else:
        papers = load_qasper_papers(split)
    papers = sorted(papers, key=lambda p: p["id"])
    if max_papers is not None and len(papers) > max_papers:  # same sampling as the notebook
        random.Random(SEED).shuffle(papers)
        papers = sorted(papers[:max_papers], key=lambda p: p["id"])
    return papers


def _norm_gold(gold) -> list[tuple]:
    return sorted(tuple(sorted(g)) for g in gold if len(g) > 0)


# --------------------------------------------------------------------------- re-scoring
def _summary(per_q: dict) -> dict:
    names = sorted({k for m in per_q.values() for k in m if k != "top"})
    return {k: float(np.nanmean([m.get(k, np.nan) for m in per_q.values()])) if per_q else float("nan") for k in names}


def validate_method(results: dict[str, dict], old_gold: dict, unit_type: dict) -> dict:
    """Recompute every metric from the saved top-k under the OLD gold and compare with the stored ones."""
    worst, n_rank, mrr_tail, mrr_unexplained = 0.0, 0, 0, 0
    for res in results.values():
        for qid, m in res["per_question"].items():
            new = per_question_metrics(m["top"], old_gold[qid], unit_type, KS)
            n_rank += 1
            for k, v in new.items():
                s = m.get(k)
                if k == "mrr":
                    if abs(v - s) > 1e-12:
                        if v == 0.0 and 0 < s <= 1 / 21 + 1e-12:
                            mrr_tail += 1  # first gold deeper than the saved top-20
                        else:
                            mrr_unexplained += 1
                    continue
                if isinstance(v, float) and math.isnan(v) and isinstance(s, float) and math.isnan(s):
                    continue
                worst = max(worst, 1.0 if s is None else abs(v - s))  # a metric missing from the stored run is a failure
    return {"rankings_checked": n_rank, "max_abs_diff_k_le_10_metrics": worst,
            "mrr_differs_only_because_first_gold_beyond_top20": mrr_tail, "mrr_unexplained": mrr_unexplained}


def rescore(res: dict, old_gold: dict, new_gold: dict, unit_type: dict) -> tuple[dict, dict]:
    """Return (corrected result, report). Unchanged questions keep their stored metrics verbatim."""
    per_q, changed, tail, dropped = {}, [], 0, []
    for qid, m in res["per_question"].items():
        if _norm_gold(old_gold[qid]) == _norm_gold(new_gold[qid]):
            per_q[qid] = m
            continue
        if not any(new_gold[qid]):
            dropped.append(qid)
            continue
        nm = per_question_metrics(m["top"], new_gold[qid], unit_type, KS)
        union = {u for g in new_gold[qid] for u in g}
        if not (union & set(m["top"])) and nm["mrr"] == 0.0:
            tail += 1  # MRR only bounded: first gold is below rank 20
        nm["top"] = m["top"]
        per_q[qid] = nm
        changed.append(qid)
    out = dict(res, per_question=per_q, n_questions=len(per_q), summary=_summary(per_q))
    return out, {"changed": changed, "dropped": dropped, "mrr_bounded": tail}


# --------------------------------------------------------------------------- tables (mirror notebook cells)
def build_tables(results: dict[str, dict], dense_other: dict[str, dict], float_qids: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    summary = pd.DataFrame({k: v["summary"] for k, v in results.items()}).T[COLS]
    summary.insert(0, "n", [results[k]["n_questions"] for k in summary.index])
    out["test_summary"] = summary
    out["dense_models_test"] = pd.DataFrame({m: r["summary"] for m, r in dense_other.items()}).T[COLS]

    rq2 = []
    for label in METHODS:
        for suffix in ("", " + rerank"):
            name = label + suffix
            if name != "Dense":
                rq2.append({"comparison": f"{name}  vs  Dense", **compare_pair(results["Dense"], results[name], METRIC)})
        if label != "Dense":
            rq2.append({"comparison": f"{label} + rerank  vs  {label}",
                        **compare_pair(results[label], results[label + " + rerank"], METRIC)})
    out["rq2_tests"] = pd.DataFrame(rq2).set_index("comparison")[["metric", "diff", "ci_low", "ci_high", "p", "n"]]

    rq1 = []
    for label, (text_only, multi) in PAIRS.items():
        for subset, qids in (("all questions", None), ("gold includes table/figure", float_qids)):
            rq1.append({"method": label, "subset": subset, **compare_pair(results[text_only], results[multi], METRIC, qids=qids)})
    out["rq1_tests"] = pd.DataFrame(rq1).set_index(["method", "subset"])[["diff", "ci_low", "ci_high", "p", "n"]]
    out["rq1_per_type_recall"] = pd.DataFrame(
        {k: {t: results[k]["summary"].get(f"{METRIC}_{t}", np.nan) for t in ("text", "table", "figure")}
         for k in [n for p in PAIRS.values() for n in p]}).T

    out["baseline_tests"] = pd.DataFrame([
        {"comparison": "TrustRAG vs Baseline A", **compare_pair(results["Baseline A (dense, text-only)"], results[TRUSTRAG], METRIC)},
        {"comparison": "TrustRAG vs Baseline B", **compare_pair(results["Baseline B (hybrid+rerank, text-only)"], results[TRUSTRAG], METRIC)},
        {"comparison": "Baseline B vs Baseline A", **compare_pair(results["Baseline A (dense, text-only)"], results["Baseline B (hybrid+rerank, text-only)"], METRIC)},
    ]).set_index("comparison")[["metric", "diff", "ci_low", "ci_high", "p", "n"]]
    return out


def draw_figures(results: dict[str, dict], float_qids: list[str], eval_split: str, out_dir: Path) -> None:
    series = {"first stage": [metric_ci(results[m], METRIC) for m in METHODS],
              "+ cross-encoder reranker": [metric_ci(results[m + " + rerank"], METRIC) for m in METHODS]}
    grouped_bars(METHODS, series, f"RQ2 — citation {METRIC} on QASPER {eval_split} (95% CI)", f"citation {METRIC}",
                 out_dir / "rq2_retrieval.png")
    groups = list(PAIRS)
    series = {"text-only index": [metric_ci(results[PAIRS[g][0]], METRIC, float_qids) for g in groups],
              "multimodal index": [metric_ci(results[PAIRS[g][1]], METRIC, float_qids) for g in groups]}
    grouped_bars(groups, series, f"RQ1 — citation {METRIC}, questions needing a table/figure (n={len(float_qids)})",
                 f"citation {METRIC}", out_dir / "rq1_multimodal.png")


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="the notebook's RUN_DIR (contains results/, questions_*.jsonl, ...)")
    ap.add_argument("--test-parquet"), ap.add_argument("--train-parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="also replay the UNMODIFIED results and compare with the run's CSVs")
    args = ap.parse_args()
    run, out = Path(args.run_dir), Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # ---- test split: gold, units, results
    q_old = {q["qid"]: q for q in _jsonl(run / "questions_test.jsonl")}
    q_order = [q["qid"] for q in _jsonl(run / "questions_test.jsonl")]
    unit_type = {u["unit_id"]: u["evidence_type"] for u in _jsonl(run / "units_test.jsonl")}
    units, examples, stats = build_qasper(_load_papers("test", args.test_parquet, None))
    assert [(u.unit_id, u.text, u.evidence_type) for u in units] == \
        [(u["unit_id"], u["text"], u["evidence_type"]) for u in _jsonl(run / "units_test.jsonl")], \
        "the store built by the current loader differs from the run's store: re-run the notebook instead"
    new_gold = {e.qid: e.gold_evidence for e in examples}
    old_gold = {qid: q["gold_evidence"] for qid, q in q_old.items()}

    raw = {}
    for f in sorted((run / "results" / "test").glob("*.json")):
        j = json.load(open(f))
        raw[j["name"] + "||" + j["signature"]["encoder"] + "||" + ",".join(j["config"]["evidence_types"])] = j
    by_label = {}
    for label, name in LABELS.items():
        by_label[label] = next(j for j in raw.values() if j["name"] == name and j["signature"]["encoder"] == _best_dense(run))
    by_label[TRUSTRAG] = by_label["Hybrid-MinMax + rerank"]
    best = _best_dense(run)
    other = {m: next(j for j in raw.values() if j["name"] == m) for m in DENSE_MODELS if m != best}
    dense_other = {m: (by_label["Dense"] if m == best else other[m]) for m in DENSE_MODELS}

    report["method_validation"] = validate_method(raw, old_gold, unit_type)
    print("method validation:", report["method_validation"])
    assert report["method_validation"]["max_abs_diff_k_le_10_metrics"] == 0.0
    assert report["method_validation"]["mrr_unexplained"] == 0

    def float_qids_for(gold: dict) -> list[str]:
        return [qid for qid in q_order if any(gold[qid]) and
                any(unit_type[u] != "text" for g in gold[qid] for u in g)]

    # ---- optional replay of the unmodified results
    if args.check:
        tabs = build_tables(by_label, dense_other, float_qids_for(old_gold))
        worst = {}
        for name, df in tabs.items():
            ref = pd.read_csv(run / "results" / f"{name}.csv", index_col=list(range(df.index.nlevels)))
            num = df.select_dtypes("number").columns
            diff = float(np.nanmax(np.abs(df[num].to_numpy(dtype=float) - ref[num].to_numpy(dtype=float))))
            worst[name] = diff
        report["replay_vs_run_csvs_max_abs_diff"] = worst
        print("replay of unmodified results vs the run's own CSVs (max |diff|):", worst)
        assert max(worst.values()) < 1e-9, "replay does not reproduce the run's tables"

    # ---- corrected results
    corrected, reports = {}, {}
    for label, res in by_label.items():
        if label == TRUSTRAG:
            continue
        corrected[label], reports[label] = rescore(res, old_gold, new_gold, unit_type)
    corrected[TRUSTRAG] = corrected["Hybrid-MinMax + rerank"]
    corrected_other = {m: (corrected["Dense"] if m == best else rescore(dense_other[m], old_gold, new_gold, unit_type)[0])
                       for m in DENSE_MODELS}
    changed_q = sorted({q for r in reports.values() for q in r["changed"]})
    report["changed_questions"] = changed_q
    report["dropped_questions"] = sorted({q for r in reports.values() for q in r["dropped"]})
    report["mrr_bounded_cases"] = sum(r["mrr_bounded"] for r in reports.values())
    fq = float_qids_for(new_gold)
    report["float_qids_changed"] = sorted(set(fq) ^ set(float_qids_for(old_gold)))
    tabs = build_tables(corrected, corrected_other, fq)
    for name, df in tabs.items():
        df.to_csv(out / f"{name}.csv")
    draw_figures(corrected, fq, "test", out / "figures")

    # ---- tuning split (selection): unchanged gold => unchanged selection; verify rather than assume
    tq = {q["qid"]: q for q in _jsonl(run / "questions_train.jsonl")}
    _, t_examples, t_stats = build_qasper(_load_papers("train", args.train_parquet, TUNE_MAX_PAPERS))
    t_new = {e.qid: e.gold_evidence for e in t_examples}
    report["tuning_split_questions_with_changed_gold"] = sum(
        _norm_gold(tq[q]["gold_evidence"]) != _norm_gold(t_new[q]) for q in tq)
    for name in ("dense_model_selection", "alpha_search"):
        pd.read_csv(run / "results" / f"{name}.csv", index_col=0).to_csv(out / f"{name}.csv")
    sel = json.load(open(run / "results" / "selected.json"))
    save_json(sel, out / "selected.json")
    a = pd.read_csv(run / "results" / "alpha_search.csv", index_col=0)
    alpha_curve(list(a.index), list(a[METRIC]), sel["alpha"], METRIC,
                f"Fusion weight search (train, {sel['dense_model'].split('/')[-1]})", out / "figures" / "alpha_search.png")

    n_papers = len({u.doc_id for u in units})
    rep_t = mapping_report(stats)
    report["evidence_mapping"] = {
        "test": {**rep_t, "papers": n_papers, "units": len(units),
                 "questions": len(examples), "with_gold": sum(e.has_gold_evidence for e in examples)},
        "tuning_train_sample": mapping_report(t_stats),
    }
    save_json(report, out / "rescoring_report.json")
    print(json.dumps({k: v for k, v in report.items() if k != "evidence_mapping"}, indent=1)[:1800])


def _best_dense(run: Path) -> str:
    return json.load(open(run / "results" / "selected.json"))["dense_model"]


if __name__ == "__main__":
    main()
