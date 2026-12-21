"""Audit how QASPER gold evidence maps to evidence units, and what headings change.

Reports, per split and for ``include_headings`` in {False, True}:

* the evidence-mapping accounting (mapped / failed / heading-excluded);
* a BM25 sensitivity check (no models needed): citation recall@k with and
  without section headings as retrievable units, on all questions, on the
  questions whose gold evidence includes a heading, and on the others.

Usage (from the repository root)::

    python scripts/audit_qasper_mapping.py --split test --out results/qasper_mapping_audit_test.json
    python scripts/audit_qasper_mapping.py --split dev --json-path qasper-dev-v0.3.json
    python scripts/audit_qasper_mapping.py --parquet test.parquet   # local copy of the HF Parquet file (needs pyarrow)
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustrag.evaluation import evaluate_config  # noqa: E402
from trustrag.evaluation.retrieval_metrics import bootstrap_mean_ci  # noqa: E402
from trustrag.ingestion import build_qasper, load_qasper_papers, mapping_report, normalize_paper  # noqa: E402
from trustrag.retrieval import HybridRetriever, RetrievalConfig  # noqa: E402
from trustrag.store import DocumentStore  # noqa: E402
from trustrag.utils import save_json  # noqa: E402

METRICS = ("recall@1", "recall@5", "recall@10", "ndcg@10")


def _bm25_per_question(units, examples, tmp: Path, tag: str) -> dict[str, dict]:
    store = DocumentStore(units)
    retriever = HybridRetriever(store, None, tmp / "cache")
    res = evaluate_config(retriever, examples, RetrievalConfig(method="bm25", name=tag),
                          tmp / tag, ks=(1, 3, 5, 10), progress=False)
    return res["per_question"]


def _mean_ci(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    m, lo, hi = bootstrap_mean_ci(np.asarray(vals, dtype=float))
    return {"n": len(vals), "mean": float(m), "lo": float(lo), "hi": float(hi)}


def audit(papers: list[dict], with_retrieval: bool = True) -> dict:
    out: dict = {"mapping": {}, "bm25_sensitivity": {}}
    built = {}
    for inc in (False, True):
        units, examples, stats = build_qasper(papers, include_headings=inc)
        built[inc] = (units, examples)
        out["mapping"]["headings_in_store" if inc else "headings_excluded"] = {
            **mapping_report(stats),
            "units": len(units),
            "questions": len(examples),
            "questions_with_gold": sum(e.has_gold_evidence for e in examples),
            "text_contained": stats.get("text_contained", 0),
            "text_fuzzy": stats.get("text_fuzzy", 0),
        }
    if not with_retrieval:
        return out

    heading_qids = {e.qid for e in built[False][1] if e.meta.get("heading_evidence")}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        a = _bm25_per_question(*built[False], td, "A")
        b = _bm25_per_question(*built[True], td, "B")
    for m in METRICS:
        # (1) questions whose gold is identical in both settings: pure cost of the extra heading units
        same = [q for q in a if q in b and q not in heading_qids]
        # (2) questions with a heading in their gold: A scores paragraphs only, B also needs the heading
        hq = [q for q in b if q in heading_qids]
        out["bm25_sensitivity"][m] = {
            "no_heading_gold__headings_excluded": _mean_ci([a[q][m] for q in same]),
            "no_heading_gold__headings_in_store": _mean_ci([b[q][m] for q in same]),
            "no_heading_gold__paired_diff": _mean_ci([b[q][m] - a[q][m] for q in same]),
            "heading_gold__paragraph_gold_only": _mean_ci([a[q][m] for q in hq if q in a]),
            "heading_gold__full_gold_with_headings": _mean_ci([b[q][m] for q in hq]),
        }
    return out


def _fmt(d: dict) -> str:
    return f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}] (n={d['n']})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", help="train | validation | test (HF) or dev (raw JSON)")
    ap.add_argument("--json-path", default=None, help="raw QASPER JSON instead of the HuggingFace Hub")
    ap.add_argument("--parquet", default=None, help="local QASPER Parquet file (HF refs/convert/parquet layout)")
    ap.add_argument("--max-papers", type=int, default=None)
    ap.add_argument("--no-retrieval", action="store_true", help="mapping accounting only")
    ap.add_argument("--out", default=None, help="write the audit as JSON")
    args = ap.parse_args()

    if args.parquet:
        import pyarrow.parquet as pq

        papers = [normalize_paper(r) for r in pq.read_table(args.parquet).to_pylist()]
        args.split = Path(args.parquet).stem
    else:
        papers = load_qasper_papers(args.split, json_path=args.json_path)
    papers = sorted(papers, key=lambda p: p["id"])
    if args.max_papers:
        papers = papers[: args.max_papers]
    res = audit(papers, with_retrieval=not args.no_retrieval)
    res["split"], res["papers"] = args.split, len(papers)

    print(f"\nQASPER {args.split}: {len(papers)} papers")
    for name, r in res["mapping"].items():
        print(f"\n[{name}] units={r['units']} questions={r['questions']} with_gold={r['questions_with_gold']}")
        print(f"  evidence strings={r['evidence_strings']} mapped={r['mapped']} unmatched={r['unmatched']} "
              f"heading_excluded={r['heading_excluded']}")
        print(f"  mapping_rate={r['mapping_rate']:.4f}  incl. headings={r['mapping_rate_incl_headings']:.4f}  "
              f"contained={r['text_contained']} fuzzy={r['text_fuzzy']}")
        print(f"  questions with heading evidence={r['questions_with_heading_evidence']} "
              f"(only heading evidence: {r['questions_only_heading_evidence']})")
    for m, d in res.get("bm25_sensitivity", {}).items():
        print(f"\nBM25 {m}")
        for k, v in d.items():
            print(f"  {k:40s} {_fmt(v)}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        save_json(res, args.out)
        print("\nwrote", args.out)


if __name__ == "__main__":
    main()
