"""Audit TopoGraphRAG-Bench as loaded by this repo, before any model is run.

    python scripts/audit_topographrag.py --root data/topographrag --out results/robustness/topographrag_audit.json

Prints and saves: corpus and question counts, how many questions were excluded
because a needed unit has no text, how often the annotation flags disagree with
the gold units, how many gold units are long (a word-count proxy for text that
an encoder will cut off), and a BM25-only recall@5 on the test documents.
BM25 needs no model, so this runs anywhere; it is a sanity check of the data
and the loader, not a result of the study.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trustrag.evaluation.retrieval_metrics import per_question_metrics
from trustrag.evaluation.stats import cluster_bootstrap_mean_ci
from trustrag.ingestion.topographrag import (
    audit_topographrag,
    fetch_topographrag,
    load_topographrag,
    split_documents,
)
from trustrag.retrieval import HybridRetriever, RetrievalConfig
from trustrag.store import DocumentStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/topographrag")
    ap.add_argument("--out", default="results/robustness/topographrag_audit.json")
    ap.add_argument("--visual-text", default="vlm", choices=["vlm", "ocr", "both"])
    ap.add_argument("--no-bm25", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    if not (root / "loaded_info.json").exists():
        fetch_topographrag(root)
    units, examples, stats = load_topographrag(root, visual_text=args.visual_text)
    audit = audit_topographrag(units, examples, stats)

    audit["note_long_units"] = ("Word counts are a proxy: roughly 1.3 word pieces per word, so 200 words is about 256 "
                                "tokens (the MiniLM limit) and 380 words about 512 tokens (the e5/bge limit).")

    domains = {e.doc_id: e.domain for e in examples}
    tune_docs, test_docs = split_documents(domains, 0.25, 13)
    audit["split"] = {"tune_documents": len(tune_docs), "test_documents": len(test_docs),
                      "test_questions": sum(e.doc_id in set(test_docs) for e in examples)}

    if not args.no_bm25:
        store = DocumentStore(units)
        r = HybridRetriever(store, None, "/tmp/trustrag_audit")
        cfg = RetrievalConfig(method="bm25")
        unit_type = {u.unit_id: u.evidence_type for u in units}
        test = [e for e in examples if e.doc_id in set(test_docs)]
        vals = [per_question_metrics([u for u, _ in r.retrieve(e, cfg)], e.gold_evidence, unit_type, (5,))["recall@5"]
                for e in test]
        ci = cluster_bootstrap_mean_ci(vals, [e.doc_id for e in test], 10_000, 0)
        visual = [i for i, e in enumerate(test) if set(e.meta["gold_types"]) & {"figure", "table"}]
        ci_v = cluster_bootstrap_mean_ci([vals[i] for i in visual], [test[i].doc_id for i in visual], 10_000, 0)
        audit["bm25_preview_recall@5_test"] = {
            "all_questions": ci, "questions_needing_figure_or_table": ci_v,
            "note": "BM25 only, within one document, test split. A sanity check of data and loader, not a study result."}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
