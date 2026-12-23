"""Why does bge-reranker-base lower recall on QASPER? Tests, on a sample of test questions.

    python scripts/diagnose_reranker.py --out results/robustness/bge_diagnosis --n 150

Setting: QASPER test questions with gold evidence, a random sample (seed 0), retrieval within the paper
by BM25 (no encoder), the top 30 candidates reranked by two models. Stages:
  1. score  : every (question, candidate) pair with both rerankers; cached per question in scores.json
              (resumable; this is the slow part, about 1 s per question and model on a GPU-less machine).
  2. analyse: tests that change one thing at a time and need only the cached scores.
Tests (all citation recall@5, the project's metric):
  - baseline recall@5 of BM25 alone and of each reranker on top of it
  - ties, truncation (share of pairs above the model's max length), length of gold vs candidate units
  - abstract bias: recall after removing every abstract unit from the candidates
  - lexical agreement: Spearman correlation of each reranker's scores with the BM25 order
  - rank mixing: reranker rank mixed with BM25 rank, weight 1 (reranker only) to 0 (BM25 only)
  - failure cases: questions where bge is worse than ms-marco, with the gold unit and bge's first choice
Writes summary.json, per_question.csv and failures.md next to scores.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np

from trustrag.evaluation.retrieval_metrics import citation_recall_at_k
from trustrag.ingestion import build_qasper, load_qasper_papers
from trustrag.retrieval import HybridRetriever, RetrievalConfig
from trustrag.store import DocumentStore

MODELS = {"ms": "cross-encoder/ms-marco-MiniLM-L6-v2", "bge": "BAAI/bge-reranker-base"}
DEPTH = 30


def mixed_order(scores: np.ndarray, lam: float) -> np.ndarray:
    """Candidate indices, best first, ranking by lam * (rank under `scores`) + (1 - lam) * (BM25 position).

    Candidates arrive in BM25 order, so the BM25 rank is the position. lam = 1 is the reranker alone,
    lam = 0 is BM25 alone. Ties keep BM25 order.
    """
    n = len(scores)
    rank = np.argsort(np.argsort(-np.asarray(scores, float), kind="stable"), kind="stable")
    return np.argsort(lam * rank + (1 - lam) * np.arange(n), kind="stable")


def sample_questions(root: str | None, n: int, seed: int = 0):
    papers = sorted(load_qasper_papers("test"), key=lambda p: p["id"])
    units, examples, _ = build_qasper(papers, include_headings=False)
    examples = [e for e in examples if e.has_gold_evidence]
    random.Random(seed).shuffle(examples)
    return units, examples[:n]


def score_pairs(out: Path, store, examples, cands) -> dict:
    """{model key: {qid: [score per candidate]}}, cached in out/scores.json and extended where missing."""
    path = out / "scores.json"
    scores = json.loads(path.read_text()) if path.exists() else {}
    from sentence_transformers import CrossEncoder

    for key, name in MODELS.items():
        have = scores.setdefault(key, {})
        todo = [e for e in examples if e.qid not in have]
        if not todo and key + "_pair_tokens" in scores:
            continue
        model = CrossEncoder(name, device=None)
        for i, e in enumerate(todo):
            pairs = [(e.question, store[u].text) for u in cands[e.qid]]
            have[e.qid] = [float(x) for x in np.asarray(
                model.predict(pairs, batch_size=32, show_progress_bar=False)).reshape(-1)]
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                path.write_text(json.dumps(scores))
                print(f"{key}: {i + 1}/{len(todo)}", flush=True)
        scores[key + "_max_length"] = int(model.max_length)
        scores[key + "_pair_tokens"] = [
            len(model.tokenizer(e.question, store[u].text)["input_ids"])
            for e in examples[:50] for u in cands[e.qid]]
        path.write_text(json.dumps(scores))
    return scores


def analyse(out: Path, store, examples, cands, scores) -> dict:
    from scipy.stats import spearmanr

    def rec(e, order):
        return citation_recall_at_k([cands[e.qid][i] for i in order], e.gold_evidence, 5)

    def recall(key, keep=None, lam=1.0):
        vals = []
        for e in examples:
            s = np.array(scores[key][e.qid]) if key else -np.arange(len(cands[e.qid]), dtype=float)
            order = mixed_order(s, lam)
            if keep is not None:
                order = [i for i in order if keep(store[cands[e.qid][i]])]
            vals.append(rec(e, order))
        return float(np.nanmean(vals))

    is_abstract = lambda u: "abstract" in (u.section or "").lower()
    summary: dict = {"n_questions": len(examples), "rerank_depth": DEPTH, "first_stage": "BM25 (within paper)",
                     "models": MODELS}
    summary["recall@5"] = {"bm25_only": recall(None), "ms": recall("ms"), "bge": recall("bge")}
    summary["ties_in_bge_scores"] = int(sum(len(set(v)) < len(v) for v in scores["bge"].values()))
    for k in MODELS:
        toks = np.array(scores[k + "_pair_tokens"])
        summary[f"share_pairs_over_max_length_{k}"] = float((toks > scores[k + "_max_length"]).mean())
    words = lambda u: len(store[u].text.split())
    summary["mean_words"] = {
        "gold": float(np.mean([words(u) for e in examples for g in e.gold_evidence for u in g if u in store])),
        "candidates": float(np.mean([words(u) for e in examples for u in cands[e.qid]]))}
    summary["gold_in_top30_share"] = float(np.mean(
        [any(u in cands[e.qid] for g in e.gold_evidence for u in g) for e in examples]))
    summary["drop_abstract_recall@5"] = {k: recall(k, keep=lambda u: not is_abstract(u)) for k in MODELS}
    summary["spearman_with_bm25_order"] = {
        k: float(np.nanmean([spearmanr(-np.arange(len(scores[k][e.qid])), scores[k][e.qid]).correlation
                             for e in examples])) for k in MODELS}
    summary["rank_mix_recall@5"] = {
        k: {str(lam): recall(k, lam=lam) for lam in (1.0, 0.75, 0.5, 0.25, 0.0)} for k in MODELS}
    summary["bge_first_choice_is_abstract"] = int(sum(
        is_abstract(store[cands[e.qid][int(np.argmax(scores["bge"][e.qid]))]]) for e in examples))
    summary["ms_first_choice_is_abstract"] = int(sum(
        is_abstract(store[cands[e.qid][int(np.argmax(scores["ms"][e.qid]))]]) for e in examples))
    summary["gold_is_abstract"] = int(sum(is_abstract(store[u]) for e in examples
                                          for g in e.gold_evidence[:1] for u in g))

    rows, fails = [], []
    for e in examples:
        r = {k: rec(e, np.argsort(-np.array(scores[k][e.qid]), kind="stable")) for k in MODELS}
        r["bm25"] = rec(e, range(len(cands[e.qid])))
        rows.append({"qid": e.qid, "question": e.question, **{f"recall@5_{k}": v for k, v in r.items()}})
        if r["bge"] < r["ms"]:
            fails.append(e)
    summary["questions_bge_worse_than_ms"] = len(fails)
    summary["questions_bge_better_than_ms"] = int(sum(
        row["recall@5_bge"] > row["recall@5_ms"] for row in rows))

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["# Questions where bge-reranker-base is worse than ms-marco (first 8)\n"]
    for e in fails[:8]:
        ids = cands[e.qid]
        order = np.argsort(-np.array(scores["bge"][e.qid]), kind="stable")
        gold = {u for g in e.gold_evidence for u in g}
        gi = [i for i, u in enumerate(ids) if u in gold]
        lines.append(f"## {e.question}\n")
        if gi:
            i = gi[0]
            lines.append(f"- gold (BM25 position {i}, bge rank {list(order).index(i)}, bge score "
                         f"{scores['bge'][e.qid][i]:.3f}): {store[ids[i]].text[:300]!r}")
        t = int(order[0])
        lines.append(f"- bge first choice (section {store[ids[t]].section!r}, BM25 position {t}, bge score "
                     f"{scores['bge'][e.qid][t]:.3f}): {store[ids[t]].text[:300]!r}\n")
    (out / "failures.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/robustness/bge_diagnosis")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--analyse-only", action="store_true", help="skip scoring; needs out/scores.json")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    units, examples = sample_questions(None, a.n)
    store = DocumentStore(units)
    retr = HybridRetriever(store, None, out / "cache")
    cfg = RetrievalConfig(method="bm25", k_candidates=50, rerank=False, rerank_depth=DEPTH)
    cands = {e.qid: [u for u, _ in retr.retrieve(e, cfg)[:DEPTH]] for e in examples}
    scores = (json.loads((out / "scores.json").read_text()) if a.analyse_only
              else score_pairs(out, store, examples, cands))
    summary = analyse(out, store, examples, cands, scores)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
