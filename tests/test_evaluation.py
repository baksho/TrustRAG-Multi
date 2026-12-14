import math

import numpy as np
import pytest

from stubs import HashEncoder, OverlapCrossEncoder
from test_retrieval import _store_and_examples
from trustrag.evaluation import (
    citation_recall_at_k,
    compare,
    evaluate_config,
    full_recall_at_k,
    hit_at_k,
    mrr,
    ndcg_at_k,
    paired_bootstrap,
    recall_by_type,
    run_grid,
    tune_alpha,
)
from trustrag.retrieval import CrossEncoderReranker, DenseEncoder, HybridRetriever, RetrievalConfig
from trustrag.utils import load_json

RANKED = ["a", "b", "c", "d", "e"]
GOLD = [["b", "e"], ["c"]]       # two annotators


def test_metrics_by_hand():
    assert citation_recall_at_k(RANKED, GOLD, 2) == 0.5      # ann1: 1/2, ann2: 0/1
    assert citation_recall_at_k(RANKED, GOLD, 3) == 1.0      # ann2 fully covered
    assert full_recall_at_k(RANKED, GOLD, 2) == 0.0
    assert full_recall_at_k(RANKED, GOLD, 3) == 1.0
    assert hit_at_k(RANKED, GOLD, 1) == 0.0 and hit_at_k(RANKED, GOLD, 2) == 1.0
    assert mrr(RANKED, GOLD) == 0.5
    ann1 = (1 / math.log2(3) + 1 / math.log2(6)) / (1 + 1 / math.log2(3))
    ann2 = (1 / math.log2(4)) / 1.0
    assert ndcg_at_k(RANKED, GOLD, 5) == pytest.approx(max(ann1, ann2))
    assert math.isnan(citation_recall_at_k(RANKED, [[]], 3))
    types = {"a": "text", "b": "text", "c": "table", "d": "text", "e": "figure"}
    assert recall_by_type(RANKED, GOLD, types, 2) == {"figure": 0.0, "table": 0.0, "text": 1.0}
    assert recall_by_type(RANKED, GOLD, types, 5) == {"figure": 1.0, "table": 1.0, "text": 1.0}


def test_paired_bootstrap():
    rng = np.random.default_rng(1)
    a = rng.random(300)
    r = paired_bootstrap(a, a + 0.1, n_boot=2000)
    assert r["diff"] == pytest.approx(0.1) and r["ci_low"] == pytest.approx(0.1) and r["p"] < 0.01
    noise = paired_bootstrap(a, a + rng.normal(0, 0.3, 300) * 0, n_boot=500)
    assert noise["p"] == 1.0
    nan = paired_bootstrap([np.nan, 1.0], [0.0, 2.0], n_boot=100)
    assert nan["n"] == 1 and nan["diff"] == 1.0


def _retriever(tmp_path, rerank_model=None):
    store, exs = _store_and_examples()
    rr = CrossEncoderReranker("stub-ce", model=rerank_model, cache_dir=tmp_path) if rerank_model else None
    r = HybridRetriever(store, DenseEncoder("stub", model=HashEncoder()), tmp_path, reranker=rr)
    r.prepare(exs)
    return r, exs


def test_evaluate_config_resumes_and_keys(tmp_path, monkeypatch):
    r, exs = _retriever(tmp_path)
    cfg = RetrievalConfig(method="bm25", name="bm25")
    out = tmp_path / "res"

    # simulate a disconnect after the first question
    calls = {"n": 0}
    orig = r.retrieve

    def flaky(ex, c, top_k=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return orig(ex, c, top_k)

    monkeypatch.setattr(r, "retrieve", flaky)
    with pytest.raises(KeyboardInterrupt):
        evaluate_config(r, exs, cfg, out, flush_every=1, progress=False)
    partial = list(out.glob("*.partial.json"))
    assert len(partial) == 1 and len(load_json(partial[0])) == 1

    monkeypatch.setattr(r, "retrieve", orig)
    calls["n"] = 0
    counted = {"n": 0}

    def counting(ex, c, top_k=None):
        counted["n"] += 1
        return orig(ex, c, top_k)

    monkeypatch.setattr(r, "retrieve", counting)
    res = evaluate_config(r, exs, cfg, out, progress=False)
    assert counted["n"] == 1                       # only the unfinished question
    assert res["n_questions"] == 2 and not list(out.glob("*.partial.json"))
    assert res["per_question"]["q2"]["recall@1"] == 1.0
    evaluate_config(r, exs, cfg, out, progress=False)
    assert counted["n"] == 1                       # fully cached now

    # a different question set must not reuse the cached result
    res_sub = evaluate_config(r, exs[:1], cfg, out, progress=False)
    assert res_sub["n_questions"] == 1 and counted["n"] == 2


def test_grid_alpha_and_compare(tmp_path):
    r, exs = _retriever(tmp_path, rerank_model=OverlapCrossEncoder())
    cfgs = [
        RetrievalConfig(method="dense", name="dense"),
        RetrievalConfig(method="bm25", name="bm25"),
        RetrievalConfig(method="hybrid_rrf", name="rrf"),
        RetrievalConfig(method="hybrid_minmax", alpha=0.5, rerank=True, name="minmax+rr"),
    ]
    table, results = run_grid(r, exs, cfgs, tmp_path / "grid")
    assert list(table.index) == ["dense", "bm25", "rrf", "minmax+rr"]
    assert set(["recall@1", "mrr", "ndcg@10", "recall@1_text"]) <= set(table.columns)
    assert ((table["recall@10"] >= table["recall@1"] - 1e-12)).all()
    best, atable = tune_alpha(r, exs, RetrievalConfig(method="hybrid_minmax"), tmp_path / "alpha",
                              grid=[0.0, 0.5, 1.0])
    assert best in (0.0, 0.5, 1.0) and list(atable.index) == [0.0, 0.5, 1.0]
    assert atable.loc[best, "recall@5"] == atable["recall@5"].max()
    cmp = compare(results, "dense", "recall@1", n_boot=200)
    assert set(cmp.index) == {"bm25", "rrf", "minmax+rr"} and (cmp["n"] == 2).all()
    with pytest.raises(ValueError):
        tune_alpha(r, exs, RetrievalConfig(method="bm25"), tmp_path / "alpha")


def test_metric_ci_and_subset_compare(tmp_path):
    from trustrag.evaluation import compare_pair, metric_ci

    r, exs = _retriever(tmp_path)
    a = evaluate_config(r, exs, RetrievalConfig(method="bm25", name="a"), tmp_path / "x", progress=False)
    b = evaluate_config(r, exs, RetrievalConfig(method="dense", name="b"), tmp_path / "x", progress=False)
    m, lo, hi = metric_ci(a, "recall@1")
    assert lo <= m <= hi
    sub = compare_pair(a, b, "recall@1", qids=["q2"], n_boot=100)
    assert sub["n"] == 1 and sub["A"] == "a" and sub["B"] == "b"


def test_synthetic_end_to_end(tmp_path):
    from trustrag.ingestion import build_qasper, mapping_rate, normalize_paper
    from trustrag.offline import HashEncoder, synthetic_qasper
    from trustrag.store import DocumentStore

    papers = [normalize_paper(p) for p in synthetic_qasper(6, seed=3, prefix="tr")]
    units, exs, stats = build_qasper(papers)
    assert mapping_rate(stats) == 1.0 and all(e.qid.startswith("tr-") for e in exs)
    store = DocumentStore(units)
    r = HybridRetriever(store, DenseEncoder("stub", model=HashEncoder()), tmp_path)
    r.prepare(exs)
    res = evaluate_config(r, exs, RetrievalConfig(method="hybrid_minmax"), tmp_path / "e", progress=False)
    assert res["summary"]["recall@10"] > 0.5      # questions overlap their gold evidence
    assert "recall@10_table" in res["summary"]


def test_alpha_tie_breaks_toward_balanced(tmp_path, monkeypatch):
    import trustrag.evaluation.runner as runner

    r, exs = _retriever(tmp_path)
    fake = {0.0: 1.0, 0.25: 1.0, 0.75: 1.0, 1.0: 0.5}
    monkeypatch.setattr(runner, "evaluate_config",
                        lambda ret, ex, cfg, out, **kw: {"summary": {"recall@5": fake[cfg.alpha]}})
    best, table = tune_alpha(r, exs, RetrievalConfig(method="hybrid_minmax"), tmp_path / "t",
                             grid=[0.0, 0.25, 0.75, 1.0])
    assert best == 0.25                     # 0.25 and 0.75 equally balanced -> smaller
