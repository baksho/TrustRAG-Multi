import random
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stubs import HashEncoder, OverlapCrossEncoder
from trustrag.evaluation import evaluate_config, tune_alpha
from trustrag.evaluation.robustness import (
    GridSpec,
    alpha_sweep_matrix,
    best_alpha,
    cell_name,
    consensus_alpha,
    draw_tuning_samples,
    run_dataset,
    tune_repeated,
)
from trustrag.ingestion.topographrag import load_topographrag, split_documents
from trustrag.offline import synthetic_topographrag
from trustrag.retrieval import CrossEncoderReranker, DenseEncoder, HybridRetriever, RetrievalConfig
from trustrag.store import DocumentStore

GRID = tuple(float(a) for a in np.round(np.linspace(0, 1, 11), 2))


@pytest.fixture(scope="module")
def topo(tmp_path_factory):
    root = tmp_path_factory.mktemp("topo")
    synthetic_topographrag(root, n_docs=12, seed=3)
    units, examples, _ = load_topographrag(root)
    return DocumentStore(units), examples


def test_phase1_tuning_sample_is_sample_zero():
    pool = [f"paper{i:04d}" for i in range(888)]
    reference = sorted(pool)
    random.Random(13).shuffle(reference)               # the Phase 1 procedure, written out literally
    samples = draw_tuning_samples(pool, 5, 300, 13)
    assert samples[0] == reference[:300]
    assert len({tuple(s) for s in samples}) == 5 and all(len(set(s)) == 300 for s in samples)
    assert draw_tuning_samples(list(reversed(pool)), 5, 300, 13) == samples   # input order does not matter


def test_identical_samples_warn_when_pool_is_small():
    with pytest.warns(UserWarning, match="identical"):
        s = draw_tuning_samples(["a", "b", "c"], 3, 5)
    assert s[0] == s[1] == s[2] == ["a", "b", "c"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        draw_tuning_samples(["a", "b", "c", "d"], 3, 2)


def test_best_and_consensus_alpha():
    assert best_alpha([0.5, 0.7, 0.7, 0.6], [0.0, 0.3, 0.6, 1.0]) == 0.6   # tie 0.3 vs 0.6 -> nearer 0.5
    assert best_alpha([0.2, 0.2, 0.2], [0.0, 0.5, 1.0]) == 0.5              # plateau -> balanced
    assert consensus_alpha([0.9, 0.9, 0.8, 1.0, 0.9], GRID) == 0.9
    assert consensus_alpha([0.8, 1.0], GRID) == 0.9
    assert consensus_alpha([0.2, 0.3], GRID) == 0.3                         # median .25 is a tie -> nearer 0.5
    assert consensus_alpha([0.7, 0.8], [0.0, 0.5, 1.0]) == 0.5              # median .75 ties .5/1.0 -> nearer 0.5


def test_tune_repeated_uses_only_sampled_documents():
    docs = ["a", "a", "b", "b"]
    grid = [0.0, 0.5, 1.0]
    m = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]], dtype=float)
    alphas, curves = tune_repeated(docs, m, [["a"], ["b"], ["a", "b"]], grid)
    assert alphas == [0.0, 1.0, 0.0]                   # both documents: curve (.5, 0, .5); tie 0.0/1.0 equally far from 0.5 -> lower
    assert curves.shape == (3, 3)
    with pytest.raises(ValueError):
        tune_repeated(docs, m, [["zzz"]], grid)


def _retriever(store, examples, name="enc-a", dim=64, reranker=None, tmp=None):
    r = HybridRetriever(store, DenseEncoder(name, model=HashEncoder(dim), prefixes=("", "")), tmp, reranker)
    r.prepare(examples)
    return r


def test_alpha_sweep_ranking_equals_retrieve(topo, tmp_path):
    store, examples = topo
    r = _retriever(store, examples, tmp=tmp_path)
    base = RetrievalConfig(method="hybrid_minmax")
    for ex in examples[:15]:
        sweep = r.retrieve_alpha_sweep(ex, base, GRID)
        for a in (0.0, 0.3, 0.7, 1.0):
            assert sweep[a] == [u for u, _ in r.retrieve(ex, replace(base, alpha=a))]
    with pytest.raises(ValueError):
        r.retrieve_alpha_sweep(examples[0], RetrievalConfig(method="dense"), GRID)


def test_sweep_matrix_picks_the_same_alpha_as_phase1_tuning_and_resumes(topo, tmp_path, monkeypatch):
    store, examples = topo
    spec = GridSpec(encoders=("enc-a",), rerankers=())
    r = _retriever(store, examples, tmp=tmp_path)
    qids, docs, matrix = alpha_sweep_matrix(r, examples, spec, tmp_path / "sw", progress=False)
    assert matrix.shape == (len(examples), 11) and np.isfinite(matrix).all()
    old_best, table = tune_alpha(r, examples, RetrievalConfig(method="hybrid_minmax"), tmp_path / "old",
                                 grid=GRID, metric="recall@5")
    np.testing.assert_allclose(matrix.mean(axis=0), table["recall@5"].to_numpy(), atol=1e-12)
    assert best_alpha(matrix.mean(axis=0), GRID) == old_best
    calls = []
    monkeypatch.setattr(HybridRetriever, "retrieve_alpha_sweep", lambda *a, **k: calls.append(1))
    again = alpha_sweep_matrix(r, examples, spec, tmp_path / "sw", progress=False)
    assert not calls and np.array_equal(again[2], matrix)


def test_set_reranker_changes_the_signature_and_result_key(topo, tmp_path):
    store, examples = topo
    r = _retriever(store, examples, tmp=tmp_path)
    sig0 = r.signature
    ra = CrossEncoderReranker("rr-a", model=OverlapCrossEncoder(), cache_dir=tmp_path)
    rb = CrossEncoderReranker("rr-b", model=OverlapCrossEncoder(), cache_dir=tmp_path)
    r.set_reranker(ra)
    sig_a = r.signature
    r.set_reranker(rb)
    assert sig0["reranker"] is None and sig_a["reranker"] == "rr-a" and r.signature["reranker"] == "rr-b"
    cfg = RetrievalConfig(method="dense", rerank=True)
    out = tmp_path / "runs"
    res_a = (r.set_reranker(ra), evaluate_config(r, examples[:5], cfg, out, progress=False))[1]
    res_b = (r.set_reranker(rb), evaluate_config(r, examples[:5], cfg, out, progress=False))[1]
    assert res_a["signature"]["reranker"] == "rr-a" and res_b["signature"]["reranker"] == "rr-b"
    assert len(list(out.glob("*.json"))) == 2          # two files, not one reused


def test_reranker_cache_flush_interval(topo, tmp_path):
    store, examples = topo
    rr = CrossEncoderReranker("rr-a", model=OverlapCrossEncoder(), cache_dir=tmp_path, flush_every=10**9)
    r = _retriever(store, examples, reranker=rr, tmp=tmp_path)
    flushes = []
    real = rr.flush
    rr.flush = lambda: (flushes.append(1), real())[1]
    cfg = RetrievalConfig(method="dense", rerank=True)
    evaluate_config(r, examples[:30], cfg, tmp_path / "a", flush_every=5, flush_reranker_every=1000, progress=False)
    assert len(flushes) == 1                           # only the final flush
    flushes.clear()
    cfg2 = RetrievalConfig(method="dense", rerank=True, rerank_depth=10)
    evaluate_config(r, examples[:30], cfg2, tmp_path / "b", flush_every=5, progress=False)
    assert len(flushes) >= 6                           # default: every 5 questions


def test_shared_bm25_must_match_parameters(topo, tmp_path):
    store, _ = topo
    r1 = HybridRetriever(store, None, tmp_path)
    r2 = HybridRetriever(store, None, tmp_path, bm25=r1.bm25)
    assert r2.bm25 is r1.bm25
    with pytest.raises(ValueError):
        HybridRetriever(store, None, tmp_path, bm25_k1=2.0, bm25=r1.bm25)


def _factories(enc_log, rr_log):
    def make_encoder(name):
        enc = HashEncoder(dim=48 + 16 * len(enc_log))
        enc_log.append(enc)
        return DenseEncoder(name, model=enc, prefixes=("", ""))

    def make_reranker(name, cache_dir):
        m = OverlapCrossEncoder()
        rr_log.append(m)
        return CrossEncoderReranker(name, model=m, cache_dir=cache_dir, flush_every=25)

    return make_encoder, make_reranker


def test_run_dataset_end_to_end_and_resumable(topo, tmp_path):
    store, examples = topo
    dom = {}
    for e in examples:
        dom[e.doc_id] = e.domain
    tune_docs, test_docs = split_documents(dom, 0.25, seed=13)
    tune_ex = [e for e in examples if e.doc_id in set(tune_docs)]
    test_ex = [e for e in examples if e.doc_id in set(test_docs)]
    spec = GridSpec(encoders=("enc-a", "enc-b"), rerankers=("rr-a", "rr-b"), n_tune_samples=3, tune_size=2,
                    n_boot=300, rerank_depth=10)
    enc_log, rr_log = [], []
    me, mr = _factories(enc_log, rr_log)
    run = run_dataset("syn", store, tune_ex, test_ex, tune_docs, spec, me, mr, tmp_path, verbose=False)

    # BM25 (x3 reranker settings) + 2 encoders x (dense, hybrid, rrf) x 3 reranker settings (+ sensitivity cells)
    base = {c for c in run.results if "@" not in c[1]}
    assert len(base) == 3 + 2 * 3 * 3
    assert {e.doc_id for e in test_ex} == set(run.doc_of.values())
    assert not set(run.doc_of) & {e.qid for e in tune_ex}                 # nothing from the tuning pool is evaluated
    for enc in spec.encoders:
        t = run.tuning[enc]
        assert len(t["alphas"]) == 3 and t["consensus"] in GRID
        assert run.results[(enc, "hybrid", "none")]["config"]["alpha"] == t["consensus"]

    summary = run.summary_table()
    assert len(summary) == len(base) and {"recall@5", "recall@5_ci_low", "recall@5_ci_high", "n_documents"} <= set(summary)
    assert (summary["recall@5_ci_low"] <= summary["recall@5"] + 1e-9).all()
    assert (summary["recall@5"] <= summary["recall@5_ci_high"] + 1e-9).all()
    assert (summary["n_documents"] == len(test_docs)).all()

    primary = run.primary_family()
    assert len(primary) == 4                                              # 2 encoders x 2 rerankers
    assert (primary["p_holm"] >= primary["p"] - 1e-12).all()
    row = primary.iloc[0]
    a = run.results[("enc-a", "dense", "rr-a")]["summary"]["recall@5"]
    b = run.results[("enc-a", "hybrid", "rr-a")]["summary"]["recall@5"]
    assert row["diff"] == pytest.approx(b - a)
    fams = run.secondary_families()
    assert [len(v) for v in fams.values()] == [2, 4, 2]
    assert len(run.tuning_table()) == 2 and set(run.sensitivity_table()["used"]) <= {True, False}

    # reranking can only reorder the first `rerank_depth` candidates: recall at k >= depth is unchanged
    for enc in spec.encoders:
        d0 = run.results[(enc, "dense", "none")]["per_question"]
        d1 = run.results[(enc, "dense", "rr-a")]["per_question"]
        assert all(d0[q]["recall@10"] == pytest.approx(d1[q]["recall@10"]) for q in d0)

    # second run: nothing is encoded or scored again, results identical
    n_enc = [e.n_encoded for e in enc_log]
    n_rr = [m.n_pairs for m in rr_log]
    me2, mr2 = _factories(enc_log2 := [], rr_log2 := [])
    run2 = run_dataset("syn", store, tune_ex, test_ex, tune_docs, spec, me2, mr2, tmp_path, verbose=False)
    assert all(e.n_encoded == 0 for e in enc_log2) and all(m.n_pairs == 0 for m in rr_log2)
    assert n_enc and n_rr and sum(n_enc) > 0 and sum(n_rr) > 0
    pd.testing.assert_frame_equal(run.summary_table(), run2.summary_table())
    assert run2.tuning["enc-a"]["alphas"] == run.tuning["enc-a"]["alphas"]


def test_overlapping_tuning_and_test_documents_rejected(topo, tmp_path):
    store, examples = topo
    spec = GridSpec(encoders=("enc-a",), rerankers=(), n_tune_samples=1, tune_size=2)
    me, mr = _factories([], [])
    docs = sorted({e.doc_id for e in examples})
    with pytest.raises(ValueError, match="overlap"):
        run_dataset("bad", store, examples, examples, docs[:3], spec, me, mr, tmp_path, verbose=False)


def test_gridspec_validation():
    with pytest.raises(ValueError):
        GridSpec(encoders=("a",), rerankers=(), metric="recall")
    with pytest.raises(ValueError):
        GridSpec(encoders=("a",), rerankers=(), metric="recall@7")
    with pytest.raises(ValueError):
        GridSpec(encoders=("a", "a"), rerankers=())
    assert cell_name(("e", "hybrid", "r")) == "e | Hybrid (convex) | + r"
