import math
from collections import Counter

import numpy as np
import pytest

from stubs import HashEncoder, OverlapCrossEncoder
from trustrag.retrieval import (
    BM25Index,
    CrossEncoderReranker,
    DenseEncoder,
    HybridRetriever,
    RetrievalConfig,
    cached_encode,
    convex_fusion,
    minmax,
    rrf_fusion,
    tokenize,
)
from trustrag.retrieval.dense import default_prefixes
from trustrag.schema import EvidenceUnit, QAExample
from trustrag.store import DocumentStore

CORPUS = [
    "the calibration of neural networks is studied",
    "transformers use attention over tokens",
    "calibration error ece measures reliability calibration",
    "retrieval augmented generation with evidence",
    "bananas are yellow",
]


def naive_bm25(texts, query, k1=1.2, b=0.75):
    docs = [tokenize(t) for t in texts]
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / n
    df = Counter(t for d in docs for t in set(d))
    out = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for t in tokenize(query):
            if t not in df:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avgdl))
        out.append(s)
    return np.array(out)


def test_bm25_matches_reference_and_subsets():
    idx = BM25Index(CORPUS)
    for q in ["calibration error", "attention tokens transformers", "unknownword", "calibration calibration"]:
        np.testing.assert_allclose(idx.scores(q), naive_bm25(CORPUS, q), rtol=1e-6)
    full = idx.scores("calibration reliability")
    np.testing.assert_allclose(idx.scores("calibration reliability", [4, 2, 0]), full[[4, 2, 0]])
    assert np.argmax(full) == 2
    assert idx.scores("bananas", [])  .shape == (0,)


def test_minmax_and_convex_fusion():
    np.testing.assert_allclose(minmax(np.array([2.0, 4.0, 3.0])), [0, 1, 0.5], atol=1e-9)
    dense = np.array([0.9, 0.1, 0.5, 0.2])
    bm25 = np.array([0.0, 8.0, 4.0, 1.0])
    pool, fused = convex_fusion(dense, bm25, alpha=1.0, k=2)
    assert list(pool) == [0, 1, 2]                       # top-2 dense {0,2} ∪ top-2 bm25 {1,2}
    np.testing.assert_allclose(fused, minmax(dense[pool]))
    pool, fused = convex_fusion(dense, bm25, alpha=0.0, k=2)
    np.testing.assert_allclose(fused, minmax(bm25[pool]))
    pool, fused = convex_fusion(dense, bm25, alpha=0.5, k=10)
    expected = 0.5 * minmax(dense) + 0.5 * minmax(bm25)
    np.testing.assert_allclose(fused, expected)
    with pytest.raises(ValueError):
        convex_fusion(dense, bm25, alpha=1.5, k=2)


def test_rrf_by_hand():
    dense = np.array([0.9, 0.1, 0.5])   # ranks 1, 3, 2
    bm25 = np.array([1.0, 3.0, 2.0])    # ranks 3, 1, 2
    pool, fused = rrf_fusion(dense, bm25, k=3, k_rrf=60)
    np.testing.assert_allclose(fused, [1 / 61 + 1 / 63, 1 / 63 + 1 / 61, 2 / 62])


def test_default_prefixes():
    assert default_prefixes("intfloat/e5-small-v2") == ("query: ", "passage: ")
    assert default_prefixes("BAAI/bge-small-en-v1.5")[0].startswith("Represent this sentence")
    assert default_prefixes("sentence-transformers/all-MiniLM-L6-v2") == ("", "")


def test_cached_encode_resumes(tmp_path):
    texts = [f"text number {i}" for i in range(10)]
    enc = HashEncoder()
    fn = lambda t: enc.encode(t, normalize_embeddings=True)
    a = cached_encode(texts, fn, tmp_path / "c", shard_size=3, progress=False)
    assert a.shape == (10, 256) and enc.n_encoded == 10
    # simulate a disconnect that lost the last shard
    (tmp_path / "c" / "shard_00002.npy").unlink()
    b = cached_encode(texts, fn, tmp_path / "c", shard_size=3, progress=False)
    assert enc.n_encoded == 13            # only shard 2 (3 texts) recomputed
    np.testing.assert_allclose(a, b)
    with pytest.raises(RuntimeError):
        cached_encode(texts[:5], fn, tmp_path / "c", shard_size=3, progress=False)


def _store_and_examples():
    units = [
        EvidenceUnit("A::0", "A", "We measure calibration error with ECE on held out data."),
        EvidenceUnit("A::1", "A", "The dataset contains 1200 widgets from factories."),
        EvidenceUnit("A::2", "A", "Table 1: Calibration error per model.", "table"),
        EvidenceUnit("A::3", "A", "Figure 1: Reliability diagram.", "figure"),
        EvidenceUnit("B::0", "B", "Calibration error of transformers is large."),
        EvidenceUnit("B::1", "B", "Bananas and widgets."),
    ]
    exs = [
        QAExample("q1", "A", "What is the calibration error?", "scientific", gold_evidence=[["A::0", "A::2"]]),
        QAExample("q2", "A", "How many widgets?", "scientific", gold_evidence=[["A::1"]]),
    ]
    return DocumentStore(units), exs


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid_minmax", "hybrid_rrf"])
def test_pipeline_scopes_and_types(tmp_path, method):
    store, exs = _store_and_examples()
    r = HybridRetriever(store, DenseEncoder("stub", model=HashEncoder()), tmp_path)
    r.prepare(exs)
    cfg = RetrievalConfig(method=method, k_candidates=2)
    ranked = r.retrieve(exs[0], cfg)
    ids = [u for u, _ in ranked]
    assert sorted(ids) == ["A::0", "A::1", "A::2", "A::3"]          # whole document scope, no dupes
    assert ids[0] in {"A::0", "A::2"}
    text_only = [u for u, _ in r.retrieve(exs[0], RetrievalConfig(method=method, evidence_types=("text",)))]
    assert sorted(text_only) == ["A::0", "A::1"]
    corpus = [u for u, _ in r.retrieve(exs[0], RetrievalConfig(method=method, scope="corpus"))]
    assert len(corpus) == 6
    assert len(r.retrieve(exs[0], cfg, top_k=2)) == 2


def test_hybrid_pool_then_rest_has_nan_scores(tmp_path):
    store, exs = _store_and_examples()
    r = HybridRetriever(store, DenseEncoder("stub", model=HashEncoder()), tmp_path)
    r.prepare(exs)
    ranked = r.retrieve(exs[0], RetrievalConfig(method="hybrid_minmax", k_candidates=1))
    scores = [s for _, s in ranked]
    n_pool = sum(not math.isnan(s) for s in scores)
    assert 1 <= n_pool <= 2 and all(math.isnan(s) for s in scores[n_pool:])
    assert scores[:n_pool] == sorted(scores[:n_pool], reverse=True)


def test_rerank_and_cache(tmp_path):
    store, exs = _store_and_examples()
    ce = OverlapCrossEncoder()
    rr = CrossEncoderReranker("stub-ce", model=ce, cache_dir=tmp_path, flush_every=1)
    r = HybridRetriever(store, None, tmp_path, reranker=rr)
    cfg = RetrievalConfig(method="bm25", rerank=True, rerank_depth=3)
    ranked = r.retrieve(exs[0], cfg)
    assert len(ranked) == 4
    head_scores = [s for _, s in ranked[:3]]
    assert head_scores == sorted(head_scores, reverse=True)
    n = ce.n_pairs
    r.retrieve(exs[0], cfg)
    assert ce.n_pairs == n                                  # served from cache
    # a fresh reranker reads the persisted cache
    rr2 = CrossEncoderReranker("stub-ce", model=OverlapCrossEncoder(), cache_dir=tmp_path)
    r2 = HybridRetriever(store, None, tmp_path, reranker=rr2)
    assert r2.retrieve(exs[0], cfg) == ranked and rr2.model.n_pairs == 0
    with pytest.raises(RuntimeError):
        HybridRetriever(store, None, tmp_path).retrieve(exs[0], RetrievalConfig(method="dense"))
