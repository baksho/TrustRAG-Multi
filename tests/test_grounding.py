import json

import numpy as np
import pytest

from stubs import HashEncoder, OverlapCrossEncoder
from trustrag.grounding import (
    EvidenceSet, SelectionConfig, build_messages, parse_output, per_question_table, run_generation,
    select_evidence, summarise, token_f1,
)
from trustrag.ingestion import build_qasper, normalize_paper
from trustrag.ingestion.topographrag import load_topographrag
from trustrag.offline import ExtractiveStubLLM, synthetic_qasper, synthetic_topographrag
from trustrag.retrieval import CrossEncoderReranker, DenseEncoder, HybridRetriever, RetrievalConfig
from trustrag.schema import EvidenceUnit
from trustrag.store import DocumentStore


def U(uid, text, typ="text", doc="d"):
    return EvidenceUnit(uid, doc, text, typ)


@pytest.fixture
def store():
    return DocumentStore([
        U("p0", "Earlier paragraph discussing the training procedure and the learning rate schedule in detail."),
        U("t1", "Table 2: accuracy of the baseline and the proposed model on three datasets.", "table"),
        U("p1", "The proposed model improves accuracy on all three datasets by a clear margin over the baseline."),
        U("p1dup", "the proposed model improves accuracy on all three datasets by a clear margin over the baseline!"),
        U("p2", " ".join(f"word{i}" for i in range(500))),
        U("f1", "Figure 3 shows the loss curve during training.", "figure"),
        U("p3", "A completely different paragraph about annotation guidelines and inter annotator agreement."),
    ])


def ranked(*ids):
    return [(u, 1.0 - 0.1 * i) for i, u in enumerate(ids)]


def test_dedupe_keeps_better_ranked_copy(store):
    es = select_evidence("q", ranked("p1", "p1dup", "p3"), store)
    assert es.unit_ids() == ["p1", "p3"]
    assert [d["reason"] for d in es.dropped] == ["duplicate"] and es.dropped[0]["unit_id"] == "p1dup"
    assert [i.tag for i in es.items] == ["E1", "E2"] and es.tag_to_unit() == {"E1": "p1", "E2": "p3"}


def test_bounds_and_truncation(store):
    es = select_evidence("q", ranked("p2", "p1", "p3"), store, SelectionConfig(max_words_per_unit=50, max_total_words=80))
    assert es.items[0].truncated and len(es.items[0].text.split()) == 50
    assert sum(len(i.text.split()) for i in es.items) <= 80
    assert len(select_evidence("q", ranked("p1", "p3", "p0", "t1"), store, SelectionConfig(max_units=2)).items) == 2
    # a unit that would leave no room is not added once the word budget is spent
    es = select_evidence("q", ranked("p2", "p1"), store, SelectionConfig(max_words_per_unit=200, max_total_words=200))
    assert es.unit_ids() == ["p2"]


def test_table_and_figure_get_preceding_text_context(store):
    es = select_evidence("q", ranked("t1", "f1", "p1"), store, SelectionConfig(context_words=5))
    t1, f1, p1 = es.items
    assert t1.context_unit_id == "p0" and t1.context == "learning rate schedule in detail."
    assert f1.context_unit_id == "p2" and f1.context == "word495 word496 word497 word498 word499"   # nearest text unit before it
    assert f1.context_unit_id != "p3"                                                                 # a later unit is never context
    assert p1.context == "" and p1.context_unit_id is None               # text units get no context
    assert "in detail." in t1.full_text and t1.full_text.endswith(t1.text)
    assert select_evidence("q", ranked("t1"), store, SelectionConfig(context_words=0)).items[0].context == ""


def test_first_unit_has_no_context_and_empty_units_are_skipped():
    s = DocumentStore([U("t0", "Table 1: results.", "table"), U("e", "   ..  "), U("p", "Some text here.")])
    es = select_evidence("q", ranked("e", "t0", "p"), s)
    assert es.unit_ids() == ["t0", "p"] and es.items[0].context == "" and es.dropped[0]["reason"] == "empty"


def test_evidence_set_roundtrip(store):
    es = select_evidence("q", ranked("t1", "p1", "p1dup"), store)
    assert EvidenceSet.from_dict(json.loads(json.dumps(es.to_dict()))) == es


def _es(store):
    return select_evidence("q", ranked("p1", "t1", "p3"), store)


def test_prompt_lists_every_tag_and_the_question(store):
    msgs = build_messages("Does it help?", _es(store))
    user = msgs[-1]["content"]
    for tag, typ in (("E1", "text"), ("E2", "table"), ("E3", "text")):
        assert f"[{tag}] ({typ})" in user
    assert "Question: Does it help?" in user and "Text just before it" in user   # the table's context
    assert msgs[0]["role"] == "system"


def test_parse_json_maps_tags_and_rejects_outside_tags(store):
    raw = ('Sure!\n```json\n{"answer": "Yes", "claims": [{"text": "It helps.", "evidence": ["E1", "e2", "E9"]},'
           ' {"text": "No source."}, {"claim": "Alt key.", "cites": "E3"}], "enough_evidence": true}\n```\nHope this helps.')
    ga = parse_output("q", raw, _es(store))
    assert ga.parse_status == "json" and ga.answer == "Yes" and ga.enough_evidence is True
    c0, c1, c2 = ga.claims
    assert c0["cites"] == ["p1", "t1"] and c0["invalid_tags"] == ["E9"]          # E9 is not in the set: rejected
    assert c1["cites"] == [] and c1["tags"] == []                                  # kept, flagged by having no citation
    assert c2["text"] == "Alt key." and c2["cites"] == ["p3"]


def test_parse_not_enough_evidence_and_odd_shapes(store):
    ga = parse_output("q", '{"answer": "Not answerable from the evidence", "claims": [], "enough_evidence": false}', _es(store))
    assert ga.parse_status == "json" and ga.claims == [] and ga.enough_evidence is False
    ga = parse_output("q", '{"answer": "x", "claims": ["Plain string claim [E2]"], "enough_evidence": "yes"}', _es(store))
    assert ga.claims[0]["cites"] == ["t1"] and ga.enough_evidence is None        # non-bool flag is not trusted
    assert parse_output("q", '{"answer": "x", "claims": "oops"}', _es(store)).parse_status in ("fallback", "failed")


def test_parse_fallback_and_failure(store):
    ga = parse_output("q", "- The model helps [E1].\n- It also helps [E2][E7]\n", _es(store))
    assert ga.parse_status == "fallback" and len(ga.claims) == 2
    assert ga.claims[0]["cites"] == ["p1"] and ga.claims[1]["cites"] == ["t1"] and ga.claims[1]["invalid_tags"] == ["E7"]
    assert "[E1]" not in ga.claims[0]["text"]
    assert parse_output("q", "", _es(store)).parse_status == "failed"
    assert parse_output("q", "   \n ", _es(store)).claims == []


def test_token_f1():
    assert token_f1("The cat sat", "a cat sat") == 1.0
    assert token_f1("dogs", "cat") == 0.0 and token_f1("", "") == 1.0 and token_f1("x", "") == 0.0
    assert token_f1("x y z w", "x y") == pytest.approx(2 * 0.5 * 1 / 1.5)
    assert token_f1("a b c d", "a b") == 0.5            # the article "a" is ignored, leaving "b c d" vs "b"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("topo")
    synthetic_topographrag(root, n_docs=6, seed=1)
    units, examples, _ = load_topographrag(root)
    st = DocumentStore(units)
    enc = DenseEncoder("hash", model=HashEncoder(dim=48))
    rr = CrossEncoderReranker("overlap", model=OverlapCrossEncoder(), cache_dir=tmp_path_factory.mktemp("rr"))
    retr = HybridRetriever(st, enc, tmp_path_factory.mktemp("cache"), reranker=rr)
    exs = examples[:12]
    retr.prepare(exs)
    return st, retr, exs


CFG = RetrievalConfig(method="hybrid_minmax", alpha=0.5, rerank=True, rerank_depth=20, name="t")


def test_end_to_end_resume_and_key_separation(world, tmp_path):
    st, retr, exs = world
    llm = ExtractiveStubLLM("good")
    run = run_generation("sys", exs, retr, CFG, SelectionConfig(), llm, tmp_path, progress=False, chunk=5)
    assert llm.calls == len(exs) and set(run.answers) == {e.qid for e in exs}
    assert all(a.parse_status == "json" and a.claims and a.claims[0]["cites"] for a in run.answers.values())
    assert all(set(c["cites"]) <= set(run.evidence[q].unit_ids()) for q, a in run.answers.items() for c in a.claims)
    again = ExtractiveStubLLM("good")
    run2 = run_generation("sys", exs, retr, CFG, SelectionConfig(), again, tmp_path, progress=False, chunk=5)
    assert again.calls == 0 and run2.key == run.key and run2.answers == run.answers            # fully resumed from disk
    other = ExtractiveStubLLM("bad_tag")
    run3 = run_generation("sys", exs, retr, CFG, SelectionConfig(), other, tmp_path, progress=False)
    assert run3.key != run.key and other.calls == len(exs)                                      # new generator -> new answers file
    run4 = run_generation("sys", exs, retr, CFG, SelectionConfig(max_units=3), ExtractiveStubLLM("good"), tmp_path, progress=False)
    assert run4.key != run.key and all(len(e.items) <= 3 for e in run4.evidence.values())
    assert len(list(tmp_path.glob("sys_evidence_*.json"))) == 2                                # one per selection config


def test_partial_checkpoint_resumes(world, tmp_path):
    st, retr, exs = world
    run_generation("p", exs[:5], retr, CFG, SelectionConfig(), ExtractiveStubLLM("good"), tmp_path, progress=False)
    llm = ExtractiveStubLLM("good")
    run_generation("p", exs[:5], retr, CFG, SelectionConfig(), llm, tmp_path, progress=False)
    assert llm.calls == 0
    # a different question list reuses nothing it does not have: only the new questions are generated
    llm2 = ExtractiveStubLLM("good")
    run_generation("p", exs[:8], retr, CFG, SelectionConfig(), llm2, tmp_path, progress=False)
    assert llm2.calls == 3


def test_summary_statistics(world, tmp_path):
    st, retr, exs = world
    good = run_generation("g", exs, retr, CFG, SelectionConfig(), ExtractiveStubLLM("good"), tmp_path, progress=False)
    s = summarise(per_question_table(good, exs, st))
    assert s["questions"] == len(exs) and s["parse_json"] == 1.0 and s["uncited_claim_rate"] == 0.0 and s["invalid_tag_rate"] == 0.0
    assert 0 <= s["gold_in_E"] <= 1 and s["E_units"] <= 8 and sum(s[f"E_share_{t}"] for t in ("text", "table", "figure")) == pytest.approx(1)
    bad = run_generation("b", exs, retr, CFG, SelectionConfig(), ExtractiveStubLLM("bad_tag"), tmp_path, progress=False)
    assert summarise(per_question_table(bad, exs, st))["invalid_tag_rate"] == pytest.approx(0.5)
    unc = run_generation("u", exs, retr, CFG, SelectionConfig(), ExtractiveStubLLM("uncited"), tmp_path, progress=False)
    assert summarise(per_question_table(unc, exs, st))["uncited_claim_rate"] == 1.0
    prose = run_generation("pr", exs, retr, CFG, SelectionConfig(), ExtractiveStubLLM("prose"), tmp_path, progress=False)
    assert summarise(per_question_table(prose, exs, st))["parse_fallback"] == 1.0
    junk = run_generation("j", exs, retr, CFG, SelectionConfig(), ExtractiveStubLLM("garbage"), tmp_path, progress=False)
    assert summarise(per_question_table(junk, exs, st))["parse_failed"] > 0


def test_text_only_index_has_no_visual_evidence(world, tmp_path):
    st, retr, exs = world
    cfg = RetrievalConfig(method="hybrid_minmax", alpha=0.5, rerank=True, rerank_depth=20, evidence_types=("text",))
    run = run_generation("txt", exs, retr, cfg, SelectionConfig(), ExtractiveStubLLM("good"), tmp_path, progress=False)
    assert all(i.evidence_type == "text" for e in run.evidence.values() for i in e.items)
    full = run_generation("all", exs, retr, CFG, SelectionConfig(), ExtractiveStubLLM("good"), tmp_path, progress=False)
    assert any(i.evidence_type != "text" for e in full.evidence.values() for i in e.items)


def test_hfchatllm_oom_backoff_and_order():
    """Out-of-memory handling: the batch is halved and retried, replies stay in input order, the smaller size is kept."""
    from trustrag.grounding.llm import HFChatLLM

    class Fake(HFChatLLM):
        def __init__(self):
            self.batch_size, self.calls = 8, []

        def _generate_chunk(self, chunk, max_new_tokens):
            self.calls.append(len(chunk))
            if len(chunk) > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 3 GiB")
            return [m[-1]["content"].upper() for m in chunk]

    f = Fake()
    batch = [[{"role": "user", "content": "x" * n}] for n in (30, 5, 20, 1, 40, 10, 2, 7)]
    out = f.generate(batch, 10)
    assert out == ["X" * n for n in (30, 5, 20, 1, 40, 10, 2, 7)]
    assert f.batch_size == 2 and max(f.calls[1:]) <= 4
    f2 = Fake()
    f2.batch_size = 1
    f2._generate_chunk = lambda c, n: (_ for _ in ()).throw(RuntimeError("CUDA out of memory"))
    import pytest
    with pytest.raises(RuntimeError, match="batch of one"):
        f2.generate([[{"role": "user", "content": "a"}]], 5)


def test_lazy_llm_loads_only_when_needed_and_releases():
    from trustrag.grounding import LazyHFChatLLM, hf_signature
    from trustrag.offline import ExtractiveStubLLM

    loaded = []

    class Inner:
        def __init__(self, **kw):
            self.batch_size = kw["batch_size"]
            loaded.append(self.batch_size)

        def generate(self, batch, max_new_tokens=400):
            return ["ok"] * len(batch)

    lazy = LazyHFChatLLM("some/model", load_in_4bit=True, batch_size=4, loader=lambda **kw: Inner(**kw))
    assert lazy.signature == hf_signature("some/model", None, True) and not lazy.loaded and loaded == []
    msgs = [[{"role": "user", "content": "hello"}]]
    lazy.generate(msgs, 5)
    lazy.generate(msgs, 5)
    assert loaded == [4] and lazy.loaded and lazy.loads == 1
    lazy.batch_size = 2
    lazy.release()
    assert not lazy.loaded
    lazy.generate(msgs, 5)
    assert loaded == [4, 2] and lazy.loads == 2


def test_resilient_run_survives_oom_and_resumes(tmp_path):
    """An out-of-memory error mid-run: model released, batch halved, restart skips the answers already on disk."""
    from trustrag.grounding import LazyHFChatLLM, SelectionConfig, run_generation_resilient
    from trustrag.offline import ExtractiveStubLLM, HashEncoder, synthetic_qasper
    from trustrag.ingestion import build_qasper, normalize_paper
    from trustrag.retrieval import DenseEncoder, HybridRetriever, RetrievalConfig
    from trustrag.store import DocumentStore

    papers = [normalize_paper(p) for p in synthetic_qasper(4, seed=1, prefix="r")]
    units, exs, _ = build_qasper(papers, include_headings=False)
    exs = [e for e in exs if e.has_gold_evidence][:10]
    retr = HybridRetriever(DocumentStore(units), DenseEncoder("hash", model=HashEncoder(dim=32)), tmp_path / "rc")
    retr.prepare(exs)
    cfg = RetrievalConfig(method="dense", rerank=False, name="A")
    calls = {"n": 0, "sizes": []}

    class Flaky(ExtractiveStubLLM):
        def __init__(self, **kw):
            super().__init__("good")
            self.batch_size = kw["batch_size"]

        def generate(self, batch, max_new_tokens=400):
            calls["n"] += 1
            calls["sizes"].append(self.batch_size)
            if calls["n"] == 3:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
            return super().generate(batch, max_new_tokens)

    llm = LazyHFChatLLM("some/model", batch_size=4, loader=lambda **kw: Flaky(**kw))
    msgs = []
    run = run_generation_resilient("t", exs, retr, cfg, SelectionConfig(), llm=llm, run_dir=tmp_path / "g", chunk=2,
                                   progress=False, log=msgs.append)
    assert len(run.answers) == len(exs) and all(a.parse_status == "json" for a in run.answers.values())
    assert llm.loads == 2 and llm.batch_size == 2 and len(msgs) == 1
    assert calls["n"] == 3 + (len(exs) - 4) // 2    # 2 chunks done before the failure are not redone
