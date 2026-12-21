import json
from collections import Counter

import pytest

from trustrag.ingestion.topographrag import (
    audit_topographrag,
    load_topographrag,
    split_documents,
    unit_id,
)
from trustrag.offline import synthetic_topographrag
from trustrag.store import DocumentStore


@pytest.fixture()
def topo(tmp_path):
    facts = synthetic_topographrag(tmp_path, n_docs=12, seed=1)
    units, examples, stats = load_topographrag(tmp_path)
    return tmp_path, facts, units, examples, stats


def test_loader_counts_and_exclusions(topo):
    _, facts, units, examples, stats = topo
    qids = {e.qid for e in examples}
    assert not (set(facts["excluded_qids"]) & qids)
    assert len(examples) == facts["n_questions_written"] - len(facts["excluded_qids"])
    assert stats["excluded_empty_gold"] == len(facts["excluded_qids"])
    assert stats["questions"] == len(examples) and stats["units"] == len(units)
    assert stats["documents"] == 12                      # the extra document has no questions and is not loaded
    assert not any(u.doc_id == "9999" for u in units)
    DocumentStore(units)                                  # unit ids are unique


def test_empty_units_dropped_and_ids_formatted(topo):
    _, _, units, _, stats = topo
    assert stats["empty_text"] == 1
    assert all(u.text.strip() for u in units)
    assert unit_id(100, 1, 23) == "d100-p1-l23"
    assert all(u.unit_id == f"d{u.doc_id}-p{u.page}-l{u.unit_id.split('-l')[1]}" for u in units)


def test_gold_is_deduplicated_and_resolves(topo):
    _, _, units, examples, _ = topo
    ids = {u.unit_id for u in units}
    syn = [e for e in examples if e.meta["question_type"] == "synthesis"]
    assert syn and all(len(e.gold_evidence[0]) == 2 for e in syn)  # three points, one repeated
    for e in examples:
        assert len(e.gold_evidence) == 1 and set(e.gold_evidence[0]) <= ids
        assert len(set(e.gold_evidence[0])) == len(e.gold_evidence[0])
        assert all(g.startswith(f"d{e.doc_id}-") for g in e.gold_evidence[0])


def test_types_and_flags_come_from_gold_units(topo):
    _, _, units, examples, stats = topo
    by_id = {u.unit_id: u for u in units}
    for e in examples:
        types = {by_id[g].evidence_type for g in e.gold_evidence[0]}
        assert set(e.meta["gold_types"]) == types
        assert e.meta["cross_modal"] == (len(types) > 1)
    assert stats["cross_modal_flag_disagreements"] == 1   # one bridge question flagged False with text+figure gold


def test_visual_text_modes(tmp_path):
    facts = synthetic_topographrag(tmp_path, n_docs=2, seed=0)
    target = facts["ocr_fallback_unit"]
    text = {}
    for mode in ("vlm", "ocr", "both"):
        units, _, _ = load_topographrag(tmp_path, visual_text=mode)
        text[mode] = {u.unit_id: u.text for u in units}
    assert text["vlm"][target] == "ocronly100" == text["ocr"][target] == text["both"][target]  # VLM empty -> OCR
    some = next(u for u in text["vlm"] if u not in (target,) and "-p0-" in u and "fact100f" in text["vlm"][u])
    assert "raw " not in text["vlm"][some] and text["ocr"][some].startswith("raw ")
    assert text["both"][some] == text["vlm"][some] + "\n" + text["ocr"][some]
    with pytest.raises(ValueError):
        load_topographrag(tmp_path, visual_text="image")


def test_unresolved_evidence_is_an_error(tmp_path):
    synthetic_topographrag(tmp_path, n_docs=2, seed=0, edge_cases=False)
    path = tmp_path / "annotations" / "benchmark.json"
    bench = json.loads(path.read_text())
    bench[0]["evidence_sources"][0]["layout_id"] = 99999
    path.write_text(json.dumps(bench))
    with pytest.raises(ValueError, match="do not resolve"):
        load_topographrag(tmp_path)


def test_duplicate_question_ids_rejected(tmp_path):
    synthetic_topographrag(tmp_path, n_docs=2, seed=0, edge_cases=False)
    path = tmp_path / "annotations" / "benchmark.json"
    bench = json.loads(path.read_text())
    bench[1]["sh_id"] = bench[0]["sh_id"]
    path.write_text(json.dumps(bench))
    with pytest.raises(ValueError, match="duplicate"):
        load_topographrag(tmp_path)


def test_split_documents_is_stratified_disjoint_deterministic():
    dom = {str(i): ["A", "B", "C"][i % 3] for i in range(30)}
    dom["lonely"] = "D"                                   # a domain with a single document stays in test
    tune, test = split_documents(dom, 0.25, seed=13)
    assert not set(tune) & set(test) and set(tune) | set(test) == set(dom)
    assert "lonely" in test
    assert Counter(dom[d] for d in tune) == {"A": 2, "B": 2, "C": 2}  # round(0.25 * 10) = 2 per domain
    assert split_documents(dom, 0.25, seed=13) == (tune, test)
    assert split_documents(dom, 0.25, seed=14)[0] != tune


def test_audit_numbers(topo):
    _, _, units, examples, stats = topo
    a = audit_topographrag(units, examples, stats)
    assert a["documents"] == 12 and a["questions"] == len(examples)
    assert sum(a["units_by_type"].values()) == len(units)
    assert a["gold_units_max"] == 2 and 1.0 <= a["gold_units_mean"] <= 2.0
