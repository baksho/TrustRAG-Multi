import json

import pytest

from conftest import to_hf_columnar
from trustrag.ingestion import build_qasper, load_qasper_papers, mapping_rate, normalize_paper
from trustrag.ingestion.pdf_parser import linearize_table, parse_pdf
from trustrag.store import DocumentStore


def _check(units, examples, stats):
    store = DocumentStore(units)
    # abstract + 3 unique non-empty paragraphs + 2 floats (duplicate & empty dropped)
    assert len(store) == 6
    assert store.type_counts() == {"text": 4, "table": 1, "figure": 1}
    ex = {e.qid: e for e in examples}

    q1 = ex["q1"]
    assert q1.gold_evidence[0] == ["P1::s0p1"]
    # whitespace-differing text matches; float maps to the table unit
    assert q1.gold_evidence[1] == ["P1::s0p1", "P1::f0"]
    assert q1.answers == ["1,200 widgets", "1200"]
    assert not q1.unanswerable

    q2 = ex["q2"]
    assert q2.unanswerable and q2.gold_evidence == [] and not q2.has_gold_evidence

    q3 = ex["q3"]  # caption missing final period -> fuzzy match to the figure
    assert q3.gold_evidence == [["P1::f1"]]
    assert q3.answers == ["Yes"]
    assert store["P1::f1"].evidence_type == "figure"

    assert mapping_rate(stats) == 1.0
    assert stats["questions"] == 3


def test_raw_json_layout(tmp_path, raw_paper):
    path = tmp_path / "qasper.json"
    path.write_text(json.dumps({"P1": raw_paper}))
    papers = load_qasper_papers(json_path=str(path))
    _check(*build_qasper(papers))


def test_hf_columnar_layout(raw_paper):
    papers = [normalize_paper(to_hf_columnar("P1", raw_paper))]
    _check(*build_qasper(papers))


def test_unmatched_evidence_is_counted(raw_paper):
    raw_paper["qas"][0]["answers"][0]["answer"]["evidence"] = ["Completely unrelated sentence about cats."]
    units, examples, stats = build_qasper([normalize_paper(dict(raw_paper, id="P1"))])
    assert stats["text_unmatched"] == 1
    assert mapping_rate(stats) < 1.0


def test_linearize_table():
    assert linearize_table([["a", None], ["1", " 2\n x"], [None, None]]) == "a | \n1 | 2 x"
    # an all-empty column is dropped; ragged rows are padded
    assert linearize_table([["h1", "", "h2"], ["1", None, "2"], ["3"]]) == "h1 | h2\n1 | 2\n3 | "
    assert linearize_table([[None], [""]]) == ""


def test_parse_pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Introduction paragraph about widgets and calibration.")
    # table with ruling lines
    x0, y0, cw, rh = 72, 120, 120, 20
    data = [["Factory", "Count"], ["A", "400"], ["B", "800"]]
    for r in range(4):
        page.draw_line((x0, y0 + r * rh), (x0 + 2 * cw, y0 + r * rh))
    for c in range(3):
        page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + 3 * rh))
    for r, row in enumerate(data):
        for c, cell in enumerate(row):
            page.insert_text((x0 + c * cw + 4, y0 + r * rh + 14), cell)
    page.insert_text((72, y0 + 3 * rh + 18), "Table 1: Widget counts per factory.")
    # raster image + caption
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(72, 260, 172, 360), pixmap=pix)
    page.insert_text((72, 380), "Figure 2: A grey square.")
    path = tmp_path / "t.pdf"
    doc.save(path)

    units = parse_pdf(path, doc_id="D")
    by_type = {}
    for u in units:
        by_type.setdefault(u.evidence_type, []).append(u)
    assert len(by_type["table"]) == 1
    t = by_type["table"][0]
    assert t.text.startswith("Table 1: Widget counts per factory.")
    assert "Factory | Count" in t.text and "B | 800" in t.text
    assert len(by_type["figure"]) == 1
    assert by_type["figure"][0].text == "Figure 2: A grey square."
    texts = [u.text for u in by_type["text"]]
    assert any("Introduction paragraph" in s for s in texts)
    # captions and table cells must not be duplicated as text units
    assert not any(s.startswith(("Table 1", "Figure 2")) for s in texts)
    assert not any("800" in s for s in texts)
    assert all(u.page == 1 for u in units)
    DocumentStore(units)  # ids unique


# --------------------------------------------------------------------------- #
# Section-heading evidence (QASPER marks headings as evidence on real data)
# --------------------------------------------------------------------------- #
from collections import Counter  # noqa: E402

from trustrag.ingestion import mapping_report  # noqa: E402
from trustrag.ingestion.qasper import _match_evidence, _norm  # noqa: E402
from trustrag.schema import EvidenceUnit  # noqa: E402


def _with_heading_evidence(raw_paper):
    # annotator 1 cites a paragraph *and* the "Results" heading
    raw_paper["qas"][0]["answers"][0]["answer"]["evidence"].append("Results")
    return normalize_paper(dict(raw_paper, id="P1"))


def test_heading_evidence_is_excluded_by_default_and_reported(raw_paper):
    units, examples, stats = build_qasper([_with_heading_evidence(raw_paper)])
    ex = {e.qid: e for e in examples}
    assert ex["q1"].gold_evidence[0] == ["P1::s0p1"]            # paragraph kept, heading not gold
    assert ex["q1"].meta["heading_evidence"] == ["Results"]
    assert stats["heading_excluded"] == 1
    assert stats.get("text_unmatched", 0) == 0                  # a heading is not a matching failure
    assert mapping_rate(stats) == 1.0
    rep = mapping_report(stats)
    assert rep["heading_excluded"] == 1 and rep["mapping_rate_incl_headings"] < 1.0
    assert rep["questions_with_heading_evidence"] == 1 and rep["questions_only_heading_evidence"] == 0
    assert not any(u.meta.get("kind") == "heading" for u in units)


def test_include_headings_makes_them_units_and_gold(raw_paper):
    units, examples, stats = build_qasper([_with_heading_evidence(raw_paper)], include_headings=True)
    heads = {u.unit_id: u for u in units if u.meta.get("kind") == "heading"}
    assert set(heads) == {"P1::h0", "P1::h1"}                   # Introduction, Results
    assert heads["P1::h1"].text == "Results" and heads["P1::h1"].evidence_type == "text"
    ex = {e.qid: e for e in examples}
    assert ex["q1"].gold_evidence[0] == ["P1::s0p1", "P1::h1"]
    assert "heading_evidence" not in ex["q1"].meta
    assert stats["heading_exact"] == 1 and stats.get("heading_excluded", 0) == 0
    assert mapping_report(stats)["mapping_rate_incl_headings"] == 1.0


def test_heading_never_matches_a_paragraph_loosely():
    """Regression: on real QASPER, headings were 'contained' in paragraphs that mention them
    ("Word-Level Knowledge Distillation") or contained a 1-character unit ("{")."""
    paper = {
        "id": "P9", "title": "", "abstract": "",
        "sections": [
            {"section_name": "Word-Level Knowledge Distillation",
             "paragraphs": ["We call this approach word-level knowledge distillation and show it in Figure 1 (left)."]},
            {"section_name": "Initial Classifier C0 mathbf {C_0} and its training",
             "paragraphs": ["{"]},
        ],
        "floats": [],
        "qas": [{"question": "q?", "question_id": "r1", "answers": [{
            "unanswerable": False, "extractive_spans": [], "yes_no": True, "free_form_answer": "",
            "evidence": ["Word-Level Knowledge Distillation", "Initial Classifier C0 mathbf {C_0} and its training"],
        }]}],
    }
    _, examples, stats = build_qasper([paper])
    assert examples[0].gold_evidence == []                       # nothing mapped
    assert stats["heading_excluded"] == 2
    assert stats.get("text_contained", 0) == 0 and stats.get("text_unmatched", 0) == 0
    assert stats["questions_only_heading_evidence"] == 1


def test_containment_needs_near_identity_and_min_length():
    ev = "the quick brown fox jumps over the lazy dog near the old river bank"      # 69 chars
    cases = {
        "{": False,                                                          # 1-char unit inside the evidence
        "the quick brown fox jumps over the lazy dog": False,                # prefix: ratio ~0.64
        ev + " .": True,                                                     # trailing punctuation: ratio ~0.97
    }
    for unit_text, should_match in cases.items():
        st = Counter()
        u = EvidenceUnit("u1", "P", unit_text, "text")
        got = _match_evidence(ev, [u], st)
        assert (got == "u1") == should_match, unit_text
        if should_match:
            assert st["text_contained"] == 1


def test_short_text_is_never_fuzzy_matched():
    st = Counter()
    u = EvidenceUnit("u1", "P", "Email classifier", "text")             # 2 tokens
    assert _match_evidence("email classifier", [EvidenceUnit("u0", "P", "Email  classifier", "text")], st) == "u0"  # exact
    assert _match_evidence("Email classifiers", [u], st) is None        # would be Jaccard 0.33 anyway; still unmatched
    assert st["text_unmatched"] == 1
