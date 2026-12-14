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
