import hashlib
import json
from pathlib import Path

import pytest

pymupdf = pytest.importorskip("pymupdf")

from stubs import HashEncoder, OverlapCrossEncoder  # noqa: E402
from trustrag import demo  # noqa: E402
from trustrag.demo import DemoIndex, build_store, crop_evidence, describe, format_hits  # noqa: E402
from trustrag.ingestion.pdf_parser import parse_pdf, split_merged_rows  # noqa: E402
from trustrag.offline import synthetic_pdf  # noqa: E402
from trustrag.retrieval import CrossEncoderReranker, DenseEncoder, HybridRetriever, RetrievalConfig  # noqa: E402
from trustrag.schema import EvidenceUnit, QAExample  # noqa: E402
from trustrag.store import DocumentStore  # noqa: E402


@pytest.fixture()
def sample_pdf(tmp_path):
    path = tmp_path / "widgets.pdf"
    synthetic_pdf(path)
    return path


# --------------------------------------------------------------------------- parser fixes found on real PDFs
def test_split_merged_rows():
    rows = [["Mean\nscore", "Std\ndev"],             # header: never split
            ["North\nSouth", "0.1\n0.2"],           # two merged body rows
            ["long text\nwrapped", "5"],            # one wrapped cell: left alone
            [None, "x\ny"],                         # a single filled cell: left alone
            ["East", "0.3"]]
    assert split_merged_rows(rows) == [
        ["Mean\nscore", "Std\ndev"], ["North", "0.1"], ["South", "0.2"],
        ["long text\nwrapped", "5"], [None, "x\ny"], ["East", "0.3"]]


def test_parse_pdf_booktabs_table_ticks_and_hyphens(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    # horizontal rules only (LaTeX booktabs); at this row spacing the detector merges the three body rows
    gap, fs, top = 12, 10, 100
    hdr = top + gap + 4
    bot = hdr + 4 + gap * 3 + 4
    for y in (top, hdr, bot):
        page.draw_line((72, y), (272, y), width=0.8)
    for j, h in enumerate(["Factory", "Before", "After"]):
        page.insert_text((72 + 70 * j, top + gap), h, fontsize=fs)
    for i, row in enumerate([["North", "0.121", "0.031"], ["South", "0.138", "0.044"], ["East", "0.157", "0.055"]]):
        for j, cell in enumerate(row):
            page.insert_text((72 + 70 * j, hdr + 4 + gap * (i + 1) - 2), cell, fontsize=fs)
    page.insert_text((72, bot + 20), "Table 1: Errors per factory.", fontsize=fs)
    # chart tick labels (numbers only) and a paragraph with a line-end hyphen
    for k, t in enumerate(["0.00", "0.25", "0.50", "1.00 a"]):
        page.insert_text((72, 300 + 14 * k), t, fontsize=8)
    page.insert_textbox(pymupdf.Rect(72, 400, 400, 460), "A classifier loses calibra-\ntion under shift.", fontsize=10)
    path = tmp_path / "b.pdf"
    doc.save(path)

    units = parse_pdf(path, doc_id="B")
    tables = [u for u in units if u.evidence_type == "table"]
    assert len(tables) == 1
    for row in ("North | 0.121 | 0.031", "South | 0.138 | 0.044", "East | 0.157 | 0.055"):
        assert row in tables[0].text
    texts = [u.text for u in units if u.evidence_type == "text"]
    assert not any(t in ("0.00", "0.25", "0.50", "1.00 a") for t in texts)   # tick labels dropped
    assert any("loses calibration under shift." in t for t in texts)          # hyphen re-joined
    assert units and all("calibra- " not in u.text for u in units)


def test_table_and_figure_bbox_include_caption(sample_pdf):
    units = {u.evidence_type: u for u in parse_pdf(sample_pdf, "w") if u.evidence_type != "text"}
    for kind in ("table", "figure"):
        u = units[kind]
        bx, body = u.meta["bbox"], u.meta["body_bbox"]
        assert bx[3] > body[3] and bx[1] == body[1]   # region extends below the float to cover the caption


# --------------------------------------------------------------------------- the synthetic sample itself
def test_synthetic_pdf_parses_as_documented(sample_pdf):
    units = parse_pdf(sample_pdf, "w")
    types = [u.evidence_type for u in units]
    assert types.count("table") == 1 and types.count("figure") == 1
    table = next(u for u in units if u.evidence_type == "table")
    assert table.text.splitlines()[1:] == ["Factory | Before | After", "North | 0.121 | 0.031",
                                           "South | 0.138 | 0.044", "East | 0.157 | 0.055"]
    assert any("calibration when it is deployed" in u.text for u in units)   # "calibra-\ntion" re-joined
    assert all(u.page == 1 for u in units)


# --------------------------------------------------------------------------- build_store
def test_build_store_duplicate_names_missing_and_scanned(tmp_path, sample_pdf):
    other = tmp_path / "sub"
    other.mkdir()
    synthetic_pdf(other / "widgets.pdf")
    store, sources, warnings = build_store([sample_pdf, other / "widgets.pdf"])
    assert store.doc_ids == ["widgets", "widgets-2"] and set(sources) == {"widgets", "widgets-2"}
    assert warnings == []
    assert "widgets-2: 1 page(s)" in describe(store)

    with pytest.raises(FileNotFoundError):
        build_store([tmp_path / "missing.pdf"])

    blank = pymupdf.open()
    blank.new_page()
    blank.save(tmp_path / "scan.pdf")
    with pytest.raises(ValueError, match="OCR"):
        build_store([tmp_path / "scan.pdf"])


def test_build_store_warns_about_blank_pages(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "A page with some searchable text.")
    doc.new_page()
    doc.save(tmp_path / "half.pdf")
    _, _, warnings = build_store([tmp_path / "half.pdf"])
    assert len(warnings) == 1 and "[2]" in warnings[0]


# --------------------------------------------------------------------------- retrieval through the demo path
@pytest.mark.parametrize("mode", ["offline", "bm25"])
def test_demo_index_finds_the_evidence(sample_pdf, tmp_path, mode):
    idx = DemoIndex([sample_pdf], mode=mode, cache_dir=tmp_path / "c")
    hits = idx.ask("error of the East factory after scaling", k=3)
    assert [h.rank for h in hits] == [1, 2, 3][: len(hits)]
    assert hits[0].rank == 1 and "0.055" in hits[0].text    # the Results paragraph states the answer
    assert any(h.evidence_type == "table" for h in idx.ask("error of the East factory after scaling", k=12))
    assert all(h.doc_id == "widgets" and h.page == 1 and h.bbox is not None for h in hits)
    figs = idx.ask("reliability curves", k=1, evidence_types=["figure"])
    assert len(figs) == 1 and figs[0].evidence_type == "figure"
    assert all(h.evidence_type == "table" for h in idx.ask("calibration", k=10, evidence_types=["table"]))


def test_demo_full_mode_uses_hybrid_and_reranker(sample_pdf, tmp_path):
    enc = DenseEncoder("stub", model=HashEncoder())
    rr = CrossEncoderReranker("stub-rr", model=OverlapCrossEncoder(), cache_dir=tmp_path / "c")
    idx = DemoIndex([sample_pdf], mode="full", cache_dir=tmp_path / "c", encoder=enc, reranker=rr)
    cfg = idx._config(("text", "table"), "corpus")
    assert cfg.method == "hybrid_minmax" and cfg.alpha == demo.DEFAULT_ALPHA and cfg.rerank
    hits = idx.ask("What is the East factory error after scaling?", k=2)
    assert len(hits) == 2 and rr.model.n_pairs > 0
    pairs = rr.model.n_pairs
    again = idx.ask("What is the East factory error after scaling?", k=2)   # served from the reranker cache
    assert rr.model.n_pairs == pairs and [h.unit_id for h in again] == [h.unit_id for h in hits]


def test_demo_bm25_returns_nothing_for_unmatched_query(sample_pdf, tmp_path):
    idx = DemoIndex([sample_pdf], mode="bm25", cache_dir=tmp_path / "c")
    assert idx.ask("zzzz qqqq") == []
    assert format_hits([]) == "    (no matching evidence)"


def test_demo_document_scope_and_errors(sample_pdf, tmp_path):
    other = tmp_path / "second.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Bananas are yellow and rich in potassium.")
    doc.save(other)
    idx = DemoIndex([sample_pdf, other], mode="offline", cache_dir=tmp_path / "c")
    assert {h.doc_id for h in idx.ask("bananas yellow potassium", k=20)} == {"widgets", "second"}
    assert {h.doc_id for h in idx.ask("bananas yellow potassium", k=20, doc_id="second")} == {"second"}
    with pytest.raises(KeyError):
        idx.ask("x", doc_id="nope")
    with pytest.raises(ValueError):
        idx.ask("   ")
    with pytest.raises(ValueError):
        DemoIndex([sample_pdf], mode="turbo")


# --------------------------------------------------------------------------- crops
def test_crop_is_png_and_leaves_the_pdf_untouched(sample_pdf, tmp_path):
    before = hashlib.sha256(sample_pdf.read_bytes()).hexdigest()
    idx = DemoIndex([sample_pdf], mode="bm25", cache_dir=tmp_path / "c")
    hit = idx.ask("Expected calibration error per factory", k=1, evidence_types=["table"])[0]
    png = idx.crop(hit)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pix = pymupdf.Pixmap(png)
    x0, y0, x1, y1 = hit.bbox
    assert abs(pix.width - round((x1 - x0 + 24) * 2)) <= 2 and abs(pix.height - round((y1 - y0 + 24) * 2)) <= 2
    assert any(px[0] > 180 and px[1] < 60 for px in (pix.pixel(2 * 12 + 2, y) for y in range(pix.height)))  # red outline
    assert hashlib.sha256(sample_pdf.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError):
        idx.crop(type(hit)(1, "u", "widgets", None, "text", 0.0, "t"))


def test_crop_near_page_edge_is_clipped_to_the_page(sample_pdf):
    png = crop_evidence(sample_pdf, 1, (0, 0, 30, 30), zoom=1.0, margin=50)
    pix = pymupdf.Pixmap(png)
    assert pix.width == 80 and pix.height == 80      # 30 + margin on the inner side only


# --------------------------------------------------------------------------- misc
def test_defaults_match_the_phase1_selection():
    sel = json.loads((Path(__file__).resolve().parents[1] / "results" / "phase1" / "selected.json").read_text())
    assert sel["dense_model"] == demo.DEFAULT_ENCODER and sel["alpha"] == demo.DEFAULT_ALPHA


def test_cli(sample_pdf, tmp_path, capsys):
    crops = tmp_path / "crops"
    rc = demo.main([str(sample_pdf), "-q", "East factory error after scaling", "--mode", "bm25", "-k", "2",
                    "--cache-dir", str(tmp_path / "c"), "--crop-dir", str(crops)])
    out = capsys.readouterr().out
    assert rc == 0 and "widgets: 1 page(s), 10 text, 1 table, 1 figure" in out and "(widgets::p1_" in out
    assert len(list(crops.glob("*.png"))) == 2
    scan = tmp_path / "scan.pdf"
    d = pymupdf.open()
    d.new_page()
    d.save(scan)
    assert demo.main([str(scan), "-q", "x", "--mode", "bm25", "--cache-dir", str(tmp_path / "c")]) == 2
    assert "OCR" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        demo.main([str(sample_pdf), "-q", "x", "--types", "audio"])


def test_embed_query_serves_adhoc_questions(tmp_path):
    units = [EvidenceUnit("d::a", "d", "calibration of widgets"), EvidenceUnit("d::b", "d", "bananas are yellow")]
    r = HybridRetriever(DocumentStore(units), DenseEncoder("stub", model=HashEncoder()), tmp_path)
    r.prepare_units()
    ex = QAExample(qid="adhoc", doc_id="d", question="widgets calibration", domain="user")
    with pytest.raises(RuntimeError):            # no query embedding yet
        r.retrieve(ex, RetrievalConfig(method="dense"))
    r.embed_query("adhoc", ex.question)
    assert r.retrieve(ex, RetrievalConfig(method="dense"))[0][0] == "d::a"
    with pytest.raises(RuntimeError):
        HybridRetriever(DocumentStore(units), None, tmp_path).embed_query("q", "x")
