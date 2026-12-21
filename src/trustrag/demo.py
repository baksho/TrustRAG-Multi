"""Demo path: ask questions about your own PDFs and get ranked, citable evidence.

PDF -> evidence units (text blocks, tables, figure captions; ``ingestion.pdf_parser``) -> the same retrieval
pipeline that was evaluated in Phase 1 (hybrid BM25 + dense, cross-encoder reranker) -> ranked evidence with
document, page, type and a cropped image of the evidence region.

This is retrieval only: there is no generated answer yet (Phase 2) and no confidence estimate (Phase 3). The
point is that every returned unit can be traced back to the exact place in the PDF.

Modes
    ``full``     e5-small-v2 + BM25 (convex fusion, alpha 0.9) + cross-encoder reranker; downloads models once.
    ``bm25``     BM25 only; needs no model downloads.
    ``offline``  hashed bag-of-words stand-ins for both models (see ``trustrag.offline``); for tests and
                 pipeline checks, results are not meaningful.

Command line::

    python -m trustrag.demo paper.pdf -q "What is the calibration error after scaling?"
    python -m trustrag.demo a.pdf b.pdf --mode bm25 --types table,text -k 3 --crop-dir crops/
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .ingestion.pdf_parser import parse_pdf
from .retrieval import CrossEncoderReranker, DenseEncoder, HybridRetriever, RetrievalConfig
from .schema import EVIDENCE_TYPES, QAExample
from .store import DocumentStore
from .utils import ensure_dir, stable_hash

# The Phase 1 selection (tuned on QASPER train; see results/phase1/selected.json, checked by a test).
DEFAULT_ENCODER = "intfloat/e5-small-v2"
DEFAULT_ALPHA = 0.9
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODES = ("full", "bm25", "offline")


@dataclass
class Hit:
    rank: int
    unit_id: str
    doc_id: str
    page: int | None
    evidence_type: str
    score: float
    text: str
    bbox: tuple[float, float, float, float] | None = None


def build_store(pdfs: Sequence[str | Path]) -> tuple[DocumentStore, dict[str, Path], list[str]]:
    """Parse PDFs into one store. Returns (store, doc_id -> pdf path, warnings).

    ``doc_id`` is the file name without extension (made unique with a numeric suffix if needed). A PDF without any
    extractable text raises ``ValueError`` (it needs OCR first); pages without text inside an otherwise parsed PDF
    are reported as warnings.
    """
    units, sources, warnings = [], {}, []
    for pdf in pdfs:
        pdf = Path(pdf)
        if not pdf.is_file():
            raise FileNotFoundError(pdf)
        doc_id, n = pdf.stem, 2
        while doc_id in sources:
            doc_id, n = f"{pdf.stem}-{n}", n + 1
        parsed = parse_pdf(pdf, doc_id=doc_id)
        if not parsed:
            raise ValueError(f"{pdf.name}: no extractable text (a scanned PDF needs OCR first)")
        missing = parsed[0].meta.get("pages_without_text", [])
        if missing:
            warnings.append(f"{pdf.name}: no text on page(s) {missing}; these pages are not searchable (scanned?)")
        units.extend(parsed)
        sources[doc_id] = pdf
    return DocumentStore(units), sources, warnings


def describe(store: DocumentStore) -> str:
    lines = []
    for doc in store.doc_ids:
        counts = {t: 0 for t in EVIDENCE_TYPES}
        for i in store.by_doc[doc]:
            counts[store.units[i].evidence_type] += 1
        pages = max((store.units[i].page or 0) for i in store.by_doc[doc])
        lines.append(f"{doc}: {pages} page(s), " + ", ".join(f"{n} {t}" for t, n in counts.items()))
    return "\n".join(lines)


class DemoIndex:
    """Index of one or more PDFs that answers questions with ranked evidence units."""

    def __init__(
        self,
        pdfs: Sequence[str | Path],
        mode: str = "full",
        cache_dir: str | Path | None = None,
        device: str | None = None,
        alpha: float = DEFAULT_ALPHA,
        encoder: DenseEncoder | None = None,
        reranker: CrossEncoderReranker | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.store, self.sources, self.warnings = build_store(pdfs)
        cache_dir = ensure_dir(cache_dir or Path.home() / ".cache" / "trustrag" / "demo")
        if mode == "offline":
            from .offline import HashEncoder, OverlapCrossEncoder

            encoder = encoder or DenseEncoder("offline-hash-encoder", model=HashEncoder())
            reranker = reranker or CrossEncoderReranker("offline-overlap-reranker", model=OverlapCrossEncoder(),
                                                        cache_dir=cache_dir)
        elif mode == "full":
            encoder = encoder or DenseEncoder(DEFAULT_ENCODER, device=device)
            reranker = reranker or CrossEncoderReranker(DEFAULT_RERANKER, device=device, cache_dir=cache_dir)
        else:  # bm25: nothing to download
            encoder = reranker = None
        self.retriever = HybridRetriever(self.store, encoder, cache_dir, reranker)
        self.retriever.prepare_units()
        self.alpha = alpha

    def _config(self, evidence_types: Sequence[str], scope: str) -> RetrievalConfig:
        base = dict(evidence_types=tuple(evidence_types), scope=scope)
        if self.mode == "bm25":
            return RetrievalConfig(method="bm25", rerank=False, **base)
        return RetrievalConfig(method="hybrid_minmax", alpha=self.alpha, rerank=True, **base)

    def ask(
        self,
        question: str,
        k: int = 5,
        evidence_types: Sequence[str] = EVIDENCE_TYPES,
        doc_id: str | None = None,
    ) -> list[Hit]:
        """Top-``k`` evidence units for a question, optionally restricted to a document and to evidence types."""
        if not question.strip():
            raise ValueError("empty question")
        if doc_id is not None and doc_id not in self.store.by_doc:
            raise KeyError(f"unknown document {doc_id!r}; available: {self.store.doc_ids}")
        qid = "demo_" + stable_hash(question)
        ex = QAExample(qid=qid, doc_id=doc_id or "", question=question, domain="user")
        if self.retriever.encoder is not None:
            self.retriever.embed_query(qid, question)
        cfg = self._config(evidence_types, "document" if doc_id else "corpus")
        ranked = self.retriever.retrieve(ex, cfg, top_k=k)
        if self.retriever.reranker is not None:
            self.retriever.reranker.flush()
        if self.mode == "bm25":  # a zero BM25 score means no query term occurs in the unit: not evidence
            ranked = [(uid, sc) for uid, sc in ranked if sc > 0]
        hits = []
        for rank, (uid, score) in enumerate(ranked, start=1):
            u = self.store[uid]
            bbox = tuple(u.meta["bbox"]) if "bbox" in u.meta else None
            hits.append(Hit(rank, uid, u.doc_id, u.page, u.evidence_type, score, u.text, bbox))
        return hits

    def crop(self, hit: Hit, zoom: float = 2.0, margin: float = 12.0) -> bytes:
        """PNG of the evidence region in its PDF page, outlined in red (the PDF file itself is not modified)."""
        if hit.bbox is None or hit.page is None:
            raise ValueError(f"{hit.unit_id} has no page location")
        return crop_evidence(self.sources[hit.doc_id], hit.page, hit.bbox, zoom, margin)


def crop_evidence(pdf: str | Path, page: int, bbox: Sequence[float], zoom: float = 2.0, margin: float = 12.0) -> bytes:
    import pymupdf

    with pymupdf.open(pdf) as doc:  # opened read-only and never saved, so the outline stays in memory
        pg = doc[page - 1]
        rect = pymupdf.Rect(*bbox)
        pg.draw_rect(rect, color=(0.85, 0.1, 0.1), width=1.5)
        clip = pymupdf.Rect(rect.x0 - margin, rect.y0 - margin, rect.x1 + margin, rect.y1 + margin) & pg.rect
        return pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip).tobytes("png")


def format_hits(hits: Sequence[Hit], width: int = 100, max_chars: int = 320) -> str:
    """Readable listing: rank, location, type, score, then the (shortened) evidence text."""
    if not hits:
        return "    (no matching evidence)"
    out = []
    for h in hits:
        page = f"p.{h.page}" if h.page is not None else "p.?"
        out.append(f"#{h.rank}  {h.doc_id}  {page}  [{h.evidence_type}]  score {h.score:.3f}  ({h.unit_id})")
        text = h.text if len(h.text) <= max_chars else h.text[:max_chars].rstrip() + " …"
        for line in text.splitlines():
            out.extend(textwrap.wrap(line, width=width, initial_indent="    ", subsequent_indent="    ") or [""])
        if h.evidence_type == "figure":
            out.append("    (figure: only the caption is searched; open the crop to see the image)")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trustrag.demo", description=__doc__.split("\n\n")[0])
    ap.add_argument("pdfs", nargs="+", help="one or more PDF files")
    ap.add_argument("-q", "--question", action="append", help="question (repeatable); omit for an interactive prompt")
    ap.add_argument("--mode", choices=MODES, default="full")
    ap.add_argument("-k", type=int, default=5, help="evidence units to return")
    ap.add_argument("--types", default=",".join(EVIDENCE_TYPES), help="comma-separated subset of text,table,figure")
    ap.add_argument("--doc", help="restrict to one document id (file name without .pdf)")
    ap.add_argument("--cache-dir", help="embedding and reranker cache (default ~/.cache/trustrag/demo)")
    ap.add_argument("--crop-dir", help="write a PNG of each hit's page region to this folder")
    args = ap.parse_args(argv)

    types = tuple(t.strip() for t in args.types.split(",") if t.strip())
    if not types or not set(types) <= set(EVIDENCE_TYPES):
        ap.error(f"--types must be a non-empty subset of {','.join(EVIDENCE_TYPES)}")
    try:
        index = DemoIndex(args.pdfs, mode=args.mode, cache_dir=args.cache_dir)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(describe(index.store))
    for w in index.warnings:
        print("warning:", w, file=sys.stderr)
    if args.mode == "offline":
        print("note: offline stand-in models; results are not meaningful", file=sys.stderr)

    def run(question: str) -> None:
        hits = index.ask(question, k=args.k, evidence_types=types, doc_id=args.doc)
        print(f"\nQ: {question}\n{format_hits(hits)}")
        if args.crop_dir:
            folder = ensure_dir(args.crop_dir)
            for h in hits:
                if h.bbox is not None:
                    path = folder / f"{stable_hash(question, length=6)}_rank{h.rank}_{h.unit_id.replace('::', '_')}.png"
                    path.write_bytes(index.crop(h))

    if args.question:
        for q in args.question:
            run(q)
        return 0
    if not sys.stdin.isatty():
        ap.error("give at least one -q/--question when input is not a terminal")
    while True:
        try:
            q = input("\nquestion (empty line to quit): ").strip()
        except EOFError:
            break
        if not q:
            break
        run(q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
