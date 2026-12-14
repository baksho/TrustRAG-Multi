"""PDF -> evidence units (text blocks, tables, figures) with page provenance.

Uses PyMuPDF. Tables come from ``Page.find_tables()`` and are linearized row
by row, so they can be indexed by BM25 and dense retrievers. Embedded raster
images become figure units whose text is the detected caption (a generated
figure description is added in Phase 2).

Known limitations (stated, not hidden):
* Charts drawn as vector graphics are not raster images and are not
  detected as figures; their caption is still kept as a text unit.
* Scanned pages without a text layer need OCR first; ``parse_pdf`` reports
  pages with no extractable text in ``meta['pages_without_text']``.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..schema import EvidenceUnit

_CAPTION_RE = {
    "table": re.compile(r"^\s*table\s+[\dIVXivx]+", re.IGNORECASE),
    "figure": re.compile(r"^\s*(fig\.?|figure)\s*[\dIVXivx]+", re.IGNORECASE),
}


def _overlap_ratio(a, b) -> float:
    """Fraction of rect ``a`` covered by rect ``b`` (rects are x0, y0, x1, y1)."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area


def _vertical_gap(a, b) -> float:
    """Vertical distance between two rects (0 if they overlap vertically)."""
    if a[3] < b[1]:
        return b[1] - a[3]
    if b[3] < a[1]:
        return a[1] - b[3]
    return 0.0


def linearize_table(rows: list[list]) -> str:
    """Rows -> one 'c1 | c2 | ...' line per row.

    None cells become empty strings; rows and columns that are empty
    everywhere (common artefacts of table detection) are dropped.
    """
    clean = [["" if c is None else re.sub(r"\s+", " ", str(c)).strip() for c in row] for row in rows]
    clean = [r for r in clean if any(r)]
    if not clean:
        return ""
    width = max(len(r) for r in clean)
    clean = [r + [""] * (width - len(r)) for r in clean]
    keep = [j for j in range(width) if any(r[j] for r in clean)]
    return "\n".join(" | ".join(r[j] for j in keep) for r in clean)


def _find_caption(target_rect, blocks, kind: str, used: set[int], max_gap: float = 60.0):
    best, best_gap = None, max_gap
    for bi, (rect, text) in enumerate(blocks):
        if bi in used or not _CAPTION_RE[kind].match(text):
            continue
        gap = _vertical_gap(target_rect, rect)
        if gap <= best_gap:
            best, best_gap = bi, gap
    return best


def parse_pdf(path: str | Path, doc_id: str | None = None, min_chars: int = 3) -> list[EvidenceUnit]:
    import pymupdf

    path = Path(path)
    doc_id = doc_id or path.stem
    units: list[EvidenceUnit] = []
    pages_without_text: list[int] = []

    with pymupdf.open(path) as pdf:
        for pno, page in enumerate(pdf, start=1):
            # text blocks: (x0, y0, x1, y1, text, block_no, block_type); type 0 = text
            blocks = [
                ((b[0], b[1], b[2], b[3]), b[4].strip())
                for b in page.get_text("blocks")
                if b[6] == 0 and b[4].strip()
            ]
            if not blocks:
                pages_without_text.append(pno)
            used: set[int] = set()

            # tables
            try:
                tables = list(page.find_tables().tables)
            except Exception:  # table detection is best-effort
                tables = []
            for ti, tab in enumerate(tables):
                trect = tuple(tab.bbox)
                for bi, (rect, _) in enumerate(blocks):
                    if _overlap_ratio(rect, trect) > 0.5:
                        used.add(bi)
                body = linearize_table(tab.extract())
                cap_i = _find_caption(trect, blocks, "table", used)
                caption = blocks[cap_i][1] if cap_i is not None else ""
                if cap_i is not None:
                    used.add(cap_i)
                text = (caption + "\n" + body).strip() if caption else body
                if len(text) >= min_chars:
                    units.append(
                        EvidenceUnit(
                            f"{doc_id}::p{pno}_t{ti}", doc_id, text, "table", pno, None,
                            {"bbox": list(trect), "caption": caption, "content": "table_body"},
                        )
                    )

            # raster figures
            fi = 0
            for img in page.get_images(full=True):
                xref = img[0]
                for rect in page.get_image_rects(xref):
                    frect = (rect.x0, rect.y0, rect.x1, rect.y1)
                    cap_i = _find_caption(frect, blocks, "figure", used)
                    caption = blocks[cap_i][1] if cap_i is not None else ""
                    if cap_i is not None:
                        used.add(cap_i)
                    units.append(
                        EvidenceUnit(
                            f"{doc_id}::p{pno}_f{fi}", doc_id,
                            caption or "[figure without detected caption]", "figure", pno, None,
                            {"bbox": list(frect), "xref": xref, "caption": caption, "content": "caption_only"},
                        )
                    )
                    fi += 1

            # remaining text blocks
            for bi, (rect, text) in enumerate(blocks):
                if bi in used or len(text) < min_chars:
                    continue
                units.append(
                    EvidenceUnit(
                        f"{doc_id}::p{pno}_b{bi}", doc_id, re.sub(r"\s+", " ", text), "text", pno, None,
                        {"bbox": list(rect)},
                    )
                )

    for u in units:
        u.meta["pages_without_text"] = pages_without_text
    return units
