"""Offline stand-ins for smoke tests (no downloads, runs in seconds).

``SMOKE_TEST = True`` in the notebook uses these to check the full pipeline
end to end before spending GPU time. They are NOT models: results obtained
with them mean nothing scientifically.
"""

from __future__ import annotations

import hashlib
import random
import re

import numpy as np

_TOK = re.compile(r"[a-z0-9]+")


class HashEncoder:
    """Hashed bag-of-words embedding; same call signature as SentenceTransformer.encode."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.calls = 0
        self.n_encoded = 0

    def encode(self, inputs, batch_size=32, show_progress_bar=None, convert_to_numpy=True,
               normalize_embeddings=False, **kwargs):
        self.calls += 1
        self.n_encoded += len(inputs)
        out = np.zeros((len(inputs), self.dim), dtype=np.float32)
        for i, t in enumerate(inputs):
            for tok in _TOK.findall(t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        if normalize_embeddings:
            n = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.maximum(n, 1e-12)
        return out


class OverlapCrossEncoder:
    """Token-overlap scorer; same call signature as CrossEncoder.predict."""

    def __init__(self):
        self.n_pairs = 0

    def predict(self, inputs, batch_size=32, show_progress_bar=None, convert_to_numpy=True, **kwargs):
        self.n_pairs += len(inputs)
        scores = []
        for q, d in inputs:
            qt, dt = set(_TOK.findall(q.lower())), set(_TOK.findall(d.lower()))
            scores.append(float(len(qt & dt)) + 1e-3 * len(dt))
        return np.asarray(scores, dtype=np.float32)


_WORDS = (
    "model data method result table figure error accuracy training sample feature layer "
    "network baseline dataset metric score loss gradient corpus token attention retrieval "
    "evidence calibration domain shift label annotation experiment analysis"
).split()


def synthetic_qasper(n_papers: int = 20, seed: int = 0, prefix: str = "syn") -> list[dict]:
    """Raw-JSON-layout papers whose questions overlap their gold evidence.

    ``prefix`` keeps paper and question ids unique across synthetic splits.
    """
    rng = random.Random(seed)
    papers = []
    for p in range(n_papers):
        paras = [" ".join(rng.choices(_WORDS, k=25)) + f" fact{p}x{i}" for i in range(12)]
        floats = [
            {"caption": f"Table 1: results for fact{p}t with " + " ".join(rng.choices(_WORDS, k=6)), "file": "t.png"},
            {"caption": f"Figure 1: plot of fact{p}f with " + " ".join(rng.choices(_WORDS, k=6)), "file": "f.png"},
        ]
        qas = []
        for qi in range(4):
            i = rng.randrange(len(paras))
            evidence = [paras[i]]
            q = f"what about fact{p}x{i} " + " ".join(rng.choices(_WORDS, k=3))
            if qi == 3:  # one question per paper needs a table
                evidence = [paras[i], "FLOAT SELECTED: " + floats[0]["caption"]]
                q += f" fact{p}t"
            qas.append({
                "question": q,
                "question_id": f"{prefix}-p{p}q{qi}",
                "answers": [{
                    "answer": {"unanswerable": False, "extractive_spans": [f"fact{p}x{i}"], "yes_no": None,
                               "free_form_answer": "", "evidence": evidence, "highlighted_evidence": []},
                    "annotation_id": "a", "worker_id": "w",
                }],
            })
        papers.append({
            "id": f"{prefix}-paper{p}",
            "title": f"Paper {p}",
            "abstract": " ".join(rng.choices(_WORDS, k=30)),
            "full_text": [{"section_name": "Body", "paragraphs": paras}],
            "qas": qas,
            "figures_and_tables": floats,
        })
    return papers


# --------------------------------------------------------------------------- #
# Synthetic PDF (for the demo notebook and tests; needs only PyMuPDF)
# --------------------------------------------------------------------------- #
_SAMPLE_LEFT = [
    ("Calibrating Widget Classifiers Under Distribution Shift", "title"),
    ("Abstract. We study how well widget classifiers stay calibrated when the production line "
     "changes. After temperature scaling the expected calibration error on the shifted test set "
     "is 0.043.", "p"),
    ("1 Introduction", "h"),
    ("Widgets are produced in three factories, and each factory uses a slightly different "
     "sensor. A classifier trained on the North factory loses accuracy and calibra-\n"
     "tion when it is deployed at the East factory.", "p"),
    ("2 Method", "h"),
    ("We calibrate with a single temperature parameter that is fitted on held-out data from "
     "the training factory. No data from the target factory is used.", "p"),
]
_SAMPLE_RIGHT_TOP = [
    ("3 Results", "h"),
    ("Table 1 shows the expected calibration error before and after temperature scaling. The "
     "East factory remains the hardest case, with an error of 0.055 after scaling.", "p"),
]
_SAMPLE_RIGHT_BOTTOM = [
    ("4 Conclusion", "h"),
    ("Temperature scaling reduces the calibration error at every factory but does not remove "
     "the effect of the shift. We did not test other calibration methods.", "p"),
]
_SAMPLE_TABLE = [["Factory", "Before", "After"], ["North", "0.121", "0.031"],
                 ["South", "0.138", "0.044"], ["East", "0.157", "0.055"]]


def synthetic_pdf(path) -> None:
    """Write a small two-column "paper" with a ruled table, a raster figure and captions.

    Content is invented (widget calibration) and only meant to exercise the parser and the demo.
    """
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    left, right = pymupdf.Rect(50, 60, 290, 790), pymupdf.Rect(305, 60, 545, 790)

    def flow(items, rect, y):
        for text, kind in items:
            size, font = (13, "hebo") if kind == "title" else (10.5, "hebo") if kind == "h" else (9.5, "helv")
            n_lines = text.count("\n") + 1 + int(len(text) * size * 0.5 // rect.width)
            h = n_lines * size * 1.4 + 8
            rc = page.insert_textbox(pymupdf.Rect(rect.x0, y, rect.x1, y + h), text, fontsize=size, fontname=font)
            if rc < 0:  # PyMuPDF returns a negative value when the text did not fit
                raise RuntimeError(f"synthetic_pdf: text box too small for {text[:30]!r}")
            y += h
        return y

    flow(_SAMPLE_LEFT, left, left.y0)
    y = flow(_SAMPLE_RIGHT_TOP, right, right.y0)
    # ruled table, then its caption
    x0, y0, cw, rh = right.x0, y + 6, 72, 18
    for r in range(len(_SAMPLE_TABLE) + 1):
        page.draw_line((x0, y0 + r * rh), (x0 + 3 * cw, y0 + r * rh), width=0.6)
    for c in range(4):
        page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + len(_SAMPLE_TABLE) * rh), width=0.6)
    for r, row in enumerate(_SAMPLE_TABLE):
        for c, cell in enumerate(row):
            page.insert_text((x0 + c * cw + 4, y0 + r * rh + 13), cell, fontsize=9)
    y = y0 + len(_SAMPLE_TABLE) * rh + 16
    page.insert_text((x0, y), "Table 1: Expected calibration error per factory.", fontsize=8.5)
    # raster figure (a gradient) and its caption
    w, h = 80, 50
    pix = pymupdf.Pixmap(pymupdf.csRGB, w, h, bytes(v for yy in range(h) for xx in range(w)
                                                    for v in (int(255 * xx / w), 120, int(255 * yy / h))), False)
    fig_top = y + 14
    page.insert_image(pymupdf.Rect(x0 + 20, fig_top, x0 + 220, fig_top + 125), pixmap=pix)
    cap_y = fig_top + 125 + 14
    page.insert_text((x0, cap_y), "Figure 1: Reliability curves on the shifted test set.", fontsize=8.5)
    flow(_SAMPLE_RIGHT_BOTTOM, right, cap_y + 16)
    doc.save(path)
    doc.close()
