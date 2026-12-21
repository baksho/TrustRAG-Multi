"""TopoGraphRAG-Bench loader (second dataset).

TopoGraphRAG-Bench (arXiv 2610.09360) has 2,024 questions over
201 long documents sampled from MMDocIR. Every document is already split into
*layout units* (a paragraph, a figure or a table), and each question lists the
units that are needed to answer it as ``(doc_id, page_id, layout_id)``. That is
the same kind of gold evidence as in QASPER, so the metrics in
:mod:`trustrag.evaluation.retrieval_metrics` apply unchanged and no overlap
rule between boxes is needed.

What is a retrievable unit here
-------------------------------
* ``text`` layouts (paragraphs, headings, equations): the extracted text.
* ``table`` and ``figure`` layouts: text produced from the image. ``loaded_info.json``
  holds two versions per unit, ``vlm_text`` (a description written by a
  vision-language model; for tables it also contains the cell values) and
  ``ocr_text`` (raw OCR). ``visual_text`` selects which one is indexed:
  ``"vlm"`` (default; falls back to OCR if the description is empty),
  ``"ocr"`` (falls back to the description) or ``"both"`` (description, then OCR).
  The default was fixed before any result was computed.

Units with no text at all cannot be retrieved by any text model, so they are
dropped from the corpus. A question that needs such a unit is excluded and
counted in the returned statistics (``excluded_empty_gold``).

Data and licence
----------------
The new annotations are released for academic, non-commercial research; the
documents and their layout text remain under the upstream MMDocIR terms. Cite
both works. The download is pinned to one Hugging Face revision so the data
cannot change under a result.

Gold evidence is a single set per question (there is one annotation, not
several annotators). Synthesis questions can cite the same unit more than once;
duplicates are removed.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

from ..schema import EvidenceUnit, QAExample

HF_REPO = "diandianone123/topographrag-bench"
HF_REVISION = "8fa57cd3aba51a6d1581ba21d7474fd3dd80fbaa"  # dataset commit used for all reported results
VISUAL_TEXT_MODES = ("vlm", "ocr", "both")
QUESTION_TYPES = ("single_hop", "bridge_chain", "synthesis")
_MODALITY = {"text": "text", "figure": "figure", "table": "table"}


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def _extract_member(archive: Path, member: str, out_path: Path) -> None:
    """Extract one file from a ``.tar.zst`` archive (pure-Python zstandard, else the zstd CLI)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import zstandard

        with open(archive, "rb") as fh:
            reader = zstandard.ZstdDecompressor().stream_reader(fh)
            with tarfile.open(fileobj=reader, mode="r|") as tf:
                for info in tf:
                    if Path(info.name).name == member and info.isfile():
                        src = tf.extractfile(info)
                        assert src is not None
                        with open(out_path, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        return
    except ImportError:
        if shutil.which("zstd") is None:
            raise RuntimeError("Extracting the archive needs `pip install zstandard` or the `zstd` program.")
        proc = subprocess.run(["tar", "--use-compress-program=unzstd", "-xf", str(archive), "-C",
                               str(out_path.parent), member], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"tar failed: {proc.stderr[-500:]}")
        if (out_path.parent / member) != out_path:
            shutil.move(str(out_path.parent / member), out_path)
        return
    raise FileNotFoundError(f"{member} not found in {archive}")


def fetch_topographrag(dest: str | Path, revision: str = HF_REVISION) -> Path:
    """Download the two files needed (about 12 MB) into ``dest`` and return ``dest``.

    ``annotations/benchmark.json`` holds the questions and gold evidence;
    ``loaded_info.json`` (inside ``archives/loaded_info.tar.zst``) holds every
    layout unit with its text. Page images and PDFs are not needed.
    """
    import os

    # The two files are small; plain HTTP avoids the Xet transfer backend, which some networks block.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    hf_hub_download(HF_REPO, "annotations/benchmark.json", repo_type="dataset", revision=revision, local_dir=dest)
    if not (dest / "loaded_info.json").exists():
        archive = hf_hub_download(HF_REPO, "archives/loaded_info.tar.zst", repo_type="dataset",
                                  revision=revision, local_dir=dest)
        _extract_member(Path(archive), "loaded_info.json", dest / "loaded_info.json")
    return dest


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def unit_id(doc_id: int | str, page_id: int | str, layout_id: int | str) -> str:
    return f"d{doc_id}-p{page_id}-l{layout_id}"


def _unit_text(layout: dict, visual_text: str) -> tuple[str, str]:
    """Return (text, source) where source is 'text', 'vlm', 'ocr' or 'both'."""
    clean = lambda s: (s or "").strip()  # noqa: E731
    if layout["modality"] == "text":
        return clean(layout.get("text")), "text"
    vlm, ocr = clean(layout.get("vlm_text")), clean(layout.get("ocr_text"))
    if visual_text == "both":
        parts = [p for p in (vlm, ocr) if p]
        return "\n".join(parts), ("both" if len(parts) == 2 else ("vlm" if vlm else "ocr"))
    first, second = (("vlm", vlm), ("ocr", ocr)) if visual_text == "vlm" else (("ocr", ocr), ("vlm", vlm))
    if first[1]:
        return first[1], first[0]
    return second[1], second[0]


def _gold_refs(item: dict) -> list[tuple[int, int, str]]:
    """(page_id, layout_id, modality) of every evidence reference, in question order."""
    if item["question_type"] == "synthesis":
        return [(int(p["source_page"]), int(p["source_layout"]), p["source_modality"])
                for p in item["answer"]["evidence_points"]]
    return [(int(e["page_id"]), int(e["layout_id"]), e["modality"]) for e in item["evidence_sources"]]


def _answer(item: dict) -> str:
    if item["question_type"] == "synthesis":
        return str(item["answer"].get("synthesis_conclusion", ""))
    return str(item.get("final_answer", ""))


def load_topographrag(
    root: str | Path, visual_text: str = "vlm", drop_empty: bool = True
) -> tuple[list[EvidenceUnit], list[QAExample], dict]:
    """Build (units, questions, statistics) from ``root`` (see :func:`fetch_topographrag`).

    Only the 201 documents that have questions are used (``loaded_info.json``
    holds four more). Raises if a gold reference does not resolve to a layout
    unit, because that would mean the data is being misread.
    """
    if visual_text not in VISUAL_TEXT_MODES:
        raise ValueError(f"visual_text must be one of {VISUAL_TEXT_MODES}")
    root = Path(root)
    bench = json.loads((root / "annotations" / "benchmark.json").read_text(encoding="utf-8"))
    info = json.loads((root / "loaded_info.json").read_text(encoding="utf-8"))
    doc_ids = {int(x["doc_id"]) for x in bench}
    docs = {int(d["doc_id"]): d for d in info if int(d["doc_id"]) in doc_ids}
    missing_docs = doc_ids - set(docs)
    if missing_docs:
        raise ValueError(f"{len(missing_docs)} benchmark documents are missing from loaded_info.json")

    stats: Counter = Counter()
    units: list[EvidenceUnit] = []
    layout_index: dict[tuple[int, int], dict] = {}
    for did in sorted(docs):
        d = docs[did]
        for lay in d["layouts"]:
            key = (did, int(lay["layout_id"]))
            if key in layout_index:
                raise ValueError(f"Duplicate layout id {key}")
            layout_index[key] = lay
            mod = lay["modality"]
            if mod not in _MODALITY:
                raise ValueError(f"Unknown modality {mod!r} in {key}")
            text, src = _unit_text(lay, visual_text)
            stats["layouts"] += 1
            if not text:
                stats[f"empty_{mod}"] += 1
                if drop_empty:
                    continue
            stats[f"units_{mod}"] += 1
            units.append(
                EvidenceUnit(
                    unit_id=unit_id(did, lay["page_id"], lay["layout_id"]),
                    doc_id=str(did),
                    text=text,
                    evidence_type=_MODALITY[mod],
                    page=int(lay["page_id"]),
                    meta={"layout_type": lay.get("type"), "text_source": src, "bbox": lay.get("bbox")},
                )
            )
    kept = {u.unit_id for u in units}

    examples: list[QAExample] = []
    seen_qids: set[str] = set()
    for item in bench:
        qid = item.get("sh_id") or item.get("mh_id") or item.get("sq_id")
        if qid is None or qid in seen_qids:
            raise ValueError(f"Missing or duplicate question id: {qid!r}")
        seen_qids.add(qid)
        did = int(item["doc_id"])
        gold: list[str] = []
        types: list[str] = []
        pages: list[int] = []
        for page, layout, modality in _gold_refs(item):
            stats["evidence_refs"] += 1
            lay = layout_index.get((did, layout))
            if lay is None:
                stats["unresolved_evidence"] += 1
                continue
            if int(lay["page_id"]) != page or lay["modality"] != modality:
                stats["evidence_page_or_modality_mismatch"] += 1
            uid = unit_id(did, lay["page_id"], lay["layout_id"])
            if uid not in gold:
                gold.append(uid)
                types.append(lay["modality"])
                pages.append(int(lay["page_id"]))
        stats[f"questions_{item['question_type']}"] += 1
        if any(g not in kept for g in gold):
            # a needed unit has no text: no text model could retrieve it
            stats["excluded_empty_gold"] += 1
            stats[f"excluded_empty_gold_{item['question_type']}"] += 1
            continue
        cross_modal = len(set(types)) > 1
        if "cross_modal" in item and bool(item["cross_modal"]) != cross_modal:
            stats["cross_modal_flag_disagreements"] += 1
        examples.append(
            QAExample(
                qid=qid,
                doc_id=str(did),
                question=item["question"],
                domain=str(docs[did].get("domain", "")),
                answers=[a for a in [_answer(item)] if a],
                gold_evidence=[gold],
                unanswerable=False,
                meta={
                    "question_type": item["question_type"],
                    "hop_path": item.get("hop_path"),
                    "n_gold": len(gold),
                    "gold_types": sorted(set(types)),
                    "cross_modal": cross_modal,
                    "cross_page": len(set(pages)) > 1,
                },
            )
        )
    stats["documents"] = len(docs)
    stats["questions"] = len(examples)
    stats["units"] = len(units)
    if stats["unresolved_evidence"]:
        raise ValueError(f"{stats['unresolved_evidence']} evidence references do not resolve to a layout unit")
    return units, examples, dict(stats)


def audit_topographrag(units: Sequence[EvidenceUnit], examples: Sequence[QAExample], stats: dict) -> dict:
    """Numbers to print before trusting a run (compare with the paper's Table 1)."""
    by_type = Counter(u.evidence_type for u in units)
    per_doc = Counter(u.doc_id for u in units)
    n_gold = [len(e.gold_evidence[0]) for e in examples]
    qtypes = Counter(e.meta["question_type"] for e in examples)
    needs_visual = sum(1 for e in examples if set(e.meta["gold_types"]) & {"figure", "table"})
    wc = {u.unit_id: len(u.text.split()) for u in units}
    words = sorted(wc.values())
    gold = [g for e in examples for g in e.gold_evidence[0]]
    return {
        "documents": len({u.doc_id for u in units}),
        "units": len(units),
        "units_by_type": dict(by_type),
        "units_per_doc_mean": sum(per_doc.values()) / max(1, len(per_doc)),
        "questions": len(examples),
        "questions_by_type": dict(qtypes),
        "gold_units_mean": sum(n_gold) / max(1, len(n_gold)),
        "gold_units_max": max(n_gold) if n_gold else 0,
        "questions_needing_figure_or_table": needs_visual,
        "questions_cross_modal": sum(1 for e in examples if e.meta["cross_modal"]),
        "questions_cross_page": sum(1 for e in examples if e.meta["cross_page"]),
        "unit_words_median": words[len(words) // 2] if words else 0,
        "units_over_200_words": sum(1 for w in words if w > 200),
        # word counts are a proxy for tokens (about 1.3 word pieces per word): 200 words ~ 256 tokens (the MiniLM
        # limit), 380 words ~ 512 tokens (the e5 / bge limit). Text beyond the limit is not seen by the encoder.
        "gold_units_over_200_words": sum(wc[g] > 200 for g in gold) / max(1, len(gold)),
        "gold_units_over_380_words": sum(wc[g] > 380 for g in gold) / max(1, len(gold)),
        "loader_stats": stats,
    }


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def split_documents(
    domains: dict[str, str], tune_frac: float = 0.25, seed: int = 13
) -> tuple[list[str], list[str]]:
    """Split documents into (tuning, test), stratified by domain.

    TopoGraphRAG-Bench has no training split, so the fusion weight is tuned on
    a held-out share of the documents and results are reported on the rest.
    Within each domain, ``round(tune_frac * n)`` documents (at least one when
    the domain has two or more) go to tuning.
    """
    by_dom: dict[str, list[str]] = defaultdict(list)
    for d, dom in sorted(domains.items()):
        by_dom[dom].append(d)
    tune: list[str] = []
    test: list[str] = []
    for dom in sorted(by_dom):
        docs = by_dom[dom]
        rng = random.Random(f"{seed}:{dom}")
        rng.shuffle(docs)
        k = max(1, round(tune_frac * len(docs))) if len(docs) >= 2 else 0
        tune += docs[:k]
        test += docs[k:]
    return sorted(tune), sorted(test)
