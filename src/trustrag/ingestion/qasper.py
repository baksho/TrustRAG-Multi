"""QASPER (scientific papers) -> evidence units + QA examples with gold evidence.

QASPER (Dasigi et al., 2021; CC BY 4.0) annotates, for each question, the
paragraphs, figures and tables needed to answer it. Figure/table evidence
strings start with ``"FLOAT SELECTED"`` followed by the caption.

Two input layouts are supported and normalized to the same records:

* HuggingFace ``datasets`` (columnar: ``full_text = {"section_name": [...],
  "paragraphs": [[...]]}``, ``qas`` = dict of parallel lists, ...).
* The raw QASPER JSON (``{paper_id: paper}`` with lists of records).

Gold evidence strings are mapped back to unit ids. Mapping statistics are
returned so the match rate can be checked; low rates indicate a format
problem and must not be ignored.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Iterable

from ..schema import EvidenceUnit, QAExample

FLOAT_PREFIX = "FLOAT SELECTED"
HF_DATASET = "allenai/qasper"
HF_PARQUET_REVISION = "refs/convert/parquet"
HF_SPLITS = {"train": "train", "dev": "validation", "validation": "validation", "test": "test"}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_qasper_papers(split: str = "dev", json_path: str | None = None) -> list[dict]:
    """Return a list of normalized paper records for ``split``.

    If ``json_path`` is given, read the raw QASPER JSON file (e.g.
    ``qasper-dev-v0.3.json``). Otherwise load from the HuggingFace Hub,
    preferring the auto-converted Parquet branch (the ``main`` branch only
    has a loading script, which recent ``datasets`` versions no longer run).
    """
    if json_path is not None:
        import json

        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        papers = [dict(p, id=pid) for pid, p in raw.items()]
        return [normalize_paper(p) for p in papers]

    if split not in HF_SPLITS:
        raise ValueError(f"split must be one of {sorted(HF_SPLITS)}, got {split!r}")
    from datasets import load_dataset

    hf_split = HF_SPLITS[split]
    errors = []
    attempts = [
        dict(path=HF_DATASET, revision=HF_PARQUET_REVISION),
        dict(path=HF_DATASET, name="qasper", revision=HF_PARQUET_REVISION),
        dict(path=HF_DATASET),  # older `datasets` that still run scripts
    ]
    for kwargs in attempts:
        try:
            ds = load_dataset(split=hf_split, **kwargs)
            return [normalize_paper(dict(row)) for row in ds]
        except Exception as e:  # try the next layout
            errors.append(f"{kwargs}: {type(e).__name__}: {e}")
    raise RuntimeError(
        "Could not load QASPER from the HuggingFace Hub. Attempts:\n  "
        + "\n  ".join(errors)
        + "\nAlternative: download the raw JSON and pass json_path=..."
    )


def _records(x: Any) -> list[dict]:
    """Columnar dict-of-lists -> list of dicts; list passes through."""
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, dict):
        if not x:
            return []
        lengths = {len(v) for v in x.values() if isinstance(v, list)}
        if len(lengths) == 1 and all(isinstance(v, list) for v in x.values()):
            n = lengths.pop()
            return [{k: x[k][i] for k in x} for i in range(n)]
    raise ValueError(f"Cannot convert to records: {type(x).__name__}")


def normalize_paper(p: dict) -> dict:
    """Bring a paper from either layout into one canonical record."""
    sections = [
        {"section_name": s.get("section_name") or "", "paragraphs": list(s.get("paragraphs") or [])}
        for s in _records(p.get("full_text"))
    ]
    floats = [
        {"caption": f.get("caption") or "", "file": f.get("file") or ""}
        for f in _records(p.get("figures_and_tables"))
    ]
    qas = []
    for q in _records(p.get("qas")):
        answers = []
        for a in _records(q.get("answers")):
            ans = a.get("answer") if isinstance(a, dict) and "answer" in a else a
            answers.append(
                {
                    "unanswerable": bool(ans.get("unanswerable", False)),
                    "extractive_spans": list(ans.get("extractive_spans") or []),
                    "yes_no": ans.get("yes_no"),
                    "free_form_answer": ans.get("free_form_answer") or "",
                    "evidence": list(ans.get("evidence") or []),
                }
            )
        qas.append({"question": q["question"], "question_id": q["question_id"], "answers": answers})
    return {
        "id": str(p["id"]),
        "title": p.get("title") or "",
        "abstract": p.get("abstract") or "",
        "sections": sections,
        "floats": floats,
        "qas": qas,
    }


# --------------------------------------------------------------------------- #
# Conversion to units / examples
# --------------------------------------------------------------------------- #
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", " ", s).strip().lower()


_TOKEN_RE = re.compile(r"\w+")


def _jaccard(a: str, b: str) -> float:
    ta, tb = set(_TOKEN_RE.findall(a)), set(_TOKEN_RE.findall(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _float_type(caption: str) -> str:
    return "table" if _norm(caption).startswith("table") else "figure"


def paper_to_units(paper: dict) -> list[EvidenceUnit]:
    """One unit per abstract, paragraph and figure/table caption.

    Identical paragraphs within a paper are kept once, so every gold
    evidence string maps to exactly one unit.
    """
    doc = paper["id"]
    units: list[EvidenceUnit] = []
    seen: set[str] = set()

    def add_text(uid: str, text: str, section: str) -> None:
        key = _norm(text)
        if not key or key in seen:
            return
        seen.add(key)
        units.append(EvidenceUnit(uid, doc, text.strip(), "text", None, section))

    if paper["abstract"]:
        add_text(f"{doc}::abs", paper["abstract"], "Abstract")
    for si, sec in enumerate(paper["sections"]):
        for pi, para in enumerate(sec["paragraphs"]):
            add_text(f"{doc}::s{si}p{pi}", para, sec["section_name"])
    for fi, fl in enumerate(paper["floats"]):
        if not fl["caption"].strip():
            continue
        units.append(
            EvidenceUnit(
                f"{doc}::f{fi}",
                doc,
                fl["caption"].strip(),
                _float_type(fl["caption"]),
                None,
                None,
                {"file": fl["file"], "content": "caption_only"},
            )
        )
    return units


def _match_evidence(ev: str, units: list[EvidenceUnit], stats: Counter) -> str | None:
    """Map one gold evidence string to a unit id (exact, then fuzzy)."""
    is_float = ev.strip().upper().startswith(FLOAT_PREFIX)
    if is_float:
        target = re.sub(r"^\s*FLOAT SELECTED\s*:?\s*", "", ev, flags=re.IGNORECASE)
        pool = [u for u in units if u.evidence_type in ("table", "figure")]
    else:
        target = ev
        pool = [u for u in units if u.evidence_type == "text"]
    t = _norm(target)
    if not t:
        stats["empty"] += 1
        return None
    kind = "float" if is_float else "text"
    for u in pool:
        if _norm(u.text) == t:
            stats[f"{kind}_exact"] += 1
            return u.unit_id
    if len(t) >= 30:
        for u in pool:
            n = _norm(u.text)
            if t in n or n in t:
                stats[f"{kind}_contained"] += 1
                return u.unit_id
    best, best_score = None, 0.0
    for u in pool:
        s = _jaccard(t, _norm(u.text))
        if s > best_score:
            best, best_score = u, s
    if best is not None and best_score >= (0.6 if is_float else 0.8):
        stats[f"{kind}_fuzzy"] += 1
        return best.unit_id
    stats[f"{kind}_unmatched"] += 1
    return None


def _answer_string(a: dict) -> str:
    if a["unanswerable"]:
        return ""
    if a["extractive_spans"]:
        return " ".join(a["extractive_spans"])
    if a["free_form_answer"]:
        return a["free_form_answer"]
    if a["yes_no"] is not None:
        return "Yes" if a["yes_no"] else "No"
    return ""


def build_qasper(
    papers: Iterable[dict], domain: str = "scientific"
) -> tuple[list[EvidenceUnit], list[QAExample], dict[str, int]]:
    """Convert normalized papers into (units, examples, evidence-mapping stats)."""
    all_units: list[EvidenceUnit] = []
    examples: list[QAExample] = []
    stats: Counter = Counter()
    for paper in papers:
        units = paper_to_units(paper)
        all_units.extend(units)
        for q in paper["qas"]:
            gold: list[list[str]] = []
            answers: list[str] = []
            n_unans = 0
            for a in q["answers"]:
                if a["unanswerable"]:
                    n_unans += 1
                    continue
                answers.append(_answer_string(a))
                ids: list[str] = []
                for ev in a["evidence"]:
                    uid = _match_evidence(ev, units, stats)
                    if uid is not None and uid not in ids:
                        ids.append(uid)
                if ids:
                    gold.append(ids)
            stats["questions"] += 1
            examples.append(
                QAExample(
                    qid=q["question_id"],
                    doc_id=paper["id"],
                    question=q["question"],
                    domain=domain,
                    answers=[s for s in answers if s],
                    gold_evidence=gold,
                    unanswerable=len(q["answers"]) > 0 and n_unans == len(q["answers"]),
                    meta={"n_annotators": len(q["answers"])},
                )
            )
    stats["papers"] = len({u.doc_id for u in all_units})
    return all_units, examples, dict(stats)


def mapping_rate(stats: dict[str, int]) -> float:
    """Fraction of gold evidence strings that were mapped to a unit."""
    matched = sum(v for k, v in stats.items() if k.endswith(("_exact", "_contained", "_fuzzy")))
    unmatched = sum(v for k, v in stats.items() if k.endswith("_unmatched"))
    total = matched + unmatched
    return matched / total if total else float("nan")
