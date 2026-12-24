"""Stage 5 — evidence selection.

Turns a ranked list of retrieved units into the bounded **evidence set E** that the generator sees.

* Duplicates are dropped (same text after normalisation, or token overlap above a threshold), keeping the better-ranked copy.
* Every kept unit gets a short tag ``E1 … En`` in rank order. The generator cites tags, not raw unit ids: short tags are
  copied reliably by language models, long ids such as ``d12-p3-l4`` are not. ``EvidenceSet`` maps tags back to unit ids;
  anything outside the set is rejected when an answer is parsed (``generation.parse_output``).
* A table or figure keeps its own text (caption, or the model-written description) and also gets **context**: the end of
  the text unit that precedes it in the document. The context belongs to the same tag, so citing the figure cites both.
  "Preceding text unit" is a heuristic (we do not know where a float is referenced); it is recorded in ``context_unit_id``.
* The set is bounded by a number of units and a number of words; a unit longer than the per-unit limit is cut and marked.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from ..store import DocumentStore
from ..utils import stable_hash

_TOK = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _cut_words(text: str, n: int, from_end: bool = False) -> tuple[str, bool]:
    words = text.split()
    if len(words) <= n:
        return text.strip(), False
    kept = words[-n:] if from_end else words[:n]
    return " ".join(kept), True


@dataclass(frozen=True)
class SelectionConfig:
    max_units: int = 8                # at most this many units in E
    max_words_per_unit: int = 200     # longer units are cut (about 260 tokens)
    max_total_words: int = 1200       # budget for all unit texts together (context excluded)
    dedupe_jaccard: float = 0.9       # token-set overlap at which two units count as duplicates
    context_words: int = 60           # words of the preceding text unit attached to a table/figure; 0 = no context
    version: str = "sel-v1"

    @property
    def key(self) -> str:
        return stable_hash(asdict(self))


@dataclass
class EvidenceItem:
    tag: str                          # "E1" ...
    unit_id: str
    evidence_type: str
    text: str                         # as shown to the generator (possibly cut)
    truncated: bool
    rank: int                         # 0-based position in the retrieved list
    score: float | None = None
    context: str = ""                 # table/figure only: end of the preceding text unit
    context_unit_id: str | None = None

    @property
    def full_text(self) -> str:
        """Own text plus context: what a verifier should be given for this tag."""
        return f"{self.context}\n{self.text}".strip() if self.context else self.text


@dataclass
class EvidenceSet:
    qid: str
    items: list[EvidenceItem] = field(default_factory=list)
    dropped: list[dict[str, Any]] = field(default_factory=list)   # {"unit_id", "rank", "reason"}

    def tag_to_unit(self) -> dict[str, str]:
        return {it.tag: it.unit_id for it in self.items}

    def unit_ids(self) -> list[str]:
        return [it.unit_id for it in self.items]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvidenceSet":
        return cls(d["qid"], [EvidenceItem(**i) for i in d["items"]], list(d.get("dropped", [])))


def _preceding_text_unit(store: DocumentStore, unit_id: str) -> str | None:
    """Id of the nearest text unit before ``unit_id`` in its document, or None."""
    row = store.index[unit_id]
    rows = store.by_doc[store.units[row].doc_id]          # row indices in document order (ascending)
    pos = bisect.bisect_left(rows, row)
    for r in reversed(rows[:pos]):
        if store.units[r].evidence_type == "text" and store.units[r].text.strip():
            return store.units[r].unit_id
    return None


def select_evidence(
    qid: str,
    ranked: Sequence[tuple[str, float]],
    store: DocumentStore,
    cfg: SelectionConfig = SelectionConfig(),
) -> EvidenceSet:
    """Build the evidence set for one question from its ranked retrieval list ``[(unit_id, score), ...]``."""
    es = EvidenceSet(qid)
    seen_tokens: list[set[str]] = []
    seen_norm: set[str] = set()
    words_left = cfg.max_total_words
    for rank, (uid, score) in enumerate(ranked):
        if len(es.items) >= cfg.max_units or words_left <= 0:
            break
        unit = store[uid]
        norm = " ".join(_tokens(unit.text))
        if not norm:
            es.dropped.append({"unit_id": uid, "rank": rank, "reason": "empty"})
            continue
        toks = set(norm.split())
        if norm in seen_norm or any(_jaccard(toks, s) >= cfg.dedupe_jaccard for s in seen_tokens):
            es.dropped.append({"unit_id": uid, "rank": rank, "reason": "duplicate"})
            continue
        text, cut = _cut_words(unit.text, min(cfg.max_words_per_unit, words_left))
        words_left -= len(text.split())
        ctx, ctx_id = "", None
        if unit.evidence_type != "text" and cfg.context_words > 0:
            ctx_id = _preceding_text_unit(store, uid)
            if ctx_id is not None:
                ctx, _ = _cut_words(store[ctx_id].text, cfg.context_words, from_end=True)
        es.items.append(EvidenceItem(
            tag=f"E{len(es.items) + 1}", unit_id=uid, evidence_type=unit.evidence_type, text=text,
            truncated=cut, rank=rank, score=None if score != score else float(score),
            context=ctx, context_unit_id=ctx_id))
        seen_tokens.append(toks)
        seen_norm.add(norm)
    return es
