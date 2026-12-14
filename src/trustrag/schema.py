"""Core data structures shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

EVIDENCE_TYPES = ("text", "table", "figure")


@dataclass
class EvidenceUnit:
    """The smallest retrievable and citable piece of a document.

    ``unit_id`` is stable and unique across the whole store, so citations,
    gold labels and the UI click-through all refer to the same identifier.
    """

    unit_id: str
    doc_id: str
    text: str
    evidence_type: str = "text"
    page: int | None = None
    section: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.evidence_type not in EVIDENCE_TYPES:
            raise ValueError(
                f"evidence_type must be one of {EVIDENCE_TYPES}, got {self.evidence_type!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EvidenceUnit":
        return cls(**d)


@dataclass
class QAExample:
    """A question with gold answers and gold evidence.

    ``gold_evidence`` holds one list of unit ids per annotator, because
    annotators disagree; metrics take the maximum over annotators (the
    QASPER convention).
    """

    qid: str
    doc_id: str
    question: str
    domain: str
    answers: list[str] = field(default_factory=list)
    gold_evidence: list[list[str]] = field(default_factory=list)
    unanswerable: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def has_gold_evidence(self) -> bool:
        return any(len(g) > 0 for g in self.gold_evidence)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "QAExample":
        return cls(**d)
