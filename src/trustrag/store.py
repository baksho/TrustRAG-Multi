"""Structured document store: every evidence unit with its provenance."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Iterable

from .schema import EVIDENCE_TYPES, EvidenceUnit
from .utils import load_jsonl, save_jsonl


class DocumentStore:
    """Holds evidence units and gives fast lookup by unit id and document.

    The order of ``self.units`` defines the row order of any embedding
    matrix built over the store, so it must not change after embeddings are
    cached (``fingerprint`` changes if it does).
    """

    def __init__(self, units: Iterable[EvidenceUnit]):
        self.units: list[EvidenceUnit] = list(units)
        self.index: dict[str, int] = {}
        self.by_doc: dict[str, list[int]] = defaultdict(list)
        for i, u in enumerate(self.units):
            if u.unit_id in self.index:
                raise ValueError(f"Duplicate unit_id: {u.unit_id}")
            self.index[u.unit_id] = i
            self.by_doc[u.doc_id].append(i)

    def __len__(self) -> int:
        return len(self.units)

    def __getitem__(self, unit_id: str) -> EvidenceUnit:
        return self.units[self.index[unit_id]]

    def __contains__(self, unit_id: str) -> bool:
        return unit_id in self.index

    @property
    def doc_ids(self) -> list[str]:
        return list(self.by_doc.keys())

    def rows(
        self, doc_id: str | None = None, evidence_types: Iterable[str] | None = None
    ) -> list[int]:
        """Row indices of units, optionally restricted to a document and types."""
        types = set(evidence_types) if evidence_types is not None else set(EVIDENCE_TYPES)
        unknown = types - set(EVIDENCE_TYPES)
        if unknown:
            raise ValueError(f"Unknown evidence types: {unknown}")
        candidates = self.by_doc.get(doc_id, []) if doc_id is not None else range(len(self.units))
        return [i for i in candidates if self.units[i].evidence_type in types]

    def type_counts(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for u in self.units:
            counts[u.evidence_type] += 1
        return dict(counts)

    def fingerprint(self) -> str:
        from .utils import stable_hash

        return stable_hash([(u.unit_id, u.text) for u in self.units])

    def save(self, path: str | os.PathLike) -> None:
        save_jsonl([u.to_dict() for u in self.units], path)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "DocumentStore":
        return cls(EvidenceUnit.from_dict(d) for d in load_jsonl(path))
