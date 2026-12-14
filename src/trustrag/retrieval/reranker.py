"""Cross-encoder reranking with a persistent (resumable) score cache.

Scores depend only on (model, question, unit text), so they are cached per
(qid, unit_id) and reused by every retrieval configuration that reranks the
same candidate.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import numpy as np

from ..utils import Checkpoint, stable_hash


def _pair_key(unit_id: str, text: str) -> str:
    return f"{unit_id}#{stable_hash(text, length=10)}"


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        model=None,
        device: str | None = None,
        batch_size: int = 64,
        cache_dir: str | Path | None = None,
        flush_every: int = 25,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        if model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name, device=device)
        self.model = model
        slug = re.sub(r"[^A-Za-z0-9]+", "_", model_name).strip("_")
        self.cache = Checkpoint(Path(cache_dir) / f"rerank_{slug}.json") if cache_dir else None
        self.flush_every = flush_every
        self._pending = 0

    def score(self, qid: str, query: str, unit_ids: Sequence[str], texts: Sequence[str]) -> np.ndarray:
        # keys include text hashes, so a reused id with different text is never served stale
        qkey = f"{qid}#{stable_hash(query, length=10)}"
        keys = [_pair_key(u, t) for u, t in zip(unit_ids, texts)]
        cached: dict[str, float] = dict(self.cache.get(qkey, {})) if self.cache else {}
        missing = [i for i, k in enumerate(keys) if k not in cached]
        if missing:
            pairs = [(query, texts[i]) for i in missing]
            preds = self.model.predict(
                pairs, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True
            )
            preds = np.asarray(preds, dtype=np.float64).reshape(-1)
            for i, s in zip(missing, preds):
                cached[keys[i]] = float(s)
            if self.cache:
                self.cache.put(qkey, cached, flush=False)
                self._pending += 1
                if self._pending >= self.flush_every:
                    self.flush()
        return np.array([cached[k] for k in keys], dtype=np.float64)

    def flush(self) -> None:
        if self.cache and self._pending:
            self.cache.flush()
            self._pending = 0
