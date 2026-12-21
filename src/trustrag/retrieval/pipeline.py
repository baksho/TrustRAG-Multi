"""Retrieval pipeline: first stage (BM25 / dense / hybrid) -> optional reranker.

One ``RetrievalConfig`` describes one row of the ablation grid. The
``HybridRetriever`` precomputes everything that is shared between configs
(BM25 index, unit and query embeddings) once, so a whole grid runs cheaply.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from ..schema import EVIDENCE_TYPES, QAExample
from ..store import DocumentStore
from .bm25 import BM25Index
from .dense import DenseEncoder, cache_key, cached_encode
from .fusion import convex_fusion, ranks, rrf_fusion
from .reranker import CrossEncoderReranker

METHODS = ("bm25", "dense", "hybrid_minmax", "hybrid_rrf")
SCOPES = ("document", "corpus")


@dataclass(frozen=True)
class RetrievalConfig:
    method: str = "hybrid_minmax"
    alpha: float = 0.5               # weight on dense (hybrid_minmax only)
    k_candidates: int = 50           # top-k per retriever forming the fusion pool
    rerank: bool = False
    rerank_depth: int = 30           # first-stage candidates passed to the reranker
    evidence_types: tuple[str, ...] = EVIDENCE_TYPES
    scope: str = "document"          # QASPER questions are about one paper
    k_rrf: int = 60
    name: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}")
        if not set(self.evidence_types) <= set(EVIDENCE_TYPES) or not self.evidence_types:
            raise ValueError(f"evidence_types must be a non-empty subset of {EVIDENCE_TYPES}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["evidence_types"] = list(self.evidence_types)
        return d

    @property
    def key(self) -> str:
        from ..utils import stable_hash

        d = self.to_dict()
        d.pop("name")
        return stable_hash(d)


class HybridRetriever:
    def __init__(
        self,
        store: DocumentStore,
        encoder: DenseEncoder | None,
        cache_dir: str | Path,
        reranker: CrossEncoderReranker | None = None,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        bm25: BM25Index | None = None,
    ):
        self.store = store
        self.encoder = encoder
        self.reranker = reranker
        self.cache_dir = Path(cache_dir)
        # ``bm25`` lets several retrievers over the same store (one per encoder) share one index;
        # it must have been built from this store with the same k1 and b.
        if bm25 is not None and (bm25.k1, bm25.b) != (bm25_k1, bm25_b):
            raise ValueError("a shared BM25 index must use the same k1 and b")
        self.bm25 = bm25 if bm25 is not None else BM25Index([u.text for u in store.units], k1=bm25_k1, b=bm25_b)
        self.unit_emb: np.ndarray | None = None
        self.query_emb: dict[str, np.ndarray] = {}
        self._signature = {
            "store": store.fingerprint(),
            "encoder": encoder.model_name if encoder else None,
            "prefixes": [encoder.query_prefix, encoder.passage_prefix] if encoder else None,
            "reranker": reranker.model_name if reranker else None,
            "bm25": [bm25_k1, bm25_b],
        }

    def set_reranker(self, reranker: CrossEncoderReranker | None) -> None:
        """Swap the reranker (e.g. to compare several) and keep the signature honest.

        The signature enters every result file's key, so results obtained with
        different rerankers can never be mistaken for each other.
        """
        self.reranker = reranker
        self._signature["reranker"] = reranker.model_name if reranker else None

    @property
    def signature(self) -> dict:
        """Everything besides the config that determines retrieval results."""
        return dict(self._signature)

    # ---- shared precomputation -------------------------------------------
    def prepare_units(self) -> None:
        """Embed all units once (resumable cache). No-op without an encoder."""
        if self.encoder is None:
            return
        texts = [u.text for u in self.store.units]
        self.unit_emb = cached_encode(
            texts,
            self.encoder.encode_passages,
            self.cache_dir / "emb" / cache_key(self.encoder.slug, "units", texts),
        )

    def embed_query(self, qid: str, question: str) -> None:
        """Embed one ad-hoc question (not cached) so ``retrieve`` can serve it.

        For interactive use (the demo); batch evaluation uses ``prepare``.
        """
        if self.encoder is None:
            raise RuntimeError("embed_query needs an encoder")
        self.query_emb[qid] = self.encoder.encode_queries([question])[0]

    def prepare(self, examples: Sequence[QAExample]) -> None:
        """Embed all units and all questions once (resumable caches)."""
        if self.encoder is None:
            return
        self.prepare_units()
        qtexts = [e.question for e in examples]
        q = cached_encode(
            qtexts,
            self.encoder.encode_queries,
            self.cache_dir / "emb" / cache_key(self.encoder.slug, "queries", qtexts),
        )
        self.query_emb = {e.qid: q[i] for i, e in enumerate(examples)}

    # ---- retrieval --------------------------------------------------------
    def _rows(self, ex: QAExample, cfg: RetrievalConfig) -> np.ndarray:
        doc = ex.doc_id if cfg.scope == "document" else None
        return np.asarray(self.store.rows(doc_id=doc, evidence_types=cfg.evidence_types), dtype=np.int64)

    def _dense_scores(self, ex: QAExample, rows: np.ndarray) -> np.ndarray:
        if self.unit_emb is None or ex.qid not in self.query_emb:
            raise RuntimeError("Dense scores need an encoder and prepare(examples) first")
        return self.unit_emb[rows] @ self.query_emb[ex.qid]

    @staticmethod
    def _fuse(d: np.ndarray, b: np.ndarray, cfg: RetrievalConfig) -> tuple[np.ndarray, np.ndarray]:
        """Rank the scope by a fusion of dense scores ``d`` and BM25 scores ``b``."""
        if cfg.method == "hybrid_minmax":
            pool, fused = convex_fusion(d, b, cfg.alpha, cfg.k_candidates)
        else:
            pool, fused = rrf_fusion(d, b, cfg.k_candidates, cfg.k_rrf)
        o = np.argsort(-fused, kind="stable")
        ranked_pos, ranked_scores = pool[o], fused[o]
        # Units outside the fusion pool are appended after it, ordered by RRF
        # over the whole scope, so the ranking always covers the scope
        # (needed for recall@k with large k). Their score is NaN: they were
        # never scored by the fusion rule.
        rest = np.setdiff1d(np.arange(len(d)), pool)
        if len(rest):
            rrf_all = 1.0 / (cfg.k_rrf + ranks(d)) + 1.0 / (cfg.k_rrf + ranks(b))
            rest = rest[np.argsort(-rrf_all[rest], kind="stable")]
            ranked_pos = np.concatenate([ranked_pos, rest])
            ranked_scores = np.concatenate([ranked_scores, np.full(len(rest), np.nan)])
        return ranked_pos, ranked_scores

    def retrieve_alpha_sweep(
        self, ex: QAExample, cfg: RetrievalConfig, alphas: Sequence[float]
    ) -> dict[float, list[str]]:
        """First-stage ranked unit ids for several fusion weights, scoring once.

        Dense and BM25 scores of the question are computed a single time and
        re-fused for each alpha, which is how the fusion weight is tuned
        cheaply. Gives the same ranking as ``retrieve`` with
        ``replace(cfg, alpha=a)`` (tested). ``cfg`` must be hybrid_minmax
        without reranking.
        """
        from dataclasses import replace

        if cfg.method != "hybrid_minmax" or cfg.rerank:
            raise ValueError("alpha sweep needs a hybrid_minmax config without reranking")
        rows = self._rows(ex, cfg)
        if len(rows) == 0:
            return {float(a): [] for a in alphas}
        d = self._dense_scores(ex, rows)
        b = self.bm25.scores(ex.question, rows)
        out = {}
        for a in alphas:
            pos, _ = self._fuse(d, b, replace(cfg, alpha=float(a)))
            out[float(a)] = [self.store.units[rows[p]].unit_id for p in pos]
        return out

    def retrieve(self, ex: QAExample, cfg: RetrievalConfig, top_k: int | None = None) -> list[tuple[str, float]]:
        """Ranked (unit_id, score) list over the configured scope."""
        rows = self._rows(ex, cfg)
        if len(rows) == 0:
            return []
        if cfg.method in ("bm25", "dense"):
            s = self.bm25.scores(ex.question, rows) if cfg.method == "bm25" else self._dense_scores(ex, rows)
            order = np.argsort(-s, kind="stable")
            ranked_pos, ranked_scores = order, s[order]
        else:
            d = self._dense_scores(ex, rows)
            b = self.bm25.scores(ex.question, rows)
            ranked_pos, ranked_scores = self._fuse(d, b, cfg)

        ranked = [
            (self.store.units[rows[p]].unit_id, float(s)) for p, s in zip(ranked_pos, ranked_scores)
        ]

        if cfg.rerank:
            if self.reranker is None:
                raise RuntimeError("cfg.rerank=True but no reranker was given")
            head, tail = ranked[: cfg.rerank_depth], ranked[cfg.rerank_depth :]
            ids = [u for u, _ in head]
            rs = self.reranker.score(ex.qid, ex.question, ids, [self.store[u].text for u in ids])
            head = [(ids[i], float(rs[i])) for i in np.argsort(-rs, kind="stable")]
            ranked = head + [(u, s) for u, s in tail]
        return ranked[:top_k] if top_k else ranked
