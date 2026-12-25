"""Stage 6 — grounded generation: an answer made of claims, each citing evidence tags from the set E.

``build_messages`` shows the generator the question and the tagged evidence set. ``parse_output`` reads the reply, maps cited
tags back to unit ids and **rejects every tag that is not in E** (counted, never silently kept). Uncited claims are kept and flagged,
so stage 8 can treat "no citation" as "unsupported" instead of losing the claim. ``run_generation`` does retrieval, selection and
generation for a list of questions with checkpoints, so a Colab disconnect costs at most one chunk.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..schema import QAExample
from ..utils import Checkpoint, ensure_dir, stable_hash
from .evidence import EvidenceSet, SelectionConfig, select_evidence
from .llm import ChatLLM, Messages

PROMPT_VERSION = "gen-v1"

SYSTEM = (
    "You answer questions about a document using ONLY the numbered evidence you are given. "
    "Evidence items are tagged [E1], [E2], ... and marked text, table or figure (a figure is shown through its caption or a description of it). "
    "Never use outside knowledge."
)

INSTRUCTIONS = """Reply with one JSON object and nothing else:
{"answer": "<short answer to the question>",
 "claims": [{"text": "<one self-contained statement that is part of the answer>", "evidence": ["E1"]}],
 "enough_evidence": true}

Rules:
- Every claim must list at least one evidence tag that supports it, and only tags that appear above.
- A claim states facts the cited evidence states. Do not add facts that are not in the cited evidence.
- For a yes/no question, begin the answer with Yes or No and give the claim that justifies it.
- If the evidence does not answer the question, set "enough_evidence" to false, "answer" to "Not answerable from the evidence", and "claims" to []."""


def build_messages(question: str, es: EvidenceSet) -> Messages:
    parts = []
    for it in es.items:
        block = f"[{it.tag}] ({it.evidence_type}) {it.text}"
        if it.context:
            block += f"\n    Text just before it in the document: {it.context}"
        parts.append(block)
    user = f"Evidence:\n\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}\n\n{INSTRUCTIONS}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


@dataclass
class GroundedAnswer:
    qid: str
    answer: str = ""
    claims: list[dict[str, Any]] = field(default_factory=list)   # {"text", "tags", "cites", "invalid_tags"}
    enough_evidence: bool | None = None
    parse_status: str = "failed"                                 # "json" | "fallback" | "failed"
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GroundedAnswer":
        return cls(**d)


_TAG = re.compile(r"\bE\s*(\d+)\b", re.I)


def _norm_tags(v: Any) -> list[str]:
    if v is None:
        return []
    items = v if isinstance(v, list) else [v]
    tags: list[str] = []
    for x in items:
        tags.extend(f"E{m}" for m in _TAG.findall(str(x)))
    return list(dict.fromkeys(tags))


def _claim(text: str, tags: list[str], t2u: dict[str, str]) -> dict[str, Any]:
    return {"text": text.strip(), "tags": tags,
            "cites": [t2u[t] for t in tags if t in t2u], "invalid_tags": [t for t in tags if t not in t2u]}


def _extract_json(raw: str) -> dict | None:
    text = re.sub(r"```(?:json)?", "", raw)
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_output(qid: str, raw: str, es: EvidenceSet) -> GroundedAnswer:
    """Read the generator's reply. Cited tags outside ``es`` are rejected and listed in ``invalid_tags``."""
    t2u = es.tag_to_unit()
    ga = GroundedAnswer(qid=qid, raw=raw)
    obj = _extract_json(raw)
    if obj is not None and isinstance(obj.get("claims", []), list):
        ga.parse_status = "json"
        ga.answer = str(obj.get("answer", "")).strip()
        ee = obj.get("enough_evidence")
        ga.enough_evidence = ee if isinstance(ee, bool) else None
        for c in obj.get("claims", []):
            if isinstance(c, dict):
                text = str(c.get("text", c.get("claim", ""))).strip()
                if text:
                    ga.claims.append(_claim(text, _norm_tags(c.get("evidence", c.get("cites"))), t2u))
            elif isinstance(c, str) and c.strip():
                ga.claims.append(_claim(_TAG.sub("", c), _norm_tags(c), t2u))
        return ga
    lines = [ln.strip(" -*•\t") for ln in raw.splitlines() if ln.strip()]
    lines = [ln for ln in lines if ln not in ("{", "}")]
    if lines:
        ga.parse_status = "fallback"
        ga.answer = " ".join(_TAG.sub("", ln).replace("[]", "").strip() for ln in lines)[:2000]
        for ln in lines:
            text = re.sub(r"\[\s*\]", "", _TAG.sub("", ln)).strip(" []")
            if text:
                ga.claims.append(_claim(text, _norm_tags(ln), t2u))
    return ga


@dataclass
class GenerationRun:
    name: str
    key: str
    evidence: dict[str, EvidenceSet]
    answers: dict[str, GroundedAnswer]


def run_generation(
    name: str,
    examples: Sequence[QAExample],
    retriever,
    retrieval_cfg,
    selection_cfg: SelectionConfig,
    llm: ChatLLM,
    run_dir: str | Path,
    max_new_tokens: int = 400,
    chunk: int = 32,
    retrieve_depth: int = 30,
    progress: bool = True,
) -> GenerationRun:
    """Retrieve, select evidence and generate for every example; resumable at two levels.

    Evidence sets are cached under a key made of the retrieval configuration, the retriever signature (store, encoder,
    reranker) and the selection configuration; answers additionally under the generator signature, the prompt version and
    ``max_new_tokens``. Change any of these and a new file is used, so a result can never be mistaken for another's.
    The retriever must already have run ``prepare(examples)``.
    """
    run_dir = ensure_dir(run_dir)
    ev_key = stable_hash(retrieval_cfg.key, retriever.signature, selection_cfg.key, retrieve_depth)
    key = stable_hash(ev_key, llm.signature, PROMPT_VERSION, max_new_tokens)
    ev_ck = Checkpoint(run_dir / f"{name}_evidence_{ev_key}.json")
    an_ck = Checkpoint(run_dir / f"{name}_answers_{key}.json")

    it = examples
    if progress:
        try:
            from tqdm.auto import tqdm

            it = tqdm(examples, desc=f"{name}: evidence", leave=False)
        except ImportError:
            pass
    pending = 0
    for ex in it:
        if ev_ck.done(ex.qid):
            continue
        ranked = retriever.retrieve(ex, retrieval_cfg, top_k=retrieve_depth)
        ev_ck.put(ex.qid, select_evidence(ex.qid, ranked, retriever.store, selection_cfg).to_dict(), flush=False)
        pending += 1
        if pending >= 200:
            ev_ck.flush()
            pending = 0
    ev_ck.flush()
    evidence = {ex.qid: EvidenceSet.from_dict(ev_ck.get(ex.qid)) for ex in examples}

    todo = [ex for ex in examples if not an_ck.done(ex.qid)]
    starts = range(0, len(todo), chunk)
    if progress:
        try:
            from tqdm.auto import tqdm

            starts = tqdm(starts, desc=f"{name}: generation", leave=False)
        except ImportError:
            pass
    for s in starts:
        part = todo[s : s + chunk]
        raws = llm.generate([build_messages(ex.question, evidence[ex.qid]) for ex in part], max_new_tokens)
        for ex, raw in zip(part, raws):
            an_ck.put(ex.qid, parse_output(ex.qid, raw, evidence[ex.qid]).to_dict(), flush=False)
        an_ck.flush()
    answers = {ex.qid: GroundedAnswer.from_dict(an_ck.get(ex.qid)) for ex in examples}
    return GenerationRun(name, key, evidence, answers)


def is_oom_error(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower() or exc.__class__.__name__ == "OutOfMemoryError"


def run_generation_resilient(*args, llm, max_retries: int = 3, log=print, **kwargs) -> GenerationRun:
    """``run_generation`` that survives an out-of-memory error: the generator is released (weights freed, cache emptied),
    its batch size halved, and the run restarted. Nothing is lost, because every answer chunk is already on disk and the
    restart skips it. Any other error, or an out-of-memory error after ``max_retries`` restarts, is raised."""
    for attempt in range(max_retries + 1):
        try:
            return run_generation(*args, llm=llm, **kwargs)
        except Exception as exc:  # noqa: BLE001
            if not is_oom_error(exc) or attempt == max_retries:
                raise
            if hasattr(llm, "release"):
                llm.release()
            if hasattr(llm, "batch_size"):
                llm.batch_size = max(1, llm.batch_size // 2)
            log(f"[resilient] out of memory (attempt {attempt + 1}/{max_retries}); released the model, batch size now "
                f"{getattr(llm, 'batch_size', '?')}; resuming from the checkpoint")
