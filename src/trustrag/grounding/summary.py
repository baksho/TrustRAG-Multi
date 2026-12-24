"""Descriptive statistics of a grounded-generation run (no verification yet; that is stage 7).

Everything here is computable without a verifier: how often the reply parsed, how many claims cite nothing or cite tags outside E,
what the evidence set contained (and whether it contained the gold evidence, split by evidence type), and a token-F1 of the answer
against the gold answers as a sanity check only (it says nothing about whether claims are *supported*).
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Sequence

import numpy as np
import pandas as pd

from ..evaluation.retrieval_metrics import citation_recall_at_k, full_recall_at_k, recall_by_type
from ..schema import QAExample
from ..store import DocumentStore
from .generation import GenerationRun

_ART = re.compile(r"\b(a|an|the)\b")


def _norm(s: str) -> list[str]:
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return _ART.sub(" ", s).split()


def token_f1(pred: str, gold: str) -> float:
    p, g = _norm(pred), _norm(gold)
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def per_question_table(run: GenerationRun, examples: Sequence[QAExample], store: DocumentStore) -> pd.DataFrame:
    unit_type = {u.unit_id: u.evidence_type for u in store.units}
    rows = []
    for ex in examples:
        es, ga = run.evidence[ex.qid], run.answers[ex.qid]
        ids = es.unit_ids()
        n_claims = len(ga.claims)
        cited = [u for c in ga.claims for u in c["cites"]]
        tags = [t for c in ga.claims for t in c["tags"]]
        gold_union = {u for g in ex.gold_evidence for u in g}
        r = {
            "qid": ex.qid, "doc_id": ex.doc_id, "unanswerable": ex.unanswerable,
            "parse_status": ga.parse_status, "enough_evidence": ga.enough_evidence,
            "n_claims": n_claims,
            "n_uncited": sum(1 for c in ga.claims if not c["cites"]),
            "n_tags": len(tags), "n_invalid_tags": sum(len(c["invalid_tags"]) for c in ga.claims),
            "n_cited_units": len(set(cited)),
            "cited_in_gold": (sum(u in gold_union for u in set(cited)) / len(set(cited))) if cited else np.nan,
            "e_units": len(ids), "e_words": sum(len(i.text.split()) for i in es.items),
            "e_truncated": sum(i.truncated for i in es.items), "e_duplicates_dropped": sum(d["reason"] == "duplicate" for d in es.dropped),
            "gold_in_E": citation_recall_at_k(ids, ex.gold_evidence, max(len(ids), 1)),
            "full_gold_in_E": full_recall_at_k(ids, ex.gold_evidence, max(len(ids), 1)),
        }
        for t in ("text", "table", "figure"):
            r[f"n_E_{t}"] = sum(i.evidence_type == t for i in es.items)
        for t, v in recall_by_type(ids, ex.gold_evidence, unit_type, max(len(ids), 1)).items():
            r[f"gold_in_E_{t}"] = v
        golds = [a for a in ex.answers if a]
        r["answer_f1"] = max((token_f1(ga.answer, a) for a in golds), default=np.nan) if not ex.unanswerable else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame) -> dict[str, float]:
    t = table
    claims, tags = t.n_claims.sum(), t.n_tags.sum()
    out = {
        "questions": len(t),
        "parse_json": float((t.parse_status == "json").mean()),
        "parse_fallback": float((t.parse_status == "fallback").mean()),
        "parse_failed": float((t.parse_status == "failed").mean()),
        "says_not_enough_evidence": float((t.enough_evidence == False).mean()),  # noqa: E712
        "claims_per_answer": float(t.n_claims.mean()),
        "uncited_claim_rate": float(t.n_uncited.sum() / claims) if claims else np.nan,
        "invalid_tag_rate": float(t.n_invalid_tags.sum() / tags) if tags else np.nan,
        "cited_in_gold": float(t.cited_in_gold.mean()),
        "E_units": float(t.e_units.mean()), "E_words": float(t.e_words.mean()),
        "E_truncated_unit_share": float(t.e_truncated.sum() / max(t.e_units.sum(), 1)),
        "E_duplicates_dropped": float(t.e_duplicates_dropped.mean()),
        "gold_in_E": float(t.gold_in_E.mean()), "full_gold_in_E": float(t.full_gold_in_E.mean()),
        "answer_f1_sanity": float(t.answer_f1.mean()),
    }
    for typ in ("text", "table", "figure"):
        out[f"E_share_{typ}"] = float(t[f"n_E_{typ}"].sum() / max(t.e_units.sum(), 1))
        if f"gold_in_E_{typ}" in t:
            out[f"gold_in_E_{typ}"] = float(t[f"gold_in_E_{typ}"].mean())
    return out
