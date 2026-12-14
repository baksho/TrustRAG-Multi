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
