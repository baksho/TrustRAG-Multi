"""Dense bi-encoder retrieval with resumable, sharded embedding caches."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ..utils import ensure_dir, load_json, save_json, save_npy, stable_hash

# Query/passage prefixes the model authors recommend. Applied manually so the
# behaviour does not depend on the installed sentence-transformers version.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def default_prefixes(model_name: str) -> tuple[str, str]:
    name = model_name.lower()
    if "e5" in name:
        return "query: ", "passage: "
    if "bge" in name and "-en" in name:
        return BGE_QUERY_INSTRUCTION, ""
    return "", ""


class DenseEncoder:
    """Thin wrapper around a SentenceTransformer.

    ``model`` can be injected (any object with a SentenceTransformer-style
    ``encode``), which the tests use to run offline.
    """

    def __init__(
        self,
        model_name: str,
        model=None,
        device: str | None = None,
        batch_size: int = 64,
        prefixes: tuple[str, str] | None = None,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.query_prefix, self.passage_prefix = prefixes or default_prefixes(model_name)
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device=device)
        self.model = model

    @property
    def slug(self) -> str:
        return re.sub(r"[^A-Za-z0-9]+", "_", self.model_name).strip("_")

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        emb = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(emb, dtype=np.float32)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts])

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.passage_prefix + t for t in texts])


def cached_encode(
    texts: Sequence[str],
    encode_fn: Callable[[Sequence[str]], np.ndarray],
    cache_dir: str | Path,
    shard_size: int = 2048,
    progress: bool = True,
) -> np.ndarray:
    """Encode ``texts`` shard by shard; finished shards are reused on rerun.

    ``cache_dir`` must be specific to (model, texts); use ``cache_key``.
    A disconnect loses at most one shard of work.
    """
    cache_dir = ensure_dir(cache_dir)
    n = len(texts)
    meta_path = cache_dir / "meta.json"
    meta = {"n": n, "shard_size": shard_size, "texts_hash": stable_hash(list(texts))}
    if meta_path.exists():
        if load_json(meta_path) != meta:
            raise RuntimeError(f"Cache {cache_dir} was built for different inputs; delete it or change the key.")
    else:
        save_json(meta, meta_path)

    n_shards = (n + shard_size - 1) // shard_size
    iterator = range(n_shards)
    todo = [s for s in iterator if not (cache_dir / f"shard_{s:05d}.npy").exists()]
    if progress and todo:  # no bar when everything comes from the cache
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, desc=f"encode {cache_dir.name}", leave=False)
        except ImportError:
            pass
    parts = []
    for s in iterator:
        path = cache_dir / f"shard_{s:05d}.npy"
        if path.exists():
            parts.append(np.load(path))
            continue
        arr = np.asarray(encode_fn(texts[s * shard_size : (s + 1) * shard_size]), dtype=np.float32)
        save_npy(arr, path)
        parts.append(arr)
    if not parts:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(parts, axis=0)


def cache_key(model_slug: str, kind: str, texts: Sequence[str]) -> str:
    return f"{model_slug}__{kind}__{stable_hash(list(texts))}"
