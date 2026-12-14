"""Shared helpers: seeding, atomic file IO and resumable checkpoints.

Everything that takes long on Colab writes its progress through these
helpers, so a disconnected runtime resumes where it stopped instead of
starting over. Writes are atomic (write to a temp file, then rename), so a
disconnect in the middle of a write never leaves a corrupt checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch is optional
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def save_json(obj: Any, path: str | os.PathLike) -> None:
    _atomic_write_bytes(Path(path), json.dumps(obj, indent=2, default=_json_default).encode())


def load_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(rows: Iterable[dict], path: str | os.PathLike) -> None:
    payload = "".join(json.dumps(r, default=_json_default) + "\n" for r in rows)
    _atomic_write_bytes(Path(path), payload.encode())


def load_jsonl(path: str | os.PathLike) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_npy(arr: np.ndarray, path: str | os.PathLike) -> None:
    import io

    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    _atomic_write_bytes(Path(path), buf.getvalue())


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def stable_hash(*parts: Any, length: int = 12) -> str:
    """Deterministic short hash, used to key caches by their configuration."""
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"\x00")
    return h.hexdigest()[:length]


class Checkpoint:
    """A small JSON checkpoint for resumable loops.

    Usage::

        ckpt = Checkpoint(run_dir / "alpha_search.json")
        for alpha in grid:
            key = f"{alpha:.2f}"
            if ckpt.done(key):
                continue
            ckpt.put(key, evaluate(alpha))   # saved to disk immediately
    """

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.state: dict[str, Any] = load_json(self.path) if self.path.exists() else {}

    def done(self, key: str) -> bool:
        return key in self.state

    def get(self, key: str, default: Any = None) -> Any:
        return self.state.get(key, default)

    def put(self, key: str, value: Any, flush: bool = True) -> None:
        """Store a value; ``flush=False`` defers the disk write (call ``flush()``)."""
        self.state[key] = value
        if flush:
            self.flush()

    def flush(self) -> None:
        save_json(self.state, self.path)

    def keys(self) -> list[str]:
        return list(self.state.keys())


def resolve_run_dir(prefer_drive: bool = True, name: str = "trustrag_runs") -> Path:
    """Pick a persistent output directory.

    On Colab with Google Drive mounted, outputs go to Drive so they survive a
    runtime disconnect; otherwise they go to ``./runs``.
    """
    drive_root = Path("/content/drive/MyDrive")
    if prefer_drive and drive_root.exists():
        return ensure_dir(drive_root / name)
    return ensure_dir(Path("runs"))
