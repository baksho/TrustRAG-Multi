"""Pluggable chat language models for grounded generation.

A generator is any object with ``signature`` (a dict that identifies model and decoding, used in cache keys) and
``generate(batch_of_messages, max_new_tokens) -> list[str]``. ``HFChatLLM`` is the real one; ``trustrag.offline.ExtractiveStubLLM`` is the
offline stand-in used by tests and the notebook's smoke mode.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

Messages = list[dict[str, str]]          # [{"role": "system"|"user"|"assistant", "content": ...}, ...]


class ChatLLM(Protocol):
    signature: dict[str, Any]

    def generate(self, batch: Sequence[Messages], max_new_tokens: int = 400) -> list[str]: ...


def hf_signature(model_name: str, revision: str | None, load_in_4bit: bool, dtype: str = "float16") -> dict[str, Any]:
    """The identity of a Hugging Face generator for cache keys, computable without loading the model."""
    try:
        import torch

        cuda = torch.cuda.is_available()
    except ImportError:
        cuda = False
    return {"model": model_name, "revision": revision, "load_in_4bit": load_in_4bit, "decoding": "greedy",
            "dtype": dtype if cuda else "float32"}


class HFChatLLM:
    """A Hugging Face causal chat model with greedy decoding, optionally in 4-bit (bitsandbytes, needs a GPU).

    Greedy decoding makes a run reproducible up to GPU non-determinism; there is no sampling and no seed.
    Prompts in a batch are left-padded. A prompt longer than ``max_input_tokens`` is an error, not silently cut
    (the evidence set is bounded upstream, so this should not happen).
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        load_in_4bit: bool = True,
        batch_size: int = 8,
        max_input_tokens: int = 6000,
        device_map: str | None = "auto",
        dtype: str = "float16",
        revision: str | None = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name, self.batch_size, self.max_input_tokens = model_name, batch_size, max_input_tokens
        self.tok = AutoTokenizer.from_pretrained(model_name, revision=revision, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw: dict[str, Any] = {"revision": revision}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=getattr(torch, dtype))
        else:
            kw["torch_dtype"] = getattr(torch, dtype) if torch.cuda.is_available() else torch.float32
        if device_map:
            kw["device_map"] = device_map
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
        self.signature = hf_signature(model_name, revision, load_in_4bit, dtype)

    def _is_oom(self, exc: BaseException) -> bool:
        return "out of memory" in str(exc).lower() or exc.__class__.__name__ == "OutOfMemoryError"

    def _generate_chunk(self, chunk: Sequence[Messages], max_new_tokens: int) -> list[str]:
        import torch

        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in chunk]
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
        if enc["input_ids"].shape[1] > self.max_input_tokens:
            raise ValueError(f"prompt of {enc['input_ids'].shape[1]} tokens exceeds max_input_tokens="
                             f"{self.max_input_tokens}; lower the evidence budget")
        with torch.no_grad():
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        return self.tok.batch_decode(new, skip_special_tokens=True)

    def _generate_safe(self, chunk: Sequence[Messages], max_new_tokens: int) -> list[str]:
        """Run a chunk; on a GPU out-of-memory error free the cache, halve the batch size and retry (down to one prompt)."""
        try:
            return self._generate_chunk(chunk, max_new_tokens)
        except Exception as exc:  # noqa: BLE001
            if not self._is_oom(exc):
                raise
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(chunk) == 1:
                raise RuntimeError("out of GPU memory with a batch of one prompt: lower max_new_tokens or the evidence budget, "
                                   "use a smaller model, or restart the runtime") from exc
            half = max(1, len(chunk) // 2)
            self.batch_size = min(self.batch_size, half)       # stay at the size that fits
            print(f"[HFChatLLM] out of memory with {len(chunk)} prompts; batch size is now {self.batch_size}")
            return self._generate_safe(chunk[:half], max_new_tokens) + self._generate_safe(chunk[half:], max_new_tokens)

    def generate(self, batch: Sequence[Messages], max_new_tokens: int = 400) -> list[str]:
        """Greedy replies in the order of ``batch``. Prompts are sorted by length first so that padding (and memory) stays small."""
        lengths = [sum(len(m["content"]) for m in msgs) for msgs in batch]
        order = sorted(range(len(batch)), key=lambda j: lengths[j])
        out: list[str] = [""] * len(batch)
        pos = 0
        while pos < len(order):
            idx = order[pos : pos + self.batch_size]
            for j, text in zip(idx, self._generate_safe([batch[j] for j in idx], max_new_tokens)):
                out[j] = text
            pos += len(idx)
        return [o.strip() for o in out]


class LazyHFChatLLM:
    """A generator that loads its weights only when a prompt must really be generated, and can give the memory back.

    ``signature`` is known without loading, so a run whose answers are all in the checkpoints finishes without ever touching
    the GPU. ``release()`` deletes the model and empties the CUDA cache; the next ``generate`` loads it again (used by
    ``run_generation_resilient`` to recover from an out-of-memory error with a smaller batch, and between generators).
    ``batch_size`` survives a release, so a reduced size is kept.
    """

    def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct", load_in_4bit: bool = True, batch_size: int = 4,
                 revision: str | None = None, loader=None, **kwargs):
        self.model_name, self.batch_size = model_name, batch_size
        self._kwargs = dict(load_in_4bit=load_in_4bit, revision=revision, **kwargs)
        self._loader = loader or (lambda **kw: HFChatLLM(model_name, **kw))
        self._inner = None
        self.loads = 0
        self.signature = hf_signature(model_name, revision, load_in_4bit, kwargs.get("dtype", "float16"))

    @property
    def loaded(self) -> bool:
        return self._inner is not None

    def generate(self, batch: Sequence[Messages], max_new_tokens: int = 400) -> list[str]:
        if self._inner is None:
            self._inner = self._loader(batch_size=self.batch_size, **self._kwargs)
            self.loads += 1
        self._inner.batch_size = self.batch_size
        try:
            return self._inner.generate(batch, max_new_tokens)
        finally:
            self.batch_size = min(self.batch_size, self._inner.batch_size)   # keep a size the backoff has reduced

    def release(self) -> None:
        self._inner = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except ImportError:
            pass
