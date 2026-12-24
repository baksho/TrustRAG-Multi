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
        self.signature = {"model": model_name, "revision": revision, "load_in_4bit": load_in_4bit, "decoding": "greedy",
                          "dtype": dtype if torch.cuda.is_available() else "float32"}

    def generate(self, batch: Sequence[Messages], max_new_tokens: int = 400) -> list[str]:
        import torch

        out: list[str] = []
        for i in range(0, len(batch), self.batch_size):
            chunk = batch[i : i + self.batch_size]
            prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in chunk]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
            if enc["input_ids"].shape[1] > self.max_input_tokens:
                raise ValueError(f"prompt of {enc['input_ids'].shape[1]} tokens exceeds max_input_tokens="
                                 f"{self.max_input_tokens}; lower the evidence budget")
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            out.extend(self.tok.batch_decode(new, skip_special_tokens=True))
        return [o.strip() for o in out]
