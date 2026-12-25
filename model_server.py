"""Model wrapper + batching scheduler.

Scope, stated plainly
---------------------
This is a from-scratch demonstration of *static* request batching. It is NOT a
vLLM reimplementation. Specifically absent:

  * continuous / in-flight batching -- once a batch starts generating, a newly
    arrived request waits for the whole batch to finish, even if most sequences
    in it are already done.
  * PagedAttention -- the KV cache here is HuggingFace's dense `past_key_values`
    tensor, padded to the batch's longest sequence. Memory is wasted on padding
    exactly the way paged attention exists to avoid.
  * no preemption, no priority classes, no multi-GPU.

What IS implemented and measured: arrival-time-driven queueing, a batch-size /
timeout admission policy, correct left-padding and attention masking for
decoder-only batched generation, and honest end-to-end latency accounting that
includes queueing delay.

The left-padding detail
-----------------------
GPT-2 is decoder-only, so generation continues from the *last* token of each
sequence. If sequences were right-padded, the final token of a short sequence
would be a PAD token and generation would continue from padding -- producing
garbage while still looking like it worked. Left-padding puts every sequence's
real final token at the same index, which is why `padding_side="left"` is set
explicitly rather than left at the tokenizer's default.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Request:
    rid: int
    prompt: str
    max_new_tokens: int
    arrival_time: float
    start_time: float | None = None
    finish_time: float | None = None
    output: str = ""
    n_generated: int = 0
    batch_size_used: int = 1

    @property
    def latency(self) -> float:
        return self.finish_time - self.arrival_time

    @property
    def queue_wait(self) -> float:
        return self.start_time - self.arrival_time

    @property
    def service_time(self) -> float:
        return self.finish_time - self.start_time


@dataclass
class ModelWrapper:
    model_name: str = "distilgpt2"
    device: str = "auto"
    _model: object = field(default=None, init=False)
    _tok: object = field(default=None, init=False)

    def load(self):
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[server] loading {self.model_name} on {self.device}")

        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        # GPT-2 family ships no pad token. Reusing EOS is standard; the
        # attention mask is what actually keeps padding out of the computation.
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        self._tok.padding_side = "left"  # REQUIRED for decoder-only batching

        self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()

        cfg = self._model.config
        print(f"[server] params={sum(p.numel() for p in self._model.parameters()) / 1e6:.1f}M "
              f"layers={getattr(cfg, 'n_layer', '?')} ctx={getattr(cfg, 'n_positions', '?')}")
        return self

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_tokens: int) -> tuple[list[str], int]:
        """Batched greedy generation. Returns (texts, total_new_tokens).

        `use_cache=True` keeps the KV cache across decode steps -- without it
        every step would re-run attention over the full prefix and the whole
        benchmark would measure the wrong thing.
        """
        enc = self._tok(prompts, return_tensors="pt", padding=True, truncation=True,
                        max_length=512).to(self.device)

        out = self._model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,               # greedy: deterministic, comparable runs
            use_cache=True,                # KV cache across decode steps
            pad_token_id=self._tok.pad_token_id,
        )

        prompt_len = enc["input_ids"].shape[1]
        new_tokens = out[:, prompt_len:]
        texts = self._tok.batch_decode(new_tokens, skip_special_tokens=True)

        # Count real generated tokens, excluding padding produced after EOS.
        n_new = int((new_tokens != self._tok.pad_token_id).sum().item())
        return texts, n_new

    def warmup(self, n: int = 3):
        for _ in range(n):
            self.generate(["warmup prompt"], 8)
        if self.device == "cuda":
            torch.cuda.synchronize()
        print("[server] warmup complete")
