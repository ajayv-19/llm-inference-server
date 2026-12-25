"""Synthetic request load: Poisson arrivals over a fixed prompt pool.

Fixed seed, so the naive and batched schedulers replay a byte-identical request
stream: same prompts, same max_new_tokens, same arrival offsets. Any difference
in the measured numbers is attributable to the scheduler and nothing else.
"""

from __future__ import annotations

import numpy as np

from model_server import Request

PROMPT_POOL = [
    "The transformer architecture works by",
    "In distributed systems, consistency means",
    "To optimize GPU memory usage during inference,",
    "The main difference between INT8 and FP16 quantization is",
    "A KV cache stores",
    "When serving large language models at scale,",
    "The bottleneck in autoregressive decoding is",
    "Operator fusion in a deep learning compiler",
    "Semiconductor yield is affected by",
    "Predictive maintenance models typically use",
    "Batching improves throughput because",
    "The attention mechanism computes",
    "Model parallelism differs from data parallelism in that",
    "A discrete-event simulation models",
    "Knowledge distillation transfers",
    "Structured pruning removes",
]


def generate_load(n_requests: int = 200, arrival_rate: float = 8.0,
                  min_new_tokens: int = 16, max_new_tokens: int = 48,
                  seed: int = 42) -> list[Request]:
    """Poisson arrivals at `arrival_rate` requests/second.

    Arrival times are *relative offsets from t=0*; the benchmark converts them
    to wall-clock at run start. max_new_tokens varies per request, which is what
    makes batching non-trivial: a batch runs until its longest member finishes,
    so mixed lengths waste compute on the sequences that finished early.
    """
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / arrival_rate, size=n_requests)
    offsets = np.cumsum(gaps)

    reqs = []
    for i in range(n_requests):
        reqs.append(Request(
            rid=i,
            prompt=PROMPT_POOL[int(rng.integers(0, len(PROMPT_POOL)))],
            max_new_tokens=int(rng.integers(min_new_tokens, max_new_tokens + 1)),
            arrival_time=float(offsets[i]),
        ))

    print(f"[load] {n_requests} requests, Poisson rate={arrival_rate}/s, "
          f"span={offsets[-1]:.1f}s, seed={seed}")
    print(f"[load] max_new_tokens: min={min(r.max_new_tokens for r in reqs)} "
          f"max={max(r.max_new_tokens for r in reqs)} "
          f"mean={np.mean([r.max_new_tokens for r in reqs]):.1f}")
    return reqs
