"""The two schedulers under comparison.

Both consume the same `Request` list and honour each request's arrival time --
a request cannot be served before it arrives. This is what makes the comparison
meaningful: the batched scheduler's advantage has to come from batching, not
from being handed all the work up front.

Timing uses time.perf_counter() (monotonic wall clock), never process time.
"""

from __future__ import annotations

import copy
import time

from model_server import ModelWrapper, Request


def _wait_until(t0: float, offset: float) -> None:
    """Block until `offset` seconds after run start, if that moment is future."""
    remaining = (t0 + offset) - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)


def run_naive(server: ModelWrapper, requests: list[Request]) -> dict:
    """Baseline: strictly one request at a time, in arrival order.

    If the arrival rate exceeds what the model can serve sequentially, the queue
    grows without bound and latency climbs -- which is the point of the
    comparison, and is reported rather than hidden.
    """
    reqs = [copy.copy(r) for r in requests]
    t0 = time.perf_counter()
    total_tokens = 0

    for r in reqs:
        _wait_until(t0, r.arrival_time)      # cannot start before it arrives
        r.start_time = time.perf_counter() - t0
        texts, n_new = server.generate([r.prompt], r.max_new_tokens)
        r.finish_time = time.perf_counter() - t0
        r.output = texts[0]
        r.n_generated = n_new
        r.batch_size_used = 1
        total_tokens += n_new

    wall = time.perf_counter() - t0
    return {"requests": reqs, "wall_seconds": wall, "total_tokens": total_tokens,
            "scheduler": "naive"}


def run_batched(server: ModelWrapper, requests: list[Request],
                max_batch_size: int = 8, window_s: float = 0.050) -> dict:
    """Static batching: admit up to `max_batch_size` requests, or whatever has
    arrived within `window_s` of the first one, whichever comes first.

    Admission policy:
      1. Wait for the next request to arrive.
      2. Open a window of `window_s`. Admit every request that has already
         arrived or arrives during the window, up to max_batch_size.
      3. Close the batch and generate.

    All sequences in a batch run for max(max_new_tokens) steps, because
    HuggingFace's `generate` advances the whole batch in lockstep. That wasted
    compute on early-finishing sequences is precisely what continuous batching
    exists to reclaim, and it is visible in the tokens/sec numbers.
    """
    reqs = [copy.copy(r) for r in requests]
    pending = sorted(reqs, key=lambda r: r.arrival_time)
    t0 = time.perf_counter()
    total_tokens = 0
    batch_sizes = []
    i = 0

    while i < len(pending):
        # 1. wait for the head-of-line request to arrive
        _wait_until(t0, pending[i].arrival_time)

        # 2. collect everything already arrived, then hold the window open
        batch = [pending[i]]
        i += 1
        window_deadline = time.perf_counter() + window_s
        while i < len(pending) and len(batch) < max_batch_size:
            now = time.perf_counter() - t0
            if pending[i].arrival_time <= now:
                batch.append(pending[i])
                i += 1
            elif (t0 + pending[i].arrival_time) <= window_deadline:
                _wait_until(t0, pending[i].arrival_time)
                batch.append(pending[i])
                i += 1
            else:
                break

        # 3. run the batch
        start = time.perf_counter() - t0
        for r in batch:
            r.start_time = start
        max_new = max(r.max_new_tokens for r in batch)
        texts, n_new = server.generate([r.prompt for r in batch], max_new)
        done = time.perf_counter() - t0

        for r, txt in zip(batch, texts):
            r.finish_time = done
            r.output = txt
            r.batch_size_used = len(batch)
        # Attribute generated tokens evenly; the batch total is what matters.
        for r in batch:
            r.n_generated = n_new // len(batch)
        total_tokens += n_new
        batch_sizes.append(len(batch))

    wall = time.perf_counter() - t0
    return {"requests": reqs, "wall_seconds": wall, "total_tokens": total_tokens,
            "scheduler": "batched", "batch_sizes": batch_sizes,
            "max_batch_size": max_batch_size, "window_s": window_s}
