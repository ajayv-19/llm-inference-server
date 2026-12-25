"""Run naive vs batched over an identical request stream and report the tradeoff.

The expected and honest result: batching raises throughput and *may raise* p50
latency, because a request that would have been served immediately now waits
for its batch window to close. Throughput and latency are reported side by side
rather than cherry-picking the flattering one.
"""

import argparse
import json
import os
import platform
import subprocess

import numpy as np
import torch

from load_generator import generate_load
from model_server import ModelWrapper
from schedulers import run_batched, run_naive


def hardware() -> dict:
    cpu = "unknown"
    try:
        if platform.system() == "Darwin":
            cpu = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        else:
            cpu = subprocess.check_output(
                ["bash", "-lc", "grep -m1 'model name' /proc/cpuinfo"],
                text=True).split(":", 1)[1].strip()
    except Exception:
        pass
    info = {"cpu": cpu, "arch": platform.machine(), "cores": os.cpu_count(),
            "torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return info


def summarize(run: dict) -> dict:
    reqs = run["requests"]
    lat = np.array([r.latency for r in reqs])
    wait = np.array([r.queue_wait for r in reqs])
    svc = np.array([r.service_time for r in reqs])
    wall = run["wall_seconds"]
    s = {
        "scheduler": run["scheduler"],
        "n_requests": len(reqs),
        "wall_seconds": wall,
        "total_new_tokens": run["total_tokens"],
        "throughput_req_per_s": len(reqs) / wall,
        "throughput_tokens_per_s": run["total_tokens"] / wall,
        "latency_p50_s": float(np.percentile(lat, 50)),
        "latency_p95_s": float(np.percentile(lat, 95)),
        "latency_p99_s": float(np.percentile(lat, 99)),
        "latency_mean_s": float(lat.mean()),
        "latency_max_s": float(lat.max()),
        "queue_wait_p50_s": float(np.percentile(wait, 50)),
        "queue_wait_p95_s": float(np.percentile(wait, 95)),
        "service_time_p50_s": float(np.percentile(svc, 50)),
    }
    if "batch_sizes" in run:
        bs = np.array(run["batch_sizes"])
        s.update({
            "n_batches": int(bs.size),
            "batch_size_mean": float(bs.mean()),
            "batch_size_max": int(bs.max()),
            "batch_size_p50": float(np.percentile(bs, 50)),
            "max_batch_size_config": run["max_batch_size"],
            "window_s_config": run["window_s"],
        })
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="distilgpt2")
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--rate", type=float, default=8.0, help="Poisson arrivals/sec")
    p.add_argument("--max-batch-size", type=int, default=8)
    p.add_argument("--window", type=float, default=0.050)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/benchmark.json")
    args = p.parse_args()

    os.makedirs("results", exist_ok=True)
    torch.manual_seed(args.seed)

    hw = hardware()
    print(f"[bench] hardware: {hw}")

    server = ModelWrapper(args.model).load()
    server.warmup()

    reqs = generate_load(args.requests, args.rate, seed=args.seed)

    print("\n[bench] === naive (one request at a time) ===")
    naive = run_naive(server, reqs)
    s_naive = summarize(naive)
    print(f"[bench] wall={s_naive['wall_seconds']:.1f}s  "
          f"{s_naive['throughput_req_per_s']:.2f} req/s  "
          f"{s_naive['throughput_tokens_per_s']:.1f} tok/s  "
          f"p50={s_naive['latency_p50_s']:.3f}s p95={s_naive['latency_p95_s']:.3f}s "
          f"p99={s_naive['latency_p99_s']:.3f}s")

    print(f"\n[bench] === batched (max_bs={args.max_batch_size}, "
          f"window={args.window * 1000:.0f}ms) ===")
    batched = run_batched(server, reqs, args.max_batch_size, args.window)
    s_batched = summarize(batched)
    print(f"[bench] wall={s_batched['wall_seconds']:.1f}s  "
          f"{s_batched['throughput_req_per_s']:.2f} req/s  "
          f"{s_batched['throughput_tokens_per_s']:.1f} tok/s  "
          f"p50={s_batched['latency_p50_s']:.3f}s p95={s_batched['latency_p95_s']:.3f}s "
          f"p99={s_batched['latency_p99_s']:.3f}s")
    print(f"[bench] mean batch size {s_batched['batch_size_mean']:.2f} "
          f"over {s_batched['n_batches']} batches")

    comp = {
        "throughput_req_gain_pct":
            100 * (s_batched["throughput_req_per_s"] / s_naive["throughput_req_per_s"] - 1),
        "throughput_tok_gain_pct":
            100 * (s_batched["throughput_tokens_per_s"] / s_naive["throughput_tokens_per_s"] - 1),
        "wall_reduction_pct":
            100 * (1 - s_batched["wall_seconds"] / s_naive["wall_seconds"]),
        "p50_change_pct":
            100 * (s_batched["latency_p50_s"] / s_naive["latency_p50_s"] - 1),
        "p95_change_pct":
            100 * (s_batched["latency_p95_s"] / s_naive["latency_p95_s"] - 1),
        "p99_change_pct":
            100 * (s_batched["latency_p99_s"] / s_naive["latency_p99_s"] - 1),
    }
    print("\n[bench] === batched vs naive ===")
    print(f"[bench] throughput  {comp['throughput_req_gain_pct']:+.1f}% req/s   "
          f"{comp['throughput_tok_gain_pct']:+.1f}% tok/s")
    print(f"[bench] latency     p50 {comp['p50_change_pct']:+.1f}%   "
          f"p95 {comp['p95_change_pct']:+.1f}%   p99 {comp['p99_change_pct']:+.1f}%")
    print("[bench] (a positive latency change is the expected batching tradeoff, "
          "not a bug)")

    with open(args.out, "w") as f:
        json.dump({
            "hardware": hw,
            "config": {
                "model": args.model, "n_requests": args.requests,
                "arrival_rate_per_s": args.rate, "seed": args.seed,
                "max_batch_size": args.max_batch_size, "window_s": args.window,
                "decoding": "greedy (do_sample=False), use_cache=True",
                "padding": "left (required for decoder-only batched generation)",
            },
            "naive": s_naive, "batched": s_batched, "comparison": comp,
        }, f, indent=2)

    with open("results/per_request.json", "w") as f:
        json.dump({
            name: [{"rid": r.rid, "arrival": r.arrival_time,
                    "start": r.start_time, "finish": r.finish_time,
                    "latency": r.latency, "queue_wait": r.queue_wait,
                    "max_new_tokens": r.max_new_tokens,
                    "batch_size": r.batch_size_used} for r in run["requests"]]
            for name, run in (("naive", naive), ("batched", batched))
        }, f)

    # A couple of real generations, so the README can show the server works.
    with open("results/sample_outputs.txt", "w") as f:
        for r in batched["requests"][:5]:
            f.write(f"--- request {r.rid} (batch size {r.batch_size_used}) ---\n")
            f.write(f"PROMPT: {r.prompt}\n")
            f.write(f"OUTPUT: {r.output}\n\n")

    print(f"\n[bench] wrote {args.out}, results/per_request.json, "
          f"results/sample_outputs.txt")


if __name__ == "__main__":
    main()
