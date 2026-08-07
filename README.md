# Batched LLM Inference Server with KV-Cache Management

From-scratch dynamic request-batching inference server with KV-cache reuse, benchmarked against a naive one-request-at-a-time baseline.

## Stack
- **PyTorch** · HuggingFace Transformers · distilgpt2 · NVIDIA L4

## What it does
- Schedules Poisson-arrival text-generation requests via batch-size and timeout-window admission
- Implements KV-cache reuse using past key-values and left-padded attention masks
- Profiles a batch-size sweep (1–16) to locate the throughput/latency knee

## Results
| Metric | Naive (batch=1) | Batched + KV-cache | Improvement |
|--------|----------------|-------------------|-------------|
| Throughput | 5.7 req/s | 8.2 req/s | **+43%** |
| Tokens/s | baseline | — | **+73%** |
| p99 tail latency | 10.8s | 0.53s | **−95%** |

- Moved the system from an overloaded regime into stable operation under sustained concurrent load
- Batch-size sweep identified optimal admission window before diminishing returns

## Design scope
Static batching implemented; design documented against production continuous batching (vLLM-style PagedAttention) to map tradeoffs clearly — relevant to LLM serving-engine work.

## Run
```bash
pip install torch transformers
python inference_server.py
```

## Project context
Built to demonstrate LLM inference stack skills. Maps to serving throughput, KV-cache management, and batching optimization JD language at NVIDIA and similar ML infrastructure roles.
