# Memory Estimation

## Purpose

The memory estimator determines whether a given configuration (model + precision + TP + PP + batch parameters) fits into GPU memory. This is the first pruning condition — configurations that fail are discarded immediately.

## Components

GPU memory during inference is consumed by three major parts:

```
┌─────────────────────────────────────────┐
│           GPU memory layout             │
├─────────────────────────────────────────┤
│  Model weights        (static)          │
│  KV Cache             (dynamic)         │
│  Runtime overhead     (semi-static)     │
│  Safety margin        (10%)             │
└─────────────────────────────────────────┘
```

## Formulas

### Model weight memory (per GPU)

```
weight_per_gpu = parameter count × bytes per param / TP / PP
```

Bytes per parameter:
| Precision | Bytes |
|------|--------|
| bf16/fp16 | 2 |
| fp8/int8  | 1 |
| int4      | 0.5 |

Example: Qwen3-32B, FP8, TP=4, PP=1
```
32 × 10⁹ × 1 / 4 / 1 = 8 × 10⁹ bytes ≈ 7.45 GB per GPU
```

### KV cache memory (per GPU)

Per-token KV cache footprint:
```
kv_per_token = 2 × num_layers × num_kv_heads × head_dim × kv_dtype_bytes / TP / PP
```

The factor 2 accounts for the K and V tensors; after PP splitting each GPU holds only `num_layers/PP` layers, hence the division by PP.
When `kv_dtype=auto`, `kv_dtype_bytes` follows the model weight precision (fp8 weights → 1 byte, bf16 → 2 bytes).

Total KV cache:
```
kv_total = kv_per_token × max_num_seqs × context_length
```

where `context_length` is set to `min(input_p99 + output_p99, max_model_len)`.

The other consequence of taking the `min` must also be stated: when `input_p99 + output_p99 > max_model_len`, over-window requests are truncated or rejected outright by the backend, so the plan's latency / throughput / memory conclusions only hold for the portion of traffic that "fits". Both the plan report and the `plan` terminal summary call this out (`P99 input + P99 output = 5000 tokens already exceeds max_model_len=4096 …`; numbers keep necessary decimal places — 4096.01 must not be rounded to 4096, hiding the over-window). This is more fundamental than any SLO violation: SLO violations mean slow; this one means requests never complete.

> This `context_length` defines what the "peak memory" actually is: it is the **peak under observed load**, not a worst-case upper bound. Under requests near `max_model_len`, the same plan's per-sequence KV would be several times the assumed value. Therefore plans record `kv_sizing_context_tokens`; the plan report writes this number in `## Memory Estimation` and explicitly warns "memory headroom is not a worst-case upper bound" whenever it is smaller than the window length, with `## Unverified Assumptions` stating the same basis. Giving only "bytes per token" and "peak 56.5 GB, headroom 29%" while omitting the context length amounts to presenting a typical value as an upper bound. The `plan` terminal summary likewise prints "memory headroom 77.8% is not a worst-case upper bound: it is computed at 5465 tokens per sequence… about 6.0× the assumed value… a few concurrent long-context requests can exhaust the headroom and OOM" — this one must not live only in the report, because what the planning side hides is precisely the reconciler's top-priority signal (OOM directly triggers concurrency reduction).

Example: Qwen3-32B, TP=4, bf16 KV, 64 concurrency × 7000 context
```
kv_per_token = 2 × 64 × 8 × 128 × 2 / 4 = 65,536 bytes
kv_total = 65,536 × 64 × 7000 ≈ 27.3 GB
```

### Runtime overhead

A fixed estimate covering:
- Activation memory during forward passes
- CUDA Graph capture buffers
- Framework internal buffers (vLLM/SGLang scheduler, tokenizer, etc.)
- Temporary tensors

Default fallback value: **7 GB** (the only default in code, `DEFAULT_RUNTIME_OVERHEAD_GB`; the "no matching profile" conservative default in `ProfileLookup` reuses the same constant, see `estimator/profile_lookup.py`).

> This value prefers `runtime_memory_overhead_gb` from the runtime profile (looked up by GPU/backend/precision/TP during candidate generation and passed into the estimator). Profiles typically carry 5.0–7.0 GB (lower for small GPUs / SGLang, higher for H-series vLLM; e.g., the recommended configurations of the three scenarios use 6.0 GB). Only when no profile matches does it fall back to the default 7 GB.

### Safety margin

A factor of 10% applied to the subtotal, to absorb:
- Memory fragmentation
- Peak vs. average allocation differences
- Unexpected spikes on long sequences

### Total formula

```
total = (model weights + KV cache + runtime overhead) × 1.10
```

> Unit note: the code consistently uses **GiB (1024³ bytes)** as its GB basis (`/ 1024**3`). Numbers in this document converted with decimal GB (10⁹) differ by roughly 7%; the code is authoritative.

## Feasibility Check

A configuration is **feasible** when:
```
total ≤ gpu_memory_gb × 0.95
```

The 0.95 factor reserves 5% of memory for the OS/drivers.

## Effect of Each Parameter on Memory

| Change | Memory effect | Trade-off |
|------|----------|------|
| TP ↑ | Weights ↓, KV ↓ | More GPUs required, higher communication overhead |
| PP ↑ | Weights ↓ | Pipeline bubble, higher latency |
| FP8 precision | Weights ↓ 50% | ~0.5% quality loss |
| FP8 KV cache | KV ↓ 50% | ~0.2% quality loss |
| max_num_seqs ↓ | KV ↓ | Lower throughput |
| Context length ↓ | KV ↓ | Long requests cannot be served |

## Limitations

- Activation memory is approximated as part of runtime overhead, not computed layer by layer
- Memory savings from PagedAttention (vLLM's block-level KV management) are not modeled
- Prefix cache shared memory is not explicitly modeled
- Extra memory overhead of speculative decoding is not considered
