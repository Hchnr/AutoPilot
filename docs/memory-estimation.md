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

Calculate `input_tokens + output_tokens` for each request. Use the 99th percentile of those totals, rounded up and capped at `max_model_len`, as `context_length`.

The plan report and terminal summary count requests whose total strictly exceeds `max_model_len` and show their share of the trace. A trace can contain oversized requests even when its P99 fits. Depending on the runtime, those requests may be truncated or rejected.

The plan records this basis in `kv_sizing_context_tokens`. The peak-memory figure assumes that context length for every concurrent sequence. For example, a request near the 32768-token window in scenario 1 holds about 6.12× the KV of the assumed 5357-token sequence. The terminal and report show this factor when the assumed length is below the model window, because a few concurrent long requests can exhaust the estimated memory headroom.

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


## Full-Context Memory Scenario

Every `plan` run calculates two per-GPU estimates using the same model and
runtime overhead as candidate generation. The P99 scenario uses the rounded
per-request total context P99 and the recommended `max_num_seqs`. The
full-context scenario assumes all specified concurrent sequences reach
`max_model_len`. By default the specified concurrency is the recommended
`max_num_seqs`; `--memory-scenario-max-seqs N` selects a value between one
and that limit without changing the plan.

The terminal and decision report show the full-context estimate.
`memory_scenarios.json` contains both scenarios, their sequence counts,
context lengths, per-GPU GiB estimates, the modeled fit result, GPU capacity,
runtime overhead and profile source. Each estimate includes the model's 10%
margin; the fit result compares against the same 95% memory limit used in
candidate generation. A full-context fit failure is advisory and does not
alter the ranking.

The scenarios are calculated estimates. Real peaks can differ because
fragmentation, backend allocation behavior, uneven pipeline stages, CPU
offload and shared or unified memory are not modeled. In particular, a CPU
or shared-memory runtime needs an independent host-memory measurement before
interpreting a per-GPU estimate.

The JSON artifact records `plan_revision_sha256` over the exact generated
`deployment_plan.yaml` bytes. Compare it against the plan before using a
stored scenario. An apply, external edit, or replacement of the plan can
make the saved scenario stale; rerun `plan` to produce an updated analysis.
In Python dry-run mode no plan file is written and this revision is null.
