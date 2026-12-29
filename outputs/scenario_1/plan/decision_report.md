# Deployment Decision Report

## Workload Summary

- Total requests: 500
- Input tokens: P50=3562, P90=4653.6, P99=4967.1
- Output tokens: P50=303, P90=468.1, P99=498
- Total tokens per request: P99=5356.12
- Average RPS: 0.14, Peak RPS: 0.50
- Burst ratio: 3.59
- Prefix reuse rate: 99.40%
- Prefix coverage: 100.00%
- Estimated concurrency: 1.1 (Little's law with an assumed 20ms decode + 0.5ms prefill per token — an assumption, not a measurement; see Unverified Assumptions)
- Peak concurrency: 3.9 at peak RPS (same assumption; the latency/SLO estimates below and this plan's TTFT/ITL checks are sized on this, not on the average-load figure above)
- Workload type: prefill-heavy
- Latency sensitivity: high
- Time pattern: yes (peak=0.31 RPS, valley=0.06 RPS)

## Resource Constraints

- Model: qwen3-32b (32B params, 64 layers)
- Max model length: 32768
- SLO: P95 TTFT ≤ 800.0ms, P95 ITL ≤ 45.0ms
- Max GPU count: 8
- Min quality retention: 0.99
- Min capacity headroom: 20%

## Recommended Configuration

- GPU Pool: h800-sxm (H800-80GB)
- GPU Pool Capacity: 8 GPUs
- Backend: vllm
- Replicas: 1
- Tensor Parallel: 4
- Pipeline Parallel: 1
- Precision: fp8
- KV Cache Dtype: auto
- Max Num Seqs: 16
- Max Batched Tokens: 16384
- Prefix Cache: enabled
- Chunked Prefill: enabled
- Prefill Chunk Size: 1024

## Scoring Breakdown

- Overall score: 0.8402
- Optimization objective: minimize_hourly_cost
- Confidence: 1.00

## Memory Estimation

- Estimated peak memory per GPU: 17.7 GB
- Model weight per GPU: 7.5 GB
- KV cache per token: 32768 bytes
- Full-context scenario: 32.40 GiB per GPU at 16 concurrent sequences of 32768 tokens; within the model's 95% fit limit: yes
- Scenario limitation: Modeled per-GPU weight, KV cache and declared runtime overhead, plus a fixed safety margin. It is not a measured peak or a guaranteed upper bound. Fragmentation, uneven pipeline stages, backend allocation, CPU offload and shared/unified memory are not modeled.
- KV cache sizing context: 5357 tokens per sequence (P99 of total tokens per request, rounded up, capped at max_model_len=32768)
- ⚠️ **Memory headroom is not a worst-case bound**: it is sized for 5357-token sequences, while the model accepts up to 32768 tokens. A request near max_model_len holds ~6.12× the KV of the assumed sequence, so a handful of concurrent long-context requests can exhaust the headroom above and OOM. Sizing the KV pool for the long-context share (or capping the served context) is a capacity decision this planner does not make

## Capacity & Headroom

- Estimated capacity headroom: 92.24%
- Required minimum: 20%
- Estimated memory headroom: 77.91%

## Cost Estimation

- Total GPUs: 4
- Estimated hourly cost: $14.00
- Estimated monthly cost: $10080

## Decision Rationale

- Why this tp: TP=4: the model is sharded across 4 GPUs, reducing per-GPU memory pressure; NVLink interconnect supports efficient communication at large TP; A larger TP was not chosen (e.g. TP=8): its cost is about 2.0x the recommendation, P95 TTFT improves by only about 52ms, poor value for money
- Why this max_num_seqs: Estimated concurrency too low (1.1); the batch derived from "concurrency x 1.5" falls below the floor 16 (a smaller concurrency cap drags down single-replica throughput; switching TP/PP or adding GPUs is better), so the floor 16 is used
- Why this pp: PP=1: the model fits on a single GPU after TP sharding; no pipeline needed
- Why this precision: FP8 quantization: halves memory with a negligible quality loss (~0.5%)
- Why this prefix_cache: Prefix Cache enabled: traffic prefix coverage 100%, reuse rate 99.4%, significantly reduces repeated prefill compute

## Estimated Latency

- P95 TTFT: 285.12ms (SLO: 800.0ms)
- P95 ITL: 16ms (SLO: 45.0ms)
- Estimated P99 end-to-end latency: 8237.12ms (P95 TTFT + P95 ITL × (P99 output tokens - 1) = 285.12 + 16 × 497)
- ⚠️ **Estimated end-to-end latency exceeds the declared P99 budget**: 8237.12ms > p99_e2e_ms = 8000.0ms. AutoPilot only enforces P95 TTFT and P95 ITL when choosing a plan, so this plan passes every checked constraint while still missing the end-to-end budget. Either add replicas / a faster pool to cut per-token latency, or raise p99_e2e_ms if the budget was never meant to bind

## Alternatives

| # | GPU Pool | Backend | TP | PP | Precision | KV Dtype | Replicas | Cost/hr | Score | Trade-off |
|---|----------|---------|----|----|-----------|----------|----------|---------|-------|-----------|
| 1 | h800-sxm | sglang | 4 | 1 | bf16 | fp8 | 1 | $14.0 | 0.828 | higher latency, less headroom |
| 2 | h800-sxm | sglang | 4 | 1 | bf16 | auto(→bf16) | 1 | $14.0 | 0.828 | higher latency, less headroom |
| 3 | h800-sxm | vllm | 4 | 1 | bf16 | fp8 | 1 | $14.0 | 0.822 | higher latency, less headroom |

## Confidence Assessment

- **High confidence** (1.00): Exact profile match on GPU, backend, precision and TP
- The profile file declares calibration for model undeclared, backend version undeclared, and PP values undeclared (undeclared fields have unknown coverage). The plan requests backend version >=0.6.0.

## Unverified Assumptions

- Activation memory is assumed negligible relative to model weights and KV cache
- CUDA graph memory is included in runtime overhead estimate
- KV cache is sized on the trace's P99 context (see Memory Estimation), not on max_model_len: longer requests need proportionally more KV, so the peak-memory figure and the memory headroom above are bounds for the observed workload, not worst-case guarantees
- Communication penalty factors are based on historical profiles, not measured for this specific deployment
- Per-token serving time is assumed to be 20ms/token for decode plus 0.5ms/token for prefill, not measured on this GPU. It drives both the estimated concurrency above and the batch size derived from it (max num seqs ≈ concurrency × 1.5): if real per-token latency is higher, the true concurrency and the batch size needed to serve it are larger than reported, and throughput/SLO estimates below are optimistic
- End-to-end latency is derived, not measured: the figure above multiplies P95 ITL by the trace's P99 output length (498 tokens) and adds P95 TTFT. p99_e2e_ms in slo.yaml is never used to reject candidates, so a plan can pass every checked constraint and still miss it
- Backend version floors are declared, not verified: vllm >=0.6.0, sglang >=0.4.0 come from backends.yaml and AutoPilot never inspects the deployed backend, so a binary older than the declared floor will silently serve this plan with fewer features (e.g. prefix cache / chunked prefill) than the estimates assume

## Pre-deployment Verification Recommendations

1. Run a short stress test with representative traffic to verify TTFT and ITL
2. Monitor GPU memory usage during peak load to confirm headroom
3. Validate KV cache utilization stays below 90% under peak concurrency
4. Run quality evaluation to confirm fp8 quality meets retention threshold
5. Verify prefix cache hit rate with production traffic

## P/D Disaggregation Advisory

- Trigger: prefill_dominated workload
- Suggested prefill pool: `h800-sxm`
- Suggested decode pool: `l40s-pcie`
- Rationale: Input/output token ratio is 11.8 (> 3, prefill-heavy): prefill is compute-bound and competes with decode for the same batch budget. Running prefill on the higher-memory pool and decode on a separate cheaper pool decouples TTFT from ITL.
- ⚠️ KV cache transfer and cross-pool communication overhead are not modeled; treat this as a topology-level hint, not an executable deployment plan.

