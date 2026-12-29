# Deployment Decision Report

## Workload Summary

- Total requests: 400
- Input tokens: P50=1280.5, P90=4422.2, P99=5743.08
- Output tokens: P50=457.5, P90=2104.9, P99=2977.1
- Total tokens per request: P99=6211.86
- Average RPS: 0.11, Peak RPS: 0.25
- Burst ratio: 2.24
- Prefix reuse rate: 98.52%
- Prefix coverage: 50.75%
- Estimated concurrency: 1.8 (Little's law with an assumed 20ms decode + 0.5ms prefill per token — an assumption, not a measurement; see Unverified Assumptions)
- Peak concurrency: 4.1 at peak RPS (same assumption; the latency/SLO estimates below and this plan's TTFT/ITL checks are sized on this, not on the average-load figure above)
- Workload type: decode-heavy
- Latency sensitivity: high
- Time pattern: yes (peak=0.13 RPS, valley=0.07 RPS)

## Resource Constraints

- Model: qwen3-32b (32B params, 64 layers)
- Max model length: 32768
- SLO: P95 TTFT ≤ 1500.0ms, P95 ITL ≤ 50.0ms
- Max GPU count: 16
- Min quality retention: 0.98
- Min capacity headroom: 15%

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

- Overall score: 0.8742
- Optimization objective: minimize_hourly_cost
- Confidence: 1.00

## Memory Estimation

- Estimated peak memory per GPU: 18.1 GB
- Model weight per GPU: 7.5 GB
- KV cache per token: 32768 bytes
- Full-context scenario: 32.40 GiB per GPU at 16 concurrent sequences of 32768 tokens; within the model's 95% fit limit: yes
- Scenario limitation: Modeled per-GPU weight, KV cache and declared runtime overhead, plus a fixed safety margin. It is not a measured peak or a guaranteed upper bound. Fragmentation, uneven pipeline stages, backend allocation, CPU offload and shared/unified memory are not modeled.
- KV cache sizing context: 6212 tokens per sequence (P99 of total tokens per request, rounded up, capped at max_model_len=32768)
- ⚠️ **Memory headroom is not a worst-case bound**: it is sized for 6212-token sequences, while the model accepts up to 32768 tokens. A request near max_model_len holds ~5.27× the KV of the assumed sequence, so a handful of concurrent long-context requests can exhaust the headroom above and OOM. Sizing the KV pool for the long-context share (or capping the served context) is a capacity decision this planner does not make

## Capacity & Headroom

- Estimated capacity headroom: 96.31%
- Required minimum: 15%
- Estimated memory headroom: 77.33%

## Cost Estimation

- Total GPUs: 4
- Estimated hourly cost: $14.00
- Estimated monthly cost: $10080

## Decision Rationale

- Why this tp: TP=4: the model is sharded across 4 GPUs, reducing per-GPU memory pressure; NVLink interconnect supports efficient communication at large TP; A larger TP was not chosen (e.g. TP=8): its cost is about 2.0x the recommendation, P95 TTFT improves by only about 48ms, poor value for money
- Why this max_num_seqs: Estimated concurrency too low (1.8); the batch derived from "concurrency x 1.5" falls below the floor 16 (a smaller concurrency cap drags down single-replica throughput; switching TP/PP or adding GPUs is better), so the floor 16 is used
- Why this pp: PP=1: the model fits on a single GPU after TP sharding; no pipeline needed
- Why this precision: FP8 quantization: halves memory with a negligible quality loss (~0.5%)
- Why this prefix_cache: Prefix Cache enabled: traffic prefix coverage 50.75%, reuse rate 98.52%, significantly reduces repeated prefill compute

## Estimated Latency

- P95 TTFT: 277.41ms (SLO: 1500.0ms)
- P95 ITL: 16ms (SLO: 50.0ms)
- Estimated P99 end-to-end latency: 47895.01ms (P95 TTFT + P95 ITL × (P99 output tokens - 1) = 277.406666666667 + 16 × 2976.1)
- ⚠️ **Estimated end-to-end latency exceeds the declared P99 budget**: 47895.01ms > p99_e2e_ms = 15000.0ms. AutoPilot only enforces P95 TTFT and P95 ITL when choosing a plan, so this plan passes every checked constraint while still missing the end-to-end budget. Either add replicas / a faster pool to cut per-token latency, or raise p99_e2e_ms if the budget was never meant to bind

## Alternatives

| # | GPU Pool | Backend | TP | PP | Precision | KV Dtype | Replicas | Cost/hr | Score | Trade-off |
|---|----------|---------|----|----|-----------|----------|----------|---------|-------|-----------|
| 1 | h800-sxm | sglang | 4 | 1 | bf16 | fp8 | 1 | $14.0 | 0.867 | higher latency, less headroom |
| 2 | h800-sxm | sglang | 4 | 1 | bf16 | auto(→bf16) | 1 | $14.0 | 0.867 | higher latency, less headroom |
| 3 | h800-sxm | vllm | 4 | 1 | bf16 | fp8 | 1 | $14.0 | 0.863 | higher latency, less headroom |

## Confidence Assessment

- **High confidence** (1.00): Exact profile match on GPU, backend, precision and TP
- The profile file declares calibration for model undeclared, backend version undeclared, and PP values undeclared (undeclared fields have unknown coverage). The plan requests backend version >=0.6.0.

## Unverified Assumptions

- Activation memory is assumed negligible relative to model weights and KV cache
- CUDA graph memory is included in runtime overhead estimate
- KV cache is sized on the trace's P99 context (see Memory Estimation), not on max_model_len: longer requests need proportionally more KV, so the peak-memory figure and the memory headroom above are bounds for the observed workload, not worst-case guarantees
- Communication penalty factors are based on historical profiles, not measured for this specific deployment
- Per-token serving time is assumed to be 20ms/token for decode plus 0.5ms/token for prefill, not measured on this GPU. It drives both the estimated concurrency above and the batch size derived from it (max num seqs ≈ concurrency × 1.5): if real per-token latency is higher, the true concurrency and the batch size needed to serve it are larger than reported, and throughput/SLO estimates below are optimistic
- End-to-end latency is derived, not measured: the figure above multiplies P95 ITL by the trace's P99 output length (2977.1 tokens) and adds P95 TTFT. p99_e2e_ms in slo.yaml is never used to reject candidates, so a plan can pass every checked constraint and still miss it
- Backend version floors are declared, not verified: vllm >=0.6.0, sglang >=0.4.0 come from backends.yaml and AutoPilot never inspects the deployed backend, so a binary older than the declared floor will silently serve this plan with fewer features (e.g. prefix cache / chunked prefill) than the estimates assume

## Pre-deployment Verification Recommendations

1. Run a short stress test with representative traffic to verify TTFT and ITL
2. Monitor GPU memory usage during peak load to confirm headroom
3. Validate KV cache utilization stays below 90% under peak concurrency
4. Run quality evaluation to confirm fp8 quality meets retention threshold
5. Verify prefix cache hit rate with production traffic
