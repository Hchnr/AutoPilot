# Workload Analysis

## Purpose

The workload analyzer converts raw request logs (`traffic.jsonl`) into a structured `WorkloadSummary` that drives all downstream decisions. The goal is to characterize the *type of work* the system must handle so that appropriate configuration choices can be made.

## Input Format

Each line of `traffic.jsonl` is one JSON object:

```json
{
  "timestamp_ms": 1719100800000,
  "input_tokens": 3500,
  "output_tokens": 250,
  "prefix_id": "customer-service-kb-v3",
  "priority": "interactive"
}
```

## Extracted Features

### Token length distribution

The P50, P90, and P99 of input and output tokens are computed. These directly affect:
- Memory planning (KV cache allocation uses P99)
- Chunked prefill decisions (enabled when input P90 > 2048; also forced on when the per-batch budget cannot hold the model window)
- Prefill chunk size selection

### Request rate (RPS)

Computed with a 1-minute sliding window:
- **avg_rps** = total requests / total duration
- **peak_rps** = max(requests in window / window duration)
- **burst_ratio** = peak_rps / avg_rps

A burst ratio > 2.0 indicates significant traffic spikes; capacity planning must reserve headroom.

**Window degeneration for short observation spans.** If the trace's observation span is under 60s (e.g., 30s of load-test data), using a full 60s as the denominator makes per-window request counts always ≤ total requests, so `peak_rps` would be lower than `avg_rps` and clamped to the mean — meaning **any** short trace would report `burst_ratio` of exactly 1.0, and a trace where "the first 10% of the time carried 10× traffic" would be analyzed identically to a perfectly uniform one, silently canceling downstream burst headroom. Therefore, when the observation span is < 60s the window size becomes "observation span / 4" (floor of 1s): under uniform traffic each window still holds 1/4 of the total, `peak_rps` still equals `avg_rps`, and no burst is invented; but a spike in the first 10% of a 30s trace is recognized as `burst_ratio ≈ 3.5`. For spans ≥ 60s the basis is unchanged.

**RPS is also an assumption when the span is under 1 second.** Beyond a zero span (all records share a timestamp, or the trace has a single record), millisecond-level spans also make `total requests / total duration` meaningless: two requests spanning 1ms compute as 2000 RPS, plan would fail every combination as "TTFT exceeds SLO", and the tool would end with "no feasible deployment plan, add GPUs/change pools" — when the real reason is simply that the trace is too short. Therefore spans below `MIN_MEASURABLE_SPAN_MS` (1000ms) uniformly degrade to "record count / 1 second" — i.e., N requests are read as N rps — and `WorkloadSummary.rps_span_unknown` is set to `true`; the decision report outputs `RPS basis is assumed, not measured` and recommends re-exporting with a trace covering several minutes and carrying real timestamps. This value is an upper-bound assumption, not a measurement: if the real span were 1 hour, the actual mean rate could be orders of magnitude lower, and capacity, GPU count, and cost derived from it would all be overestimated (or the run may even be declared infeasible).

### Prefix reuse analysis

Two metrics together determine whether prefix cache is beneficial:

1. **Coverage** = requests carrying a prefix / total requests
   - What fraction of traffic can benefit from the cache?
2. **Reuse rate** = 1 - (unique prefix count / requests carrying a prefix)
   - Among requests with a prefix, how often is the same prefix reused?

Prefix cache is enabled only when **coverage > 30% and reuse rate > 30%**. This avoids two useless scenarios:
- Low coverage: most requests have no prefix, cache benefit is marginal
- Low reuse rate: every request uses a different prefix, cache hit rate is very low

### Concurrency estimation

Uses Little's law: `L = λ × W`

where:
- λ = avg_rps
- W = estimated service time = output_tokens × 20ms (decode) + input_tokens × 0.5ms (prefill)

These two "per-token service times" are **assumptions**, provided in code by the single sources `ASSUMED_DECODE_MS_PER_TOKEN` / `ASSUMED_PREFILL_MS_PER_TOKEN`; the report declares them in two places, beside the `Estimated concurrency` line and in `## Unverified Assumptions`: they are not measurements on any GPU. Disclosure is required because this is more than a display number — `max_num_seqs` is derived directly as "concurrency × 1.5"; when the real per-token latency is higher, the required concurrency and batch are both larger than the reported values, and treating these as measured conclusions would underestimate the required batch and cost.

The estimate is used to set the initial value of `max_num_seqs` (`_decide_max_num_seqs`: concurrency × 1.5, floor 16, ceiling tiered by memory capacity at 64/128/256) and to compute capacity demand.

**The same formula also produces a peak concurrency**: `peak_concurrency = peak_rps × W` (`WorkloadSummary.peak_concurrency`). Latency/SLO evaluation uses this one, not the average concurrency — an SLO is a promise to every request, including those at the peak, and capacity headroom is already computed with `peak_rps`. Inconsistent bases between the two would underestimate TTFT of bursty traffic by a factor of `burst_ratio` (measured on a trace with 8.3 average / 66.1 peak concurrency, the old algorithm reported 835ms as 174ms). The default of 0 means unknown (legacy plans, hand-crafted summaries); consumers fall back to `estimated_concurrency`, and under burst the report writes out both numbers.

The initial value is only a coarse tier by memory **capacity**; the real KV footprint also depends on `max_num_seqs × context length`, so during candidate generation the value converges to "the maximum that actually fits in memory" (`_fit_max_num_seqs`): try the initial value first; if it does not fit, binary-search `[16, initial value)` (memory is monotonically non-decreasing in `max_num_seqs`); only when even 16 does not fit is the `(pool, backend, precision, tp, pp, kv_dtype)` combination declared infeasible. Without this step, high concurrency + long context produces the false negative "infeasible" even though lowering concurrency would run fine.

### Time pattern detection

Observation windows are bucketed into 5-minute buckets, **using only buckets fully covered by [min_ts, max_ts]** (avoiding under-counting partial first/last buckets as valleys), and checks whether the peak-valley RPS difference exceeds 50% of the mean **and the absolute difference exceeds 1 record** (below that floor it is a quantization artifact of whole-window rounding; uniform traffic must not be flagged). With fewer than 3 full windows there are not enough samples to judge, so no time pattern is reported. Note the criterion counts only **fully covered windows**, not non-empty buckets: when two bursts are separated by complete idle periods (e.g., a batch at 10:00 and one at 10:20 with 3 windows of 0 RPS in between), there are only 2 non-empty buckets but 4 full windows and the valley truly is 0, so a time pattern should still be detected.

This flag describes variation in the planning trace. For repeated patterns in
runtime telemetry, reconcile can also use [opt-in seasonal forecasting](seasonality.md#opt-in-reconcile-integration).

### Load classification

- **Prefill-heavy**: input/output token ratio > 3.0 → prioritize prefill throughput
- **Latency-sensitive**: > 50% of requests are "interactive" priority → stricter TTFT/ITL targets
- **Decode-heavy**: outputs are long relative to inputs → ITL optimization matters more

## How Features Drive Decisions

| Feature | Impact |
|------|------|
| input_tokens_p90 > 2048 | Enable chunked prefill (also: forced on when the per-batch budget cannot hold `max_model_len`, otherwise vLLM refuses to start) |
| Prefix coverage > 30% and reuse rate > 30% | Enable prefix cache |
| burst_ratio | Size of capacity headroom |
| estimated_concurrency | Initial value of max_num_seqs |
| peak_concurrency | TTFT/ITL vs. SLO evaluation (concurrency denominator) |
| is_prefill_heavy | Prefill chunk size tuning |
| is_latency_sensitive | Scorer weight adjustment |

## Trace analysis performance

Run the benchmark_trace_analysis.py script with an existing traffic JSONL to
measure validation/loading time, workload analysis time, and process peak RSS.
The output records the trace digest, Python version, platform, record count and
exact workload summary. Peak RSS is the process high-water mark, including
Python and dependencies, and is available on macOS and Linux. Each invocation
should run in a fresh process. The digest is computed before timing.

Before streaming validation, a local macOS ARM64/Python 3.12.9 sample using evenly spaced synthetic records
with timestamp_ms, input_tokens, output_tokens and priority measured the following. These figures
depend on the machine and input distribution.

| Records | File size | Load time | Analysis time | Peak process RSS |
| --- | --- | --- | --- | --- |
| 100,000 | 9.5 MB | 0.49 s | 0.05 s | 166 MB |
| 1,000,000 | 95.3 MB | 7.70 s | 0.67 s | 1,283 MB |

Both inputs contained interactive requests spaced 20 ms apart, with input
length 128 + index modulo 2048 and output length 32 + index modulo 256.
The 10-million-record case was not run in this environment because the
one-million case already reached approximately 1.3 GB peak process memory.
For representative production sizing, run the script on a suitably provisioned
host and include bursty and out-of-order traces.

After switching the loader to validate one JSONL record at a time, a single
repeat on the same one-million-record trace used 711 MB peak RSS, 4.03 s for
loading and 0.61 s for analysis. The earlier run used 1,283 MB, 7.70 s and
0.67 s respectively. Trace hashes and exact workload summaries matched.
These single-run measurements show the benefit on this input, and the
validated records and sorting data still scale with trace size.
