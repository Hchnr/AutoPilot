# Local Verification with llama.cpp or vLLM

Planning estimates latency from calibrated profiles in `runtime_profiles.yaml`.
The `verify` command checks those estimates by launching an inference server
with the plan's parameters (replicas, batch sizes, KV cache dtype), issuing
concurrent streaming requests, and measuring time to first token (TTFT) and
inter-token latency (ITL) against the SLO.

Run the commands from the repository root after [installing AutoPilot](../README.md#installation).
See the [CLI guide](cli.md) for the full workflow.

## Verify a llama.cpp plan

Generate the [scenario 4 plan](testing.md#end-to-end-scenario-commands), install
`llama-server` (for example, `brew install llama.cpp`), and provide a local GGUF
model file.

```bash
autopilot verify \
  --plan outputs/scenario_4/plan/deployment_plan.yaml \
  --model ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --slo examples/scenario_4_local_llamacpp/slo.yaml \
  --requests 10 --concurrency 2 --max-tokens 64 \
  --output outputs/scenario_4/verify/ \
  --emit-telemetry
```

## Verify a vLLM plan

Use an existing local Hugging Face checkpoint and a plan with `backend: vllm`.
The [scenario 1 plan](testing.md#end-to-end-scenario-commands) selects vLLM with
FP8 and tensor parallelism of four, so the example needs compatible GPUs. The
`--binary` option defaults to `vllm` for this backend.

```bash
autopilot verify \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --model /path/to/hf-checkpoint \
  --slo examples/scenario_1_customer_service/slo.yaml \
  --output outputs/scenario_1/verify/
```

## Replay a timed workload

`verify --trace path.jsonl` dispatches requests according to their offsets
from run start, independent of the completion of earlier requests. Each
non-empty line must contain an `offset_seconds` in ascending order, a real
`prompt` string, and an optional `max_tokens` override. Equal offsets are
allowed. Missing `max_tokens` uses the CLI default. `--trace` supplies the
request count and prompts. `--concurrency` limits simultaneous HTTP calls,
so bursts beyond this limit wait in a client queue.

```json
{"offset_seconds": 0.0, "prompt": "Summarize this issue", "max_tokens": 32}
{"offset_seconds": 0.5, "prompt": "Summarize this issue and its resolution", "max_tokens": 64}
```

Run the usual verify command with `--trace trace.jsonl`. The report and
`verify_metrics.json` include scheduled and completed counts and p95/max
dispatch delay, including time queued behind the client concurrency limit.
TTFT starts at HTTP dispatch. The JSON result also contains per-request
scheduled, dispatch, and completion offsets, and arrival-to-first-content
latency. It omits prompt text from the output. Repeated prompt prefixes may
exercise server-side caching. Preserve
privacy when constructing traces and use real prompts, since token lengths
alone cannot recreate the original text.

## Verify an SGLang plan

For plans with `backend: sglang`, `verify` launches
`python -m sglang.launch_server` using the current Python interpreter.
Use `--binary /path/to/python` to select a Python environment that has
SGLang installed. Model and accelerator prerequisites follow the installed
SGLang version. Argument names in this adapter were checked against SGLang
0.4.6; availability and runtime behavior on other versions need validation.

The adapter passes tensor parallelism, context length, the concurrent request
limit, and chunked-prefill size. It enables the metrics endpoint and maps
SGLang's queued/running request and KV token-usage gauges when present. SGLang
`max-prefill-tokens` is a prefill batch bound and may be raised to context
length; the plan's total batch-token budget cannot be guaranteed. Generic FP8
KV is mapped to `fp8_e4m3` and requires suitable hardware and KV scaling
factors. INT4/INT8 weights and unsupported KV dtypes require a compatible
checkpoint or backend configuration and are disclosed in the report.
Pipeline-parallel plans are rejected for this adapter. Each local replica is a
separate server process. Replicas and their tensor-parallel ranks share the
host's visible GPUs and memory, so they can contend or fail to start; an
incremented HTTP port does not reserve the runtime's internal ports.

The adapter uses the model path as the SGLang served model name and sends it
in the OpenAI-compatible chat request. Verification requests a streaming
response and expects a `[DONE]` marker. A server returning only a non-streaming
response or closing before this marker is reported as an error.

On POSIX systems, SGLang is started in an isolated process group so cleanup
also terminates its child processes after startup or benchmark failure. Windows
uses direct process termination and does not provide that group cleanup.
A real SGLang model run has not yet been performed for this adapter; the test
suite uses local stub servers.

An opt-in real-server test is available when a compatible local checkpoint and
SGLang installation are present. It is skipped in the normal test suite and
requires both paths to be explicitly set:

```bash
export AUTOPILOT_SGLANG_PYTHON=/path/to/sglang-env/bin/python
export AUTOPILOT_SGLANG_MODEL=/path/to/local-hf-checkpoint
python -m pytest tests/test_sglang_integration.py -q -rs
```

The single-replica BF16 test starts SGLang through the verifier, sends four
streaming requests, checks that the server process exits, and checks the
measurement-quality contract. Missing KV metrics remain unknown. With an SLO,
missing verified token ITL leads to `INCONCLUSIVE` even if the requests
succeed. Content chunks are not counted as tokens. The test does not establish
performance, GPU memory release by every descendant, model compatibility across
versions, or production readiness. Run only on GPUs allocated for this test,
with a model already present; the test sets Hugging Face offline mode. Record
the SGLang version and hardware. This test has not yet been run on a real
SGLang server.

See the official [SGLang server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments)
for runtime-specific support.

## Reports and backend compatibility

Streaming responses provide text chunks, which can contain more or less than a
single token. The report records inter-chunk gaps separately. It leaves token
ITL unavailable and an ITL-based SLO verdict inconclusive unless verified
per-token timings are available. Output token count and token throughput use
the server's `usage.completion_tokens` when supplied by every successful
request. Otherwise those metrics are unavailable. Emitting reconcile telemetry
requires measured TTFT and token ITL in each window. Missing per-token timings
cause the command to report an error by default. For experimental local
reconcile, pass `--emit-telemetry --allow-itl-proxy` to label each window
as `chunk_proxy` or `missing`. Such data cannot establish ITL SLO health
and blocks scale-down until measured ITL is available.

The supported adapters write `verify_report.md` and `verify_metrics.json` to `--output`.
TTFT starts just before sending the HTTP request and ends at the first text
chunk, so it includes the wait for response headers. Inter-chunk gaps are
reported separately from ITL: chunks are not necessarily individual tokens,
so ITL is unavailable unless token gaps can be verified. A stream that ends before
`[DONE]` or finishes without text counts as an error.

| Verdict | Meaning |
| --- | --- |
| `PASS` | The supplied TTFT and ITL limits were both met and all requests completed successfully. |
| `FAIL` | A request failed or a measured latency exceeded the supplied limit. |
| `INCONCLUSIVE` | A required latency could not be measured, such as ITL when every successful response contains only one text chunk. |
| `MEASURED` | The load run succeeded without a supplied SLO. |

Missing measurements appear as `n/a` in the report and `null` in the metrics JSON.
`FAIL` and `INCONCLUSIVE` produce a nonzero exit status.

The [backend adapters](../src/autopilot/verifier/backend_adapter.py) launch
`llama-server` or `vllm serve` and send requests to the OpenAI-compatible
streaming endpoint. The report lists runtime settings the adapter could not
enforce under **Unverified Assumptions**.

- **llama.cpp** uses the GGUF model's precision, falls back to `f16` for `fp8`
  KV cache, and requires `tensor_parallel: 1` and `pipeline_parallel: 1`.
  Prompt chunking stays enabled. GPU pool placement and
  `gpu_memory_utilization` are listed as unverified.
- **vLLM** maps `bf16` and `fp16` to `--dtype`, and `fp8` to
  `--quantization fp8 --dtype auto`. The adapter maps `auto` and `fp8` KV
  cache dtypes and falls back to `auto` for other dtypes. It passes through TP,
  PP, `max_num_seqs`, `max_num_batched_tokens`, `--max-model-len`, and flags
  that enable prefix cache or chunked prefill. It lists `prefill_chunk_size`,
  generic `int8` and `int4` precision, flags that disable features, and local
  GPU pool placement as unverified.
- **Multiple replicas** launch one backend process per replica on consecutive
  ports starting at `--port`. Requests are distributed round-robin. The
  processes share the host's devices and memory, including any contention.

## Historical local vLLM measurements

The experiments below predate request-start TTFT timing. Their TTFT values
describe the earlier measurement method.

A local end-to-end run on Apple Silicon (M4, 16 GB) used the vLLM Metal plugin
(`vllm-metal` wheels for vLLM 0.35.0) and `Qwen/Qwen3-0.6B`. The harness streamed
8 requests at concurrency 2, parsed labeled `/metrics` gauges, and emitted
reconcile-compatible telemetry. The run passed the local SLO (p95 TTFT 1500 ms
and p95 ITL 50 ms) with p50/p95 TTFT of 48/373 ms, p50/p95 ITL of 14/18 ms,
103 tokens per second, and zero errors. It also exposed a Prometheus label
parsing bug that was fixed during verification.

CI's default suite uses stub servers. The [real-server integration tests](../tests/test_vllm_integration.py)
use `AUTOPILOT_VLLM_BINARY` and `AUTOPILOT_VLLM_MODEL`. The base test passed
locally. The M4 run skipped the FP8, TP, and PP cases because of vLLM Metal's
hardware limitations. Those cases await a CUDA run of the [self-hosted GPU
workflow](../.github/workflows/vllm-gpu.yml) on an FP8-capable or multi-GPU runner.

## Emit telemetry for reconcile

`--emit-telemetry` writes `telemetry.jsonl` with one record per observation
window. Use `verify --telemetry-window-seconds` and `reconcile --window-seconds`
to set the same cadence (default 300 seconds for both commands). Each record
contains the window's own p95 TTFT and ITL, request rate, and error rate.
Reconcile uses these records to count consecutive violating windows.

- `queue_depth` comes from `/metrics` (`requests_deferred` on llama.cpp and
  `num_requests_waiting` on vLLM). The harness sums queue depth across
  replicas and averages the samples in each window for predictive scale-up.
- `gpu_utilization` is a busy-slot proxy used by the scale-down check. The
  harness divides the mean number of active requests across all replicas
  (`requests_processing` on llama.cpp and `num_requests_running` on vLLM)
  by the deployed slot count (`replicas × max_num_seqs`). It records zero
  if samples or the slot count are unavailable and describes the basis in
  the report and telemetry notes.
- vLLM KV cache metrics use the `gpu_cache_usage_perc` and
  `kv_cache_usage_perc` aliases.

## Dynamic closed loop on a local host

The four-window experiment used low load in window 0 and sustained high load
in windows 1–3. After writing `telemetry.jsonl` to the experiment's `dyn`
directory, reconcile read those measurements and apply updated the plan.

```bash
autopilot reconcile --plan outputs/scenario_4/plan/deployment_plan.yaml \
  --telemetry outputs/scenario_4/dyn/telemetry.jsonl \
  --output outputs/scenario_4/dyn/reconcile/
autopilot apply --plan outputs/scenario_4/plan/deployment_plan.yaml \
  --actions outputs/scenario_4/dyn/reconcile/actions.json \
  --output outputs/scenario_4/dyn/apply/
# verify again: the plan now has replicas: 2, so verify launches two processes
```

By default reconcile needs **3 consecutive windows** (default 300s each) of the
same signal before it scales up (5 windows for scale-down; 3 windows cooldown
between actions), subject to the documented early paths (predictive, averaged
GPU headroom, severe fast path). The cadence is configurable with
`--window-seconds` / `--cooldown-windows` (the benchmark uses 15s / 1), and
`--cost-mode balanced|cost_saver` selects the GPU-headroom pre-scaling
threshold (70% or 75%, respectively). The `cost_saver` trade-offs are covered
in the [benchmark](benchmark.md). An explicit `--headroom-threshold` (0.65–0.85)
overrides the profile. A single `verify` run shorter than one window yields one
record, so it cannot confirm a three-window violation. With the scenario 4 ITL
SLO of 60 ms, one replica under concurrency 32 measured p95 ITL of about
70–95 ms and about 17 ms under low load.

The measurements used an Apple M4 with 16 GB, the
`qwen2.5-0.5b-instruct-q4_k_m.gguf` model, and 1400 requests across four
300-second windows. Window 0 used concurrency 2 and `max_tokens` 64. Windows
1–3 used concurrency 32 and `max_tokens` 384.

| window | load | p95 TTFT | p95 ITL | reconcile |
|---|---|---|---|---|
| 0 | low | 158ms | 17ms | healthy |
| 1 | high | 82ms | 71ms | violation 1/3 (pending) |
| 2 | high | 76ms | 68ms | violation 2/3 (pending) |
| 3 | high | 81ms | 74ms | violation 3/3 → `scale_replicas 1 → 2` |

`apply` rewrote the plan to `replicas: 2`, and a second `verify` launched two
`llama-server` processes. Aggregate throughput rose from 210 to 273 tokens
per second. Both processes shared the host's resources, and p95 ITL remained
above the 60 ms SLO (106 ms at concurrency 32 and 62 ms at concurrency 16).
The verification report discloses this resource sharing because the planner
budgets separate devices for each replica.

## Predictive scale-up from sampled queue depth

With `queue_depth` coming from `/metrics` (`requests_deferred`), a 3-window ramp (concurrency
20 → 24 → 32, ~125-token prompts unique per request to defeat the prefix
cache, chunks paced to 16s so the request rate stays below the plan's
load-beyond-plan threshold) produced real windows:

| window | concurrency | queue_depth | p95 TTFT (budget 1750ms) | p95 ITL |
|---|---|---|---|---|
| 0 | 20 | 1 | 1729ms (98.8%) | 460ms |
| 1 | 24 | 3 | 1548ms (88.4%) | 559ms |
| 2 | 32 | 5 | 1472ms (84.1%) | 625ms |

The 1750ms budget was calibrated from a separate 5-minute probe at
concurrency 32 on the same model (pooled p95 TTFT 1516ms, 896 requests), and
the ITL budget was set to 2000ms so this run isolates the latency-budget
signal. The latest window used 84% of the budget with a rising queue.
`reconcile` recommended scaling from one replica to two before a breach.

```
scale_replicas replicas 1 -> 2 (risk=low, confidence=0.65)
reason: Predictive: TTFT p95 84.13% of the 1750ms budget with increasing
        queue depth — scaling up before the SLO is breached
```

The sampled queue trend became available in window 2, after three windows of
measurements (`MIN_TREND_SAMPLES = 3`). The [closed-loop control guide](closed-loop-control.md)
covers the current predictive policy and the other load signals it accepts.

Use the [load ramp script](../scripts/predictive_scale_up_experiment.py) to
reproduce the experiment. The concurrency stages, window length, and pacing
are configurable. Use the [experiment SLO](../examples/scenario_4_local_llamacpp/predictive_slo.yaml)
only for reconcile in this experiment. The plan command uses the scenario's
serving SLO (`p95_itl_ms: 60`).

```bash
autopilot plan \
  --model examples/scenario_4_local_llamacpp/model.yaml \
  --cluster examples/scenario_4_local_llamacpp/cluster.yaml \
  --backends examples/scenario_4_local_llamacpp/backends.yaml \
  --traffic examples/scenario_4_local_llamacpp/traffic.jsonl \
  --profiles examples/scenario_4_local_llamacpp/runtime_profiles.yaml \
  --slo examples/scenario_4_local_llamacpp/slo.yaml \
  --output /tmp/pred_plan/

python scripts/predictive_scale_up_experiment.py \
  --plan /tmp/pred_plan/deployment_plan.yaml \
  --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --out /tmp/predictive

autopilot reconcile \
  --plan /tmp/pred_plan/deployment_plan.yaml \
  --telemetry /tmp/predictive/telemetry.jsonl \
  --slo examples/scenario_4_local_llamacpp/predictive_slo.yaml \
  --output /tmp/predictive/reconcile/
```

### Review profile calibration evidence

`autopilot profile-candidate --plan deployment_plan.yaml --metrics verify_metrics.json`
prints JSON evidence for human review, including successful and failed request
counts, observed aggregate throughput and latency percentiles, measurement
methods, and unavailable fields. Redirect stdout to save the report. It is not
an importable runtime profile and never changes existing profiles. New verify
runs bind the evidence to the exact plan bytes with a SHA-256 digest; a mismatch
is rejected. Older metrics lack the digest, sample counts and measurement-method
metadata, so their plan association and method are explicitly unverified.
Neither the digest nor the plan verifies actual hardware or runtime settings.

The recorded throughput includes all replicas, and is not maximum decode
capacity. Percentiles collected under load are not baseline latencies. Verify
does not measure peak prefill throughput or runtime memory overhead, and does
not currently detect the running backend version or input token counts; these
are reported as missing, never filled with guesses. A version requirement in
the plan is not an observed version. The existing profile schema defaults
memory overhead to 7 GB, which is an assumption, not a measurement. Obtain
appropriate calibration measurements and manually review the configuration,
workload and all required fields before preparing a profile for import.
