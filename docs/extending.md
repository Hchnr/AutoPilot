# Extending AutoPilot

This document explains how to onboard a new GPU, model, or inference backend.

## Adding a New GPU Type

1. **Add an entry in `cluster.yaml`**:

```yaml
gpu_pools:
  - id: a100-nvlink
    gpu_type: A100-80GB
    count: 8
    memory_gb: 80
    topology: nvlink
    hourly_cost_per_gpu: 2.8
```

No code changes are needed — the system automatically evaluates combinations of this pool with all backends and precisions.

2. **(Optional) Add a runtime profile** for more accurate latency estimates:

```yaml
profiles:
  - gpu_type: A100-80GB
    backend: vllm
    precision: bf16
    tp: 4
    maximum_prefill_tokens_per_second: 20000
    maximum_decode_tokens_per_second: 3000
    base_ttft_ms: 180
    base_itl_ms: 20
    runtime_memory_overhead_gb: 7
    communication_penalty:
      nvlink: 1.0
      pcie: 1.35
```

Without a profile, the system scales cross-GPU from existing profiles (confidence 0.5) and caps the result at the best measured tier of that GPU itself (throughput will not exceed, and latency will not fall below, the measured values on that card). With a profile, the estimate is an exact match (confidence 1.0).

`cluster.yaml` must contain at least one `gpu_pools` entry, and
`runtime_profiles.yaml` must contain at least one `profiles` entry. For
preemptible capacity, declare `pricing_model: spot` on the pool. See
[spot pricing in candidate scoring](scoring.md#spot-pricing).

## Adding a New Model

1. **Create a `model.yaml`**:

```yaml
name: llama-3-70b
architecture: decoder_only
parameter_count: "70B"
num_layers: 80
hidden_size: 8192
num_attention_heads: 64
num_kv_heads: 8
supported_precisions:
  - bf16
  - fp8
max_model_len: 131072
```

Key fields used by the system:

- `architecture` — supports `decoder_only`. MoE and encoder–decoder models are outside the planner's supported architectures.
- `parameter_count` — parsed into a number (supports "7B", "70B", "405B" notation; the converted integer parameter count must be at least 1, preventing vanishingly small positive values from truncating to 0 and being estimated as empty weights)
- `num_kv_heads` — must be divisible by every TP value you want to support
- `num_layers` — must be divisible by the PP values
- `hidden_size` — used to compute `head_dim = hidden_size / num_attention_heads`

2. **(Optional) Add model-specific profiles** to `runtime_profiles.yaml`.

## Adding a New Inference Backend

1. **Add it to `backends.yaml`**:

```yaml
backends:
  tensorrt-llm:
    supported_precisions:
      - bf16
      - fp8
      - int4
    supported_kv_cache_dtypes:
      - auto
      - fp8
    tp_values: [1, 2, 4, 8]
    pp_values: [1]
    features:
      prefix_cache: true
      chunked_prefill: true
    constraints:
      - "tp <= gpu_count"
      - "fp8 requires gpu_arch >= sm_89"
```

Fields read by the system:
- `supported_precisions` — intersected with the model's supported precisions
- `supported_kv_cache_dtypes` — enumerated during candidate generation (values must not repeat; duplicates would generate identical candidates and crowd out alternative slots)
- `tp_values` / `pp_values` — define the parallelism search space (no duplicates)
- `features` — only `prefix_cache` / `chunked_prefill` keys are accepted (the capabilities the
  candidate generator actually reads); any other key (including misspellings such as
  `prefix_cach`, and never-read keys such as `cuda_graph` / `in_flight_batching`) fails at
  load time with an "unsupported feature" error, because `.get(key, False)` would silently
  treat a misspelled or unimplemented key as "not supported", dropping the capability from
  the plan for no reason
- `version` — a version floor is purely a **declaration**: AutoPilot cannot read the actually
  deployed backend version and never uses it in feasibility checks; once declared, it is
  listed under "declared, not verified" in the plan report's `## Unverified Assumptions`,
  so no one assumes version differences were accounted for (omitting the field means no disclosure)

> The backend name comes from the mapping key (`tensorrt-llm` above); do not also write a
> `name` field in the config. A `name` inconsistent with the mapping key fails at load time
> (it used to be silently ignored, which made it look effective when it was not).

2. **Add a corresponding runtime profile**:

```yaml
profiles:
  - gpu_type: H800-80GB
    backend: tensorrt-llm
    precision: bf16
    tp: 4
    maximum_prefill_tokens_per_second: 28000
    maximum_decode_tokens_per_second: 4000
    base_ttft_ms: 120
    base_itl_ms: 15
    runtime_memory_overhead_gb: 8
    communication_penalty:
      nvlink: 1.0
      pcie: 1.30
```

## Declare Calibration Scope

An existing `runtime_profiles.yaml` can add a `calibration` block next to
`profiles`. Record the measured model, backend version, and observed pipeline
parallel widths when they are known.

```yaml
calibration:
  model_name: qwen3-32b
  backends:
    vllm:
      version: "0.6.9"
      pipeline_parallel_values: [1]
```

`deployment_plan.yaml` and `alternatives.json` record the lookup source and
the declared scope as `profile_provenance`. The terminal and decision report
show mismatches against the planned model and PP. Omitted metadata has unknown
coverage. The backend version in the calibration scope comes from the profile
file. The backend specification's version is a separate requirement.

Scope describes the file's measurements at the model and backend level.
Estimates still look up profiles by GPU type, backend, precision, and TP.
Calibrate the target deployment when its model or topology falls outside that
scope.

## How Profile Availability Affects Plan Quality

| Profile availability | Confidence | Impact |
|---------------|--------|------|
| Exact match | 1.0 | Matches GPU type, backend, precision, and TP. Consult calibration scope for the model, backend version, and PP. |
| Same GPU/backend, different TP | 0.7 | Interpolated, reasonable accuracy |
| Different GPU type | 0.5 | Conservative scaling; plan is marked medium confidence |
| No relevant profile | 0.3 | Default assumptions; plan is marked low confidence with verification recommendations |

When a combination falls back to default throughput, `plan` reports an
aggregate profile coverage warning. Run `autopilot -vv plan ...` for details
by GPU type, backend, precision, and TP. If no plan is feasible, the error
identifies candidates that relied on default profiles when applicable. If no
combinations could be enumerated, the error points to input compatibility,
such as whether the model and backend share a supported precision or agree on
TP and PP divisibility.

Low-confidence plans include verification recommendations in the decision report.

## Data Format Reference

See the [example configurations](../examples/) for complete files and the
[Pydantic models](../src/autopilot/models/) for schemas and validation rules.


## Inspect Per-Profile Measurement Coverage

Each runtime profile may include a `measurement` block. The `source` value
must be `measured` or `estimated`. The remaining fields describe the specific
observation when known.

```yaml
profiles:
  - gpu_type: H800-80GB
    backend: vllm
    precision: bf16
    tp: 4
    maximum_prefill_tokens_per_second: 24000
    maximum_decode_tokens_per_second: 3600
    base_ttft_ms: 150
    base_itl_ms: 18
    measurement:
      source: measured
      measured_at: "2026-12-01T10:00:00Z"
      sample_count: 100
      concurrency: 8
      input_tokens: 1024
      output_tokens: 256
      pipeline_parallel: 1
      kv_cache_dtype: auto
      dataset_id: workload-validation-v1
```

Run `autopilot profile-coverage --profiles runtime_profiles.yaml
--max-age-days 90` to print JSON with each profile's source, freshness and
missing fields. Timestamps need a timezone. The tool uses the current UTC
time and flags future timestamps. Omitted measurements are listed as
undeclared. Existing profile files continue to load.

The file-level calibration block describes model and backend scope. Individual
metadata records the conditions of a specific profile. Both are author
declarations. The profile matching and planning formulas remain unchanged,
and coverage is not an accuracy estimate or statistical confidence interval.


## Compare Plans With Verification Measurements

Save each plan and its corresponding `verify_metrics.json`. Create a JSONL
manifest whose paths are relative to the manifest file. Each row identifies a
validation dataset that was not used to prepare the supplied profiles.

```json
{"plan":"plan.yaml","verification_metrics":"verify_metrics.json","dataset_id":"holdout-v1"}
```

Run `autopilot profile-validate --profiles runtime_profiles.yaml --cases
cases.jsonl`. The JSON report gives per-case predicted and observed P95
TTFT/ITL, absolute and signed relative error, the count of underestimated
cases, sample counts and configuration details. The report groups errors by
GPU, model, backend version requirement, precision, KV dtype, TP, PP and
replica count as well as showing the
overall aggregate. A negative relative error
means the estimate was below the observation. Missing measurements and a
zero observed latency have no relative error. Successful requests determine
the verify percentiles; error counts are listed separately.

The command rejects a validation dataset ID that matches a profile
measurement's dataset ID. If any profile lacks a dataset ID, independence is
unverified. Distinct IDs are declarations, so verify the hardware, workload,
plan revision and benchmark association independently. The report's aggregate
is descriptive across supplied cases, not a statistical confidence interval.
Existing verification ITL values are intervals between stream content chunks,
which can differ from per-token latency.

### MoE memory evidence what-if

`autopilot moe-memory-what-if --scenario examples/moe_memory_what_if/scenario.yaml`
prints a JSON advisory report. The example values are invented and marked
`assumed`, so its conclusion is `unknown`. This tool does not add MoE support
to `autopilot plan`: normal planning still rejects MoE rather than applying
its dense weight and KV formulas to an unsupported architecture.

Describe every expert layer, total experts and active experts per token, and
list every complete expert resident on each rank. Expert IDs are zero-based
within a layer; repeated placements are reported as replicas. `gpu` must be a
unique device identifier within each named node, not a GPU model name (use
`gpu_type` for that). Two ranks naming the same device leave the conclusion
unknown, because separate budgets cannot be assumed for a shared GPU. Placements
with partially sharded experts, dynamic loading, offloading, or other storage
schemes are outside this check. Cross-node communication and routing are not
modeled, even when the supplied placement spans nodes.

Supply each rank's physical `gpu_memory_gib` and explicit `reserve_gib` in GiB,
and four disjoint per-rank peak components: resident weights (including all
experts, shared parameters and quantization metadata), KV cache, runtime and
workspace, and other memory. The check sums those components and compares the
sum with capacity minus reserve; it does not divide parameter counts by the
parallel widths or use active experts as resident weights. The components must
be defined so their sum covers the intended peak without double-counting.
Include component-specific sources, overall source, evidence reference, sample
count, timezone-aware collection time, and tested context and concurrency for
each rank. Keep estimates and assumptions labeled. A status other than
`unknown` requires every component and the overall source to be declared
`measured`, with coverage at least as large as the requested context and
concurrency, and complete placement and device data. The report retains input
sources even when data is insufficient, and still shows arithmetic and
budget overruns where calculable.

`within_declared_budget` means only that the supplied component sums fit the
supplied budgets. It does not prove runtime compatibility, launch success,
capacity, latency or SLO compliance. Evidence and mapping are user declarations,
not independently verified; a sampled peak may miss worse workloads, routing,
fragmentation, dynamic allocator behavior or concurrent processes. Before actual
use, validate model and backend versions, GPU placement and interconnect, peak
memory and performance on the target hardware under representative and
stress workloads. No real MoE runtime or GPU measurement was performed for the
example.
