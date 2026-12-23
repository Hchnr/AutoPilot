# Vibe Coding Test | Automated Optimization System for LLM GPU Inference Deployment

Thank you for participating in this technical interview. We invite you to complete a Vibe Coding Test that mainly assesses your ability to decompose complex engineering problems, design systems, implement code, and make technical decisions in an AI-assisted development setting.

Please complete and submit within **48 hours** of receiving the task. You may use any programming language, open-source libraries, and AI coding tools.

---

## Task: AutoPilot — Automated Optimization System for LLM GPU Inference Deployment

### Background

A model service needs to be deployed onto a resource pool containing multiple GPU types. Different business scenarios have different requirements for time-to-first-token latency, inter-token latency, throughput, GPU memory, and cost.

You need to implement an automated deployment decision system. Based on:

- Model attributes
- GPU resources and interconnect topology
- Inference backend capabilities
- Business traffic characteristics
- Historical runtime profiles
- Latency, quality, and cost constraints

the system should automatically generate a good inference deployment plan and provide dynamic adjustment recommendations based on live serving metrics.

> This task does not require performance benchmarking, nor deploying a real large model or GPU cluster.

---

## 1. Task Goals

Implement a command-line tool, for example:

```bash
autopilot plan \
  --model examples/model.yaml \
  --cluster examples/cluster.yaml \
  --traffic examples/traffic.jsonl \
  --profiles examples/runtime_profiles.yaml \
  --slo examples/slo.yaml \
  --output outputs/plan/
```

and support re-decision based on live metrics:

```bash
autopilot reconcile \
  --plan outputs/plan/deployment_plan.yaml \
  --telemetry examples/telemetry.jsonl \
  --output outputs/reconcile/
```

The system must output:

```
outputs/plan/
├── deployment_plan.yaml
├── alternatives.json
└── decision_report.md

outputs/reconcile/
├── actions.json
└── decision_log.md
```

---

## 2. Input Information

### 1. Model Information

Example:

```yaml
name: qwen3-32b
architecture: decoder_only

parameter_count: 32B
num_layers: 64
hidden_size: 5120
num_kv_heads: 8

supported_precisions:
  - bf16
  - fp8

max_model_len: 32768
```

> The quality retention rate (`minimum_quality_retention`) is not a model attribute but a business constraint; it is configured only under `constraints` in `slo.yaml`. `model.yaml` used to keep a same-named field that nothing read; it has been removed: writing it into `model.yaml` now fails at load time with "unsupported field", so the silent failure of "edited model.yaml but slo.yaml took effect" can no longer happen.

> `architecture` currently only accepts `decoder_only` (optional; this is the default). Both the KV cache and weight estimates are hardcoded with decoder-only formulas; writing `moe`, `encoder_decoder`, or other values fails at load time with "unsupported architecture" instead of silently producing a seemingly normal plan under decoder-only assumptions.

### 2. GPU Resource Pools

Example:

```yaml
gpu_pools:
  - id: h800-sxm
    gpu_type: H800-80GB
    count: 8
    memory_gb: 80
    topology: nvlink
    hourly_cost_per_gpu: 3.5

  - id: l40s-pcie
    gpu_type: L40S-48GB
    count: 16
    memory_gb: 48
    topology: pcie
    hourly_cost_per_gpu: 1.5
```

The system should consider:

- GPU count
- Per-GPU memory
- GPU interconnect
- Cost per unit time
- Whether each pool suits larger TP or PP

### 3. Inference Backend Capabilities

Example:

```yaml
backends:
  vllm:
    supported_precisions:
      - bf16
      - fp8

    supported_kv_cache_dtypes:
      - auto
      - fp8

    tp_values:
      - 1
      - 2
      - 4
      - 8

    pp_values:
      - 1
      - 2

    features:
      prefix_cache: true
      chunked_prefill: true

    constraints:
      - "tp * pp <= gpu_count"
      - "prefix_cache requires kv_cache"
      - "fp8 requires supported_gpu_arch"

  sglang:
    # Supported parameters and constraints may differ
```

New backends may be added during evaluation, so avoid hardcoding all logic as:

```python
if backend == "vllm":
    ...
elif backend == "sglang":
    ...
```

You may implement an Adapter per backend, but the general planning logic should be configuration-driven as much as possible.

### 4. Business Traffic

Example:

```json
{
  "timestamp_ms": 1200,
  "input_tokens": 3150,
  "output_tokens": 210,
  "prefix_id": "customer-service-kb-v3",
  "priority": "interactive"
}
```

The traffic may include:

- Short input, long output
- Long input, short output
- Bursty traffic
- Heavy prefix sharing
- Almost no prefix reuse
- Different priorities
- Traffic variation across time periods

### 5. Historical Runtime Profiles

The system may use existing historical runtime data to assist decisions, for example:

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

    runtime_memory_overhead_gb: 7
    communication_penalty:
      nvlink: 1.0
      pcie: 1.35
```

These data can be understood as runtime profiles accumulated by an existing system. Candidates do not need to generate them, but must use them sensibly and handle missing profiles, sparse data, or parameter combinations with no records.

### 6. Business Objectives and Constraints

Example:

```yaml
objective:
  primary: minimize_hourly_cost
  secondary: maximize_goodput

constraints:
  p95_ttft_ms: 800
  p95_itl_ms: 45
  p99_e2e_ms: 8000

  minimum_quality_retention: 0.99
  minimum_capacity_headroom: 0.20
  maximum_gpu_count: 8
```

The system should satisfy hard constraints first, then select a plan according to the configured optimization objective.

---

## 3. Deployment Plan

The system must at least make decisions on the following configuration:

```yaml
gpu_pool: h800-sxm
backend: vllm

replicas: 2
tensor_parallel: 4
pipeline_parallel: 1

precision: fp8
kv_cache_dtype: fp8

max_num_seqs: 128
max_num_batched_tokens: 8192

enable_prefix_cache: true
enable_chunked_prefill: true
prefill_chunk_size: 2048

estimated:
  hourly_cost: 28.0
  peak_memory_per_gpu_gb: 72.5
  capacity_headroom: 0.24
```

You do not need to implement all of the above parameters, but must cover at least:

- GPU pool
- Replica count
- TP
- PP
- Precision
- One batching or scheduling parameter
- One cache- or memory-related parameter

---

## 4. Required Features

### 1. Workload Analysis

The program must at least analyze:

- Input and output token length distributions (P50, P90, P99)
- Average and peak request rates
- Degree of traffic burstiness
- Prefix reuse rate
- Potential concurrency
- Whether the workload skews toward prefill or decode
- Whether the workload skews toward low latency or high throughput

These analysis results must actually influence deployment decisions, not just appear in reports.

### 2. Memory and Resource Feasibility

The system must determine whether a configuration can run, considering at least:

- Model weight memory
- Effect of precision on weight memory
- KV cache memory
- Maximum context length
- Number of concurrent requests
- Runtime memory overhead
- Safety margin
- Effect of TP and PP on model sharding
- GPU count limits

A fully precise memory model is not required, but the formulas, assumptions, and safety margins used must be documented.

### 3. Automatic Plan Generation

Do not just return a fixed set of rule-based configurations. The system should:

- Generate multiple valid candidate plans
- Exclude obviously infeasible plans
- Score plans by resources, SLOs, historical profiles, and workload
- Output the final recommended plan
- Output at least two alternative plans
- Explain the trade-offs between the final plan and the alternatives

The search method is unrestricted; you may use:

- Heuristic rules
- Constraint solving
- Beam search
- Local search
- Integer programming
- Multi-objective optimization
- A combination of the above

### 4. Handling Incomplete Data

In practice, historical profiles may be incomplete. The system must handle sensibly:

- A GPU type with no corresponding profile
- A TP configuration with no records
- A new backend with little data
- Outliers in profile data
- Parameters that only allow qualitative judgment

You may use interpolation, conservative estimates, degradation rules, or confidence scoring, but must clearly distinguish between:

- Known facts
- Model estimates
- Engineering assumptions
- Unverified risks

### 5. Closed-Loop Online Adjustment

The `reconcile` command must read a stretch of live telemetry, for example:

```json
{
  "timestamp": "2026-06-20T10:00:00Z",
  "request_rate": 12.5,
  "queue_depth": 18,

  "p95_ttft_ms": 920,
  "p95_itl_ms": 38,

  "gpu_utilization": 0.72,
  "kv_cache_utilization": 0.94,

  "oom_count": 0,
  "error_rate": 0.001
}
```

Based on the current deployment plan and data from multiple consecutive time windows, the system should suggest possible actions, for example:

```json
{
  "action": "scale_replicas",
  "from": 2,
  "to": 3,
  "reason": "TTFT SLO violated for 3 consecutive windows",
  "confidence": 0.87
}
```

Supported actions may include:

- Increase or decrease replicas
- Adjust maximum concurrent requests
- Adjust the batch token budget
- Enable or disable prefix cache
- Adjust the prefill chunk size
- Recommend switching TP, PP, or GPU pool
- Keep the current configuration

Actions involving restarts or data migration must be flagged with risk and must not be conflated with online hot-update operations.

### 6. Preventing Configuration Oscillation

Closed-loop control must consider at least:

- Confirmation over multiple consecutive windows
- Cooldown
- Hysteresis
- Minimum sample size
- Different thresholds for scale-up and scale-down
- Manual confirmation for high-risk changes
- Rollback strategy after metrics recover

For example, the system should not repeatedly scale up and down because of TTFT fluctuation in a single time window.

### 7. Explainability

`decision_report.md` must include at least:

- Workload summary
- Key resource constraints
- Final recommended configuration
- Plan scoring
- Estimated memory usage
- Estimated capacity and resource headroom
- Estimated cost
- Why this configuration was chosen
- Why a larger TP was not chosen
- Why prefix cache was or was not chosen
- Alternatives and the conditions under which they apply
- Confidence level of the current result
- Unverified assumptions
- Additional verification recommended before rollout

---

## 5. Recommended Scenarios to Cover

Prepare at least three example scenarios.

### Scenario 1: Customer-Service Chat with High Prefix Reuse

Characteristics:

- Long inputs
- Medium outputs
- Many requests sharing a knowledge-base prefix
- Strict TTFT requirements
- Clear traffic peaks

### Scenario 2: Long-Form Text Generation

Characteristics:

- Short inputs
- Long outputs
- Low prefix coverage (only a few requests carry a prefix)
- Decode capacity is the main bottleneck
- More concerned with ITL and output throughput

### Scenario 3: Cost-Sensitive Mixed Traffic

Characteristics:

- Contains chat, RAG, and long-form generation simultaneously
- Traffic varies over time
- Can choose high-performance GPUs or low-cost GPUs
- Requires trade-offs among cost, latency, and capacity headroom

---

## 6. Deliverables

Submit a runnable repository with a suggested structure like:

```
repository/
├── README.md
├── AI_USAGE.md
├── pyproject.toml / requirements.txt
├── src/
├── tests/
├── examples/
└── outputs/
```

### README.md

It must explain at least:

- Installation and how to run
- One complete run command
- System architecture
- Workload analysis methodology
- Memory estimation methodology
- Candidate generation and scoring methodology
- Closed-loop control strategy
- Known limitations
- How to onboard a new GPU, model, or inference backend

### AI_USAGE.md

This task allows and encourages AI coding tools. Briefly explain:

- Which AI tools were used
- Which parts AI mainly helped with
- One key suggestion that was adopted
- One AI suggestion that was rejected or corrected
- How AI-generated code was verified
- Which key technical judgments were made independently by you

No need to provide the full private conversation logs.

### Tests

Cover at least:

- Config validity
- GPU count constraints
- Memory estimation
- TP, PP, and replica resource computation
- SLO evaluation
- Plan ranking
- Degradation logic when profiles are missing
- Reconcile's consecutive-window checks
- Cooldown and anti-oscillation logic
- High-risk action identification

---

## 7. Not Required

Within 48 hours, the following are not required:

- Deploying a real large model
- Providing your own GPUs
- Performance benchmarking
- Writing CUDA kernels
- Setting up a Kubernetes cluster
- Calling real cloud platform APIs
- Implementing a complete production-grade scheduler
- Implementing a web UI

Please prioritize making the following core pipeline runnable:

```
Model + Cluster + Traffic + Profiles
                ↓
       Feasibility Analysis
                ↓
       Deployment Planning
                ↓
       Explainable Decision
                ↓
        Telemetry Reconcile
```

---

## 8. Evaluation Focus

We will focus on:

- Whether the resource and performance constraints of model inference are correctly understood
- The relationships among memory, KV cache, concurrency, and context length
- The distinct roles of TP, PP, and replicas
- The effect of GPU topology on parallelism choices
- The applicability of prefix cache to different workloads
- Whether hard constraints are satisfied first
- Whether the optimization objective is clear and configurable
- Whether missing data is handled sensibly
- Whether closed-loop control is safe and avoids configuration oscillation
- Whether the system is easy to extend to new GPUs and inference backends
- Whether AI coding tools are used effectively and their outputs verified
- Whether facts, estimates, assumptions, and risks are clearly stated

We will not use lines of code, UI polish, or the amount of AI tooling as primary evaluation criteria.

---

## 9. How to Submit

Within **48 hours**, send the following to this email address:

- A repository link or archive
- One reproducible run command
- Example inputs and outputs
- If anything is incomplete, state it clearly in the README

If you hit a blocking problem, contact me directly.

Thank you — looking forward to your solution.
