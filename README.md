# AutoPilot — Automated Optimization for LLM Inference Deployment

[简体中文](docs/README.zh-CN.md)

AutoPilot uses model specifications, GPU inventory, traffic traces, runtime profiles, and service-level objectives (SLOs) to recommend an LLM inference deployment. It then uses runtime telemetry to recommend adjustments to the running configuration.

## Installation

Requires Python 3.11 or later.

```bash
git clone https://github.com/Hchnr/AutoPilot.git
cd AutoPilot
python -m pip install -e .
```

## Quick Start

From the repository root, use the customer-service chat example to generate a deployment plan and evaluate it against sample telemetry.

```bash
autopilot plan \
  --model examples/scenario_1_customer_service/model.yaml \
  --cluster examples/scenario_1_customer_service/cluster.yaml \
  --backends examples/scenario_1_customer_service/backends.yaml \
  --traffic examples/scenario_1_customer_service/traffic.jsonl \
  --profiles examples/scenario_1_customer_service/runtime_profiles.yaml \
  --slo examples/scenario_1_customer_service/slo.yaml \
  --output outputs/scenario_1/plan/

autopilot reconcile \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --telemetry examples/scenario_1_customer_service/telemetry.jsonl \
  --output outputs/scenario_1/reconcile/
```

`plan` writes the recommended configuration, ranked alternatives, and a decision report. `reconcile` records proposed actions and their rationale. Use `apply` to update the plan file and `rollback` to restore it. Use `verify` to measure latency with a local llama.cpp or vLLM server. [CLI guide](docs/cli.md) · [Local verification](docs/local-verification.md)

## How It Works

| Step | Method |
| --- | --- |
| Analyze workload | Use token-length percentiles, request rates, and prefix reuse to estimate concurrency and inform batching and caching. [Workload analysis](docs/workload-analysis.md) |
| Check memory | Estimate per-GPU memory from model weights, KV cache, runtime overhead, and a safety margin. [Memory estimation](docs/memory-estimation.md) |
| Rank candidates | Search GPU pools, backends, precisions, and parallelism settings. Filter by resource and latency constraints, then rank by the chosen objective. [Candidate generation and scoring](docs/scoring.md) |
| Adjust online | Use telemetry windows to detect latency violations and resource pressure. Apply confirmation windows, cooldowns, and capacity limits before recommending a change. [Closed-loop control](docs/closed-loop-control.md) |

## Known Limitations

AutoPilot models decoder-only architectures. Latency estimates depend on calibrated runtime profiles, and P99 end-to-end latency is reported as an advisory estimate. [Latency estimation](docs/scoring.md#profile-based-latency-estimation) · [Memory limits](docs/memory-estimation.md#limitations) · [Control limits](docs/closed-loop-control.md#limitations)

## Documentation

- [System architecture and project structure](docs/architecture.md)
- [Adding GPUs, models, and inference backends](docs/extending.md)
- [Testing and runnable scenarios](docs/testing.md)
- [Scenario analysis](docs/scenario-analysis.md) and [key design considerations](docs/key-considerations.md)
- [Seasonal forecasting](docs/seasonality.md)
- [Autoscaler benchmark against KEDA, llm-d, and Dynamo reference policies](docs/benchmark.md)
