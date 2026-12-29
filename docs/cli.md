# CLI Guide

Run the commands from the repository root. The [quick start](../README.md#quick-start) shows a complete `plan` and `reconcile` run. For command options, run `autopilot COMMAND --help`.

## Plan

Pass the model, cluster, backend capabilities, traffic trace, runtime profiles, and SLO constraints to `autopilot plan`. Set `--output` to write these files.

| File | Contents |
| --- | --- |
| `deployment_plan.yaml` | Recommended deployment configuration, including tensor and pipeline parallelism, precision, batching, caching, and replica count. |
| `alternatives.json` | Ranked alternatives and their trade-offs. |
| `decision_report.md` | Workload summary, constraints, estimates, rationale, and assumptions to verify. |

The plan records `gpu_pool_capacity` for scale-up limits alongside the SLO's `maximum_gpu_count`, and `planned_avg_rps` and `planned_peak_rps` so reconcile can detect load beyond its planning assumptions. `kv_sizing_context_tokens` records the per-sequence context length used for the [peak memory estimate](memory-estimation.md). For opt-in [seasonal forecasting](seasonality.md#opt-in-reconcile-integration), an input plan can carry `startup_delay_seconds` as a cold-start hint. The planner omits that input-only field from generated plans.

Use `--dry-run` to print the recommendation without generating files. You can omit `--output` in this mode.

The terminal summary shows both the plan score and profile confidence. Confidence is 1.0 for an exact profile match, 0.7 for interpolation on the same GPU type, 0.5 for cross-GPU scaling, and 0.3 for conservative defaults. Calibrate non-exact estimates against measurements on the target hardware. See [profile-based latency estimation](scoring.md#profile-based-latency-estimation).

## Reconcile

Pass the current plan and telemetry JSONL to `autopilot reconcile`. It evaluates observed performance against the plan's SLO snapshot. An optional `--slo` file overrides the fields it declares, leaving the remaining thresholds to the snapshot when available. See [closed-loop control](closed-loop-control.md) for the policy and safeguards.

| File | Contents |
| --- | --- |
| `actions.json` | Proposed actions with confidence and risk level. Contains an empty list when there are no actions. |
| `decision_log.md` | Telemetry analysis and decision rationale. |
| `metrics.txt` | Active signals, utilization aggregates, and actions in Prometheus text exposition format. |
| `reconcile_state.json` | Cooldown history written when the cycle proposes an action. |

To scrape the metrics with Prometheus, publish `metrics.txt` as a `.prom` file in the node_exporter textfile collector's configured directory.

Use the same output directory across cycles to preserve cooldown history. Cooldown is measured by telemetry window index. Rerunning against the same snapshot after an action was proposed can yield “signals detected, but within cooldown.” To replay the first recommendation for an experiment, use a fresh output directory. If the history is unreadable, reconcile warns in the terminal and decision log that cooldown is skipped for that cycle and previous actions may repeat.

## Apply and Rollback

Inspect `actions.json` and `decision_log.md` before applying a recommendation. Preview the changes without writing files.

```bash
autopilot apply \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --actions outputs/scenario_1/reconcile/actions.json \
  --output outputs/scenario_1/apply/ \
  --dry-run
```

Run the same command without `--dry-run` to update `deployment_plan.yaml` in place. When the action list contains `scale_replicas`, you can add `--canary-steps 3` to write the replica change in three validated stages. Other field changes are written in the final stage. These commands modify the plan file on disk.

`apply` validates the merged plan before writing. It accepts actions that change `replicas`, `max_num_seqs`, `tensor_parallel`, `kv_cache_dtype`, or `gpu_pool`, and rejects an empty action list, unknown actions, or field mismatches. It saves the original plan in `plan_before_apply.yaml` and records the applied actions and stage in `apply_log.json`. Use a distinct output directory for each apply to retain earlier backups.

Restore the plan from the corresponding apply directory.

```bash
autopilot rollback --output outputs/scenario_1/apply/
```

A successful rollback marks the operation as rolled back. A second rollback from the same log is rejected.

## Verify

Use `autopilot verify` to launch a local llama.cpp or vLLM server from a deployment plan and measure time to first token (TTFT) and inter-token latency (ITL). See [local verification](local-verification.md) for prerequisites, commands, telemetry export, and the measured closed-loop experiments.
