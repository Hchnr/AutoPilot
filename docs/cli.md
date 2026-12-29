# CLI Guide

Run the commands from the repository root. The [quick start](../README.md#quick-start) shows a complete `plan` and `reconcile` run. For command options, run `autopilot COMMAND --help`.

## Plan

Pass the model, cluster, backend capabilities, traffic trace, runtime profiles, and SLO constraints to `autopilot plan`. Set `--output` to write these files.

| File | Contents |
| --- | --- |
| `deployment_plan.yaml` | Recommended deployment configuration, including tensor and pipeline parallelism, precision, batching, caching, and replica count. |
| `alternatives.json` | Ranked alternatives and their trade-offs. |
| `memory_scenarios.json` | Modeled P99 and full-context GPU memory scenarios, including the plan revision and assumptions. |
| `decision_report.md` | Workload summary, constraints, estimates, rationale, and assumptions to verify. |

The plan records `gpu_pool_capacity` for scale-up limits alongside the SLO's `maximum_gpu_count`, and `planned_avg_rps` and `planned_peak_rps` so reconcile can detect load beyond its planning assumptions. `kv_sizing_context_tokens` records the per-sequence context length used for the [peak memory estimate](memory-estimation.md). For opt-in [seasonal forecasting](seasonality.md#opt-in-reconcile-integration), an input plan can carry `startup_delay_seconds` as a cold-start hint. The planner omits that input-only field from generated plans.

Use `--dry-run` to print the recommendation without generating files. You can omit `--output` in this mode. Pass `--memory-scenario-max-seqs N` to estimate the full-context scenario for N concurrent sequences. N must not exceed the recommended plan's `max_num_seqs`; when omitted, the scenario uses that maximum.

The terminal summary shows both the plan score and profile confidence. Confidence is 1.0 for an exact profile match, 0.7 for interpolation on the same GPU type, 0.5 for cross-GPU scaling, and 0.3 for conservative defaults. Calibrate non-exact estimates against measurements on the target hardware. See [profile-based latency estimation](scoring.md#profile-based-latency-estimation).

## Reconcile

Pass the current plan and telemetry JSONL to `autopilot reconcile`. It evaluates observed performance against the plan's SLO snapshot. An optional `--slo` file overrides the fields it declares, leaving the remaining thresholds to the snapshot when available. See [closed-loop control](closed-loop-control.md) for the policy and safeguards.

| File | Contents |
| --- | --- |
| `actions.json` | Proposed actions with confidence, risk level, and the revision of the plan used for the decision. Contains an empty list when there are no actions. |
| `decision_log.md` | Telemetry analysis and decision rationale. |
| `metrics.txt` | Active signals, utilization aggregates, and actions in Prometheus text exposition format. |
| `reconcile_state.json` | Cooldown history written when the cycle proposes an action. |

To scrape the metrics with Prometheus, publish `metrics.txt` as a `.prom` file in the node_exporter textfile collector's configured directory.

Use the same output directory across cycles to preserve cooldown history. Cooldown is measured by telemetry window index. Rerunning against the same snapshot after an action was proposed can yield “signals detected, but within cooldown.” To replay the first recommendation for an experiment, use a fresh output directory. If the history is unreadable, reconcile warns in the terminal and decision log that cooldown is skipped for that cycle and previous actions may repeat.

### Collect production telemetry

Use `autopilot collect-prometheus` to turn configured Prometheus queries into
quality-checked telemetry JSONL for `reconcile`. The
[Prometheus guide](prometheus-telemetry.md) covers required measurements,
freshness checks, histogram aggregation and replay windows.

## Apply and Rollback

Inspect `actions.json` and `decision_log.md` before applying a recommendation. Preview the changes without writing files.

```bash
autopilot apply \
  --plan outputs/scenario_1/plan/deployment_plan.yaml \
  --actions outputs/scenario_1/reconcile/actions.json \
  --output outputs/scenario_1/apply/ \
  --dry-run
```

Run the same command without `--dry-run` to update `deployment_plan.yaml` in place. Add `--canary-steps 3` to write a replica change in three validated stages. Other fields change in the final stage. All stages run in one invocation and update the local plan file. Any rollout timing and health checks belong to the system that deploys the plan.

`apply` verifies each action's starting value and, for current reconcile output, the exact plan revision. Run `reconcile` again after editing or regenerating the plan. The executor validates all stages before writing and preserves the plan's SLO metadata and cold-start hint. Supported changes are `replicas`, `max_num_seqs`, `tensor_parallel`, `kv_cache_dtype`, and `gpu_pool`.

The executor saves a byte-exact copy of the original plan and records the backup filename and stage history in `apply_log.json`. It logs each proposed stage before atomically replacing the plan file. Use a distinct output directory per apply to retain each operation's log. Coordinate plan generation and edits from other tools separately from `apply` and `rollback`.

Restore the plan from the corresponding apply directory, including after an interrupted apply.

```bash
autopilot rollback --output outputs/scenario_1/apply/
```

Rollback checks that the plan is still at a revision recorded by the operation. It refuses to restore over a newer edit. If rollback is interrupted, run it again with the same output directory. Once the log marks the operation as rolled back, a second rollback is rejected.

## Analyze routing observations

`autopilot analyze-routing --snapshot endpoints.jsonl` reads one JSON object
per endpoint and reports pool-level readiness, metric coverage, endpoint load
spread, cache locality and observed service errors. It prints JSON. Add
`--output analysis.json` to save it or `--as-of 2026-12-29T12:00:00Z` to
make an offline replay reproducible.

Each line describes one interval and the endpoint's latest state.

```json
{"pool":"chat", "endpoint":"pod-a", "observed_at":"2026-12-29T11:59:55Z", "window_start":"2026-12-29T11:55:00Z", "window_end":"2026-12-29T11:59:50Z", "ready":true, "active_requests":10, "queued_requests":2, "kv_utilization":0.5, "prefix_lookups_delta":100, "prefix_hits_delta":80, "completed_requests_delta":100, "failed_requests_delta":2, "p95_ttft_ms":300}
```

Pool and endpoint identifiers must be unique in each input. Timestamps require
timezones. All fields after `ready` may be omitted or null when unavailable.
Values named `*_delta` are already-computed counts for the exact interval
`[window_start, window_end)`. They are not raw cumulative Prometheus
counters. The data producer must use at least two counter samples and account
for resets before producing deltas, and supply null when no valid delta can be
calculated. Prefix hit rate is hits divided by lookups, weighted by lookup
counts across endpoints. Failures are included in completed requests, so the
failure rate divides failures by all completions. A zero denominator gives an
unknown ratio.

An endpoint is stale if its window ended more than `--max-age-seconds` before
`--as-of`. Future observations and mismatched intervals are disclosed. The
analysis leaves aggregate metrics null when any endpoint is stale or has an
unknown required metric, or when ready-endpoint windows do not match.
Endpoint P95 TTFT values are reported as a min/max range; they cannot be
combined into a global P95. `--imbalance-ratio` and `--minimum-load` set the
minimum relative active-request spread and load required for a skew suggestion.
Suggestions are read-only observations and do not change traffic routing.

## Verify

Use `autopilot verify` to launch a local llama.cpp, vLLM or SGLang server from a deployment plan and measure time to first token (TTFT) and inter-token latency (ITL). See [local verification](local-verification.md) for prerequisites, commands, telemetry export, and the measured closed-loop experiments.

## Request-Level SLO Goodput

Run the evaluate-goodput command with --requests outcomes.jsonl and --slo
slo.yaml to evaluate measured request outcomes. Each JSONL record has a
status of success, error, timeout, cancelled, or rejected, an optional group,
and measured ttft_ms, itl_p95_ms, and e2e_ms. The command compares each
successful request against the TTFT and per-request ITL thresholds in the SLO.
Provide --e2e-limit-ms to evaluate a per-request E2E threshold. This threshold
is separate from the SLO's advisory population P99 estimate.

Every submitted request contributes to the denominator. Failed, timed-out,
cancelled, rejected, and known out-of-budget requests are violations. A
successful request with a missing required measurement is inconclusive. The
report gives lower and upper attainment bounds overall and for every group.
--duration-seconds adds satisfied requests per second, and --hourly-cost
with duration estimates cost per 1,000 satisfied requests. Choose an observation
duration that includes the offered requests, and provide measured per-request
ITL values with a known token-timing basis.
## Kubernetes Deployment Preview

The kubernetes-preview command reads a Deployment through kubectl and compares
its desired replicas with a revision-bound reconcile action. Pass --plan,
--actions, --deployment, --namespace, and optionally --context. The JSON output
shows the Deployment UID, resource version, generation, observed generation,
desired/updated/available/ready counts and the proposed target. Missing status
counts remain null. Stale actions, mismatched Deployment replicas, incompatible
actions and targets above the plan's GPU limits are rejected.

This is an observation step. It requires kubectl, cluster connectivity and
permission to read the named Deployment.

## Applying Kubernetes Replica Actions

The `kubernetes-apply` command applies one revision-bound replica action to
a named Kubernetes Deployment. Run `kubernetes-preview` first to inspect the
plan revision, GPU budget, desired count, Deployment UID, resource version and
observed readiness. Set up a kubectl context with read and patch access to the
named Deployment.

```bash
autopilot kubernetes-preview --plan deployment_plan.yaml --actions actions.json \
  --deployment model --namespace inference --context my-cluster

autopilot kubernetes-apply --plan deployment_plan.yaml --actions actions.json \
  --deployment model --namespace inference --context my-cluster \
  --journal operations/change-001.json --timeout-seconds 120

autopilot kubernetes-rollback --journal operations/change-001.json \
  --timeout-seconds 120
```

The apply journal is written before the API mutation, and the JSON patch tests
the original Deployment UID, resource version and replica count. A successful
patch writes an operation ID into the Deployment annotations so retrying after
a client interruption can identify the applied change. Each operation needs a
separate journal; rerun the same command with the same journal to observe or
recover its status. Keep the original plan and action files to resume apply.

A `submitted` or `rolling_back` status means the API change was issued but
the controller has yet to report the expected generation and ready, updated
and available replicas. A `failed` status records Kubernetes's
`ProgressDeadlineExceeded`. A timeout leaves the journal available for
inspection and retry. Rollback tests the operation marker, UID, generation,
current replicas and latest resource version before restoring the old count.
It refuses to overwrite a later scale or Deployment specification change.

The executor changes only replica counts; ensure the external service and
rollout configuration can drain in-flight requests during scale-down. The
journal stores the kubectl context name. Coordinate external writers such as
HPA or other controllers and retain the journal on durable storage accessible
to retries.

### Explicit staged rollout

Add `--steps 2` (up to 1000) to split a change of at least two replicas into
at most that many distinct replica targets. Each invocation makes at most one
Deployment patch. `stage_submitted` means the current target is not yet ready;
retry the same command to observe it. `stage_ready` means the current stage is
ready: a subsequent explicit invocation rechecks readiness and advances one
stage. A completed rollout reports `ready`. Always reuse the same plan,
actions, journal and `--steps` value for retries. The plan can be synchronized
only after the final stage or a completed rollback. Rollback from an intermediate
stage returns to the original replica count, with the same ownership checks and
journal recovery as a single-step action. These are explicit operator steps,
not automatic progression or traffic-based canary analysis.

### Replica-controller ownership

Kubernetes preview reports HPA and KEDA ScaledObject resources that target the
Deployment. Apply and rollback recheck them before every replica mutation and
stop when a competing controller exists. They also stop if controller discovery
or listing fails. When Kubernetes API discovery reports that the KEDA
ScaledObject resource type is absent, the check proceeds with the HPA list.

These checks require permission to list namespace HPAs and, if installed,
ScaledObjects, plus API discovery. They are point-in-time checks. Another
controller could be created after the check and before the Deployment patch.
Use Kubernetes RBAC and admission policy to enforce a single owner throughout
the operation.

### Synchronizing a completed Kubernetes operation

After `kubernetes-apply` reports `ready`, synchronize the same local plan
before the next reconcile:

```bash
autopilot kubernetes-sync-plan --journal operations/change-001.json \
  --plan deployment_plan.yaml
```

The command reads the Deployment again and requires the same UID, operation
annotation and generation, and matching observed, ready, updated and
available replica counts. It changes the local plan's `replicas` field after
checking the original plan revision, preserving the plan's other fields. A
journaled plan update can be retried after interruption. New local edits or a
newer Deployment generation cause the command to refuse the sync.

After `kubernetes-rollback` reports `rolled_back`, run the same sync command
again to record the restored replica count. A cancelled operation has not
changed the plan and cannot be synced. The Deployment can change after this
point-in-time observation; use a fresh preview before the next mutation and
coordinate external plan editors with the executor.

## KEDA HTTP Scale-to-Zero

Use `autopilot keda-http-render` to generate a KEDA HTTP Add-on 0.16
InterceptorRoute and ScaledObject. The [integration guide](keda-http-zero.md)
covers rendering, ownership, installation dependencies and cold-start tests.
`autopilot keda-http-observe` reads the route's in-flight request metric from
Prometheus with source freshness checks.
## Collect llm-d routing observations

`autopilot collect-llmd-routing --inventory llmd.yaml --output endpoints.jsonl`
reads the listed endpoints directly and produces JSONL for `analyze-routing`.
The inventory is authoritative for pool membership and endpoint identity; use
individual model-server `/metrics` URLs, not a load-balanced service URL.

```yaml
bearer_token_env: LLMD_METRICS_TOKEN # omit for unauthenticated endpoints
timeout_seconds: 5
max_collection_seconds: 60
max_readiness_age_seconds: 60
targets:
  - pool: chat
    endpoint: pod-a
    url: https://pod-a.example:8000/metrics
    ready: true
    readiness_observed_at: '2026-12-29T12:00:00Z'
```

Provide a recently observed Kubernetes readiness value and its timestamp for
each endpoint, or omit both. Unknown, stale, future-dated or failed-scrape
readiness becomes null and blocks pool-wide aggregation. Successful scrape is
not a readiness check. Each row records `source_status` and
`source_scraped_at`. The common window is the scrape collection interval;
these values are instantaneous gauges, not interval averages. Collection fails
if its duration exceeds `max_collection_seconds`, and analysis uses each
scrape timestamp for freshness. Multiple model/engine series, inconsistent
labels or malformed gauge values are left unknown instead of aggregated.
Duplicate target URLs and endpoint identities are rejected. Redirects and URL
credentials, queries and fragments are refused; bearer credentials are read
from the named environment variable and are sent to every listed URL, so use
HTTPS and only trusted targets when configuring a token.

This adapter targets the vLLM metrics described in [llm-d 0.10 metrics](https://llm-d.ai/docs/0.10/operations/observability/metrics)
and [vLLM 0.10.2 metrics](https://docs.vllm.ai/en/v0.10.2/design/metrics.html):
`vllm:num_requests_running`, `vllm:num_requests_waiting`, and
`vllm:kv_cache_usage_perc`. Confirm these metrics and the target membership
against the deployed version; other backends and versions are not assumed
compatible. The vLLM per-engine labels include `model_name` and `engine`;
this adapter accepts only one series with consistent labels per endpoint and
never discovers or infers pool membership from labels. Prefix cache counters
count tokens and are cumulative. This one-scrape adapter cannot verify a
window, a reset, or token-to-request equivalence, so prefix deltas, failure
rates, and latency remain null even if similarly named metrics are exposed.


## Analyze tenant routing observations

`autopilot analyze-tenant-routing --observation observation.yaml --requests requests.jsonl`
reports observed tenant demand, pool and endpoint attribution, and request-level
SLO attainment bounds without contacting or changing a gateway. The observation
file declares one common arrival interval, an observation cutoff and explicit
per-tenant thresholds:

```yaml
window_start: '2026-12-29T12:00:00Z'
window_end: '2026-12-29T12:01:00Z'
observed_until: '2026-12-29T12:02:00Z'
minimum_requests: 20
tenants:
  - tenant: interactive
    ttft_limit_ms: 500
    itl_limit_ms: 40
    attainment_target: 0.99
  - tenant: batch
    ttft_limit_ms: 2000
    itl_limit_ms: 100
    attainment_target: 0.95
```

Supply one JSON object per request, with globally unique IDs and a `received_at`
in `[window_start, window_end)`. Every record must represent its state at the
same `observed_until`: terminal records require `completed_at` no later than the
cutoff; pending records must omit it. Include every offered request in the
selected cohort, including failed, rejected and pending requests. This is an
input responsibility: the report cannot prove input completeness, distinguish
sampling bias, or verify the gateway configuration. An empty file is allowed
and produces unknown attainment for each configured tenant.

```json
{"request_id":"req-1","tenant":"interactive","received_at":"2026-12-29T12:00:02Z","completed_at":"2026-12-29T12:00:03Z","status":"success","pool":"chat","endpoint":"pod-a","ttft_ms":120,"ttft_quality":"measured","itl_p95_ms":15,"itl_quality":"measured"}
{"request_id":"req-2","tenant":"batch","received_at":"2026-12-29T12:00:05Z","status":"pending"}
```

Status may also be `error`, `timeout`, `cancelled`, or `rejected`. Pool and
endpoint are optional; an endpoint requires a pool. Unknown attribution is
reported separately and may include requests never assigned a route. The
latencies are usable for SLO evaluation only when explicitly marked
`"measured"`; absent quality defaults to `"missing"`. `ttft_quality` also
accepts `"first_content_proxy"`, and `itl_quality` accepts `"chunk_proxy"`;
proxies remain unverified even when numeric values are present. A known SLO
violation or terminal failure is a violation; otherwise missing latency and
pending requests are inconclusive. Attainment bounds count inconclusive
requests as failures in the lower bound and successes in the upper bound.
A target is met or not met only when the appropriate bound establishes it and
at least `minimum_requests` are observed; otherwise it is unknown.

The optional Jain index compares *observed attainment rates*, not resource
allocation, demand satisfaction, or priority-policy fairness. It is null if
any configured tenant is absent, undersampled, has inconclusive requests, or
if every attainment rate is zero. A high index can coexist with universally
poor SLO outcomes. Different per-tenant SLOs and workload mixes affect the
comparison. These figures are observations, not statistically validated
inferences or weight recommendations, and no gateway policy is applied.
