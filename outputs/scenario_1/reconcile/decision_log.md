# Reconcile Decision Log

## Telemetry Analysis Summary

- Windows analyzed: 6
- TTFT: avg=908.33ms, max=1100ms, trend=increasing
- ITL: avg=39.83ms, max=43ms, trend=stable
- GPU utilization: avg=83.17%, max=90%
- KV cache utilization: avg=85.83%, max=92%
- Queue depth: avg=17.5, max=25, trend=increasing
- Request rate: avg=17.67, max=21.00
- OOM events: 0, error rate: 0.0020
- SLO thresholds applied: p95 TTFT ≤ 800ms, p95 ITL ≤ 45ms (source: plan snapshot (deployment_plan.yaml))
- ⚠️ **Observed load is far above the planning assumption**: telemetry peaks at 21.00 req/s while this plan was sized for 0.50 req/s peak, avg 0.14 req/s — 42× more. Capacity, latency and replica count in the plan all follow from that planning rate, so any violation below means the plan's input is out of date rather than that the deployment is a few replicas short: re-run `plan` with traffic that matches the observed rate before acting on the sizing

## Current Deployment

- GPU Pool: h800-sxm
- Backend: vllm
- Replicas: 1
- TP: 4
- PP: 1
- GPU Pool Capacity: 8 GPUs
- Precision: fp8
- Max Num Seqs: 16

## Recommended Actions

### Action 1: scale_replicas

- **Change**: `replicas` from `1` to `2`
- **Reason**: TTFT SLO violated for 4 consecutive windows with growing queue depth, scaling up to handle load
- **Confidence**: 0.87
- **Risk level**: low

## Unresolved Signals

**Plan input is out of date (42× the planned peak).** Telemetry peaks at 21.00 req/s while this plan was sized for 0.50 req/s (avg 0.14 req/s), so the replica count, capacity headroom and latency estimates in this report describe a much smaller workload. Any action listed above is computed on top of this stale baseline, so it does not substitute for re-sizing the deployment. Re-run `plan` with traffic that matches the observed rate before treating the deployment as correctly sized. This is not a statement that the deployment is healthy.

## Safety Notes

- Actions are limited to one per reconcile cycle to avoid compounding changes
- Scale-down operations require more consecutive windows of low utilization
- High-risk changes (TP / PP / precision / GPU pool) require manual confirmation
- A cooldown period is enforced between consecutive actions
