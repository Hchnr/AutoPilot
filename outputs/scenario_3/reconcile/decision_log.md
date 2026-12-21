# Reconcile Decision Log

## Telemetry Analysis Summary

- Windows analyzed: 4
- TTFT: avg=500ms, max=520ms, trend=stable
- ITL: avg=30ms, max=31ms, trend=stable
- GPU utilization: avg=55.25%, max=58%
- KV cache utilization: avg=60%, max=62%
- Queue depth: avg=5.2, max=6, trend=stable
- Request rate: avg=8.00, max=8.50
- OOM events: 0, error rate: 0.0000
- SLO thresholds applied: p95 TTFT ≤ 1500ms, p95 ITL ≤ 50ms (source: plan snapshot (deployment_plan.yaml))
- ⚠️ **Observed load is far above the planning assumption**: telemetry peaks at 8.50 req/s while this plan was sized for 0.25 req/s peak, avg 0.11 req/s — 34× more. Capacity, latency and replica count in the plan all follow from that planning rate, so any violation below means the plan's input is out of date rather than that the deployment is a few replicas short: re-run `plan` with traffic that matches the observed rate before acting on the sizing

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

**Plan input is out of date (34× the planned peak).** Telemetry peaks at 8.50 req/s while this plan was sized for 0.25 req/s (avg 0.11 req/s), so the replica count, capacity headroom and latency estimates in this report describe a much smaller workload. No configuration change is justified by this telemetry, but re-run `plan` with traffic that matches the observed rate before treating the deployment as correctly sized. This is not a statement that the deployment is healthy.

## Safety Notes

- Actions are limited to one per reconcile cycle to avoid compounding changes
- Scale-down operations require more consecutive windows of low utilization
- High-risk changes (TP / PP / precision / GPU pool) require manual confirmation
- A cooldown period is enforced between consecutive actions
