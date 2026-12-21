# Reconcile Decision Log

## Telemetry Analysis Summary

- Windows analyzed: 4
- TTFT: avg=305ms, max=320ms, trend=stable
- ITL: avg=25ms, max=26ms, trend=stable
- GPU utilization: avg=65.75%, max=68%
- KV cache utilization: avg=70.75%, max=73%
- Queue depth: avg=3.2, max=4, trend=stable
- Request rate: avg=5.17, max=5.50
- OOM events: 0, error rate: 0.0000
- SLO thresholds applied: p95 TTFT ≤ 2000ms, p95 ITL ≤ 35ms (source: plan snapshot (deployment_plan.yaml))
- ⚠️ **Observed load is far above the planning assumption**: telemetry peaks at 5.50 req/s while this plan was sized for 0.18 req/s peak, avg 0.08 req/s — 30× more. Capacity, latency and replica count in the plan all follow from that planning rate, so any violation below means the plan's input is out of date rather than that the deployment is a few replicas short: re-run `plan` with traffic that matches the observed rate before acting on the sizing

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

**Plan input is out of date (30× the planned peak).** Telemetry peaks at 5.50 req/s while this plan was sized for 0.18 req/s (avg 0.08 req/s), so the replica count, capacity headroom and latency estimates in this report describe a much smaller workload. No configuration change is justified by this telemetry, but re-run `plan` with traffic that matches the observed rate before treating the deployment as correctly sized. This is not a statement that the deployment is healthy.

## Safety Notes

- Actions are limited to one per reconcile cycle to avoid compounding changes
- Scale-down operations require more consecutive windows of low utilization
- High-risk changes (TP / PP / precision / GPU pool) require manual confirmation
- A cooldown period is enforced between consecutive actions
