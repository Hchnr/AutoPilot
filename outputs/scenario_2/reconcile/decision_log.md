# Reconcile Decision Log

## Telemetry Analysis Summary

- Windows analyzed: 4
- TTFT: avg=305ms, max=320ms, trend=stable
- ITL: avg=25ms, max=26ms, trend=stable
- GPU utilization: avg=66%, max=68%
- KV cache utilization: avg=71%, max=73%
- Queue depth: avg=3.2, max=4, trend=stable
- Request rate: avg=5.17, max=5.50
- OOM events: 0, error rate: 0.0000
- SLO thresholds applied: p95 TTFT ≤ 2000ms, p95 ITL ≤ 35ms (source: plan snapshot (deployment_plan.yaml))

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

**No action needed.** Current deployment is within acceptable parameters.

## Safety Notes

- Actions are limited to one per reconcile cycle to avoid compounding changes
- Scale-down operations require more consecutive windows of low utilization
- High-risk changes (TP / PP / precision / GPU pool) require manual confirmation
- A cooldown period is enforced between consecutive actions
