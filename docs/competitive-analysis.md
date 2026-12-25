# Competitive Analysis & Capability Gap Review

> Research date: 2026-12. Competitor conclusions are based on their public docs and papers; AutoPilot capabilities are based on the codebase as of the latest cost-tuning work (1218 tests). The original gap ranking is kept for history; see the "Implementation status" section for what has since landed and "Benchmark cost gap status" for measured differences against the reference arms.

## 1. Positioning

AutoPilot is an **offline "plan + reconcile advisory" tool**: the plan stage exhaustively searches the model/cluster/traffic/profile/SLO configuration space and produces a recommendation with a full decision chain; the reconcile stage turns telemetry into human-executable adjustment recommendations (risk-tiered, cooldown-damped, with signal disclosure). A guarded file-level `apply`/`rollback` CLI provides atomic writes, backups and dry-run, but the reconcile loop does not yet auto-execute or auto-rollback actions.

Competitors are generally **online control planes**: they directly drive Kubernetes scaling or gateway routing.

## 2. Capability Matrix

| Capability | AutoPilot | NVIDIA Dynamo Planner | AIBrix | llm-d | SkyPilot Endpoints |
|---|---|---|---|---|---|
| Config search (TP/PP/precision/batch/cache) | ✅ exhaustive + pruning + alternative ranking + no-solution diagnostics | ✅ profiler-driven | ⚠️ scaling-focused | ⚠️ routing-focused | ⚠️ placement-focused |
| Closed-loop adjustment advice (signals + safeguards + disclosure) | ✅ 8 signal types + cooldown + hysteresis + risk tiers | ✅ | ✅ | ✅ | ✅ |
| Automatic execution of adjustments | ⚠️ advisory loop + guarded file `apply`/`rollback`; no auto-execution | ✅ drives K8s directly | ✅ HPA/KEDA adapters | ✅ at the gateway | ✅ multi-cluster recovery |
| Prefill/Decode disaggregation planning | ❌ | ✅ core capability | ✅ | ✅ core capability | ❌ |
| Per-request SLO routing / admission (e.g. `x-slo-ttft-ms`) | ❌ | ⚠️ partial | ⚠️ | ✅ header-level, rejects admission over budget | ❌ |
| Predictive autoscaling | ⚠️ heuristic predictive (TTFT band, load evidence, severe fast path, GPU headroom, configurable cost modes); no learned forecasting | ✅ predictive + profiles | ✅ | ✅ | ⚠️ |
| Prometheus / Grafana integration | ⚠️ OpenMetrics `metrics.txt` exporter; no bundled Grafana dashboards | ✅ official dashboards | ✅ | ✅ | ✅ |
| Multi-cluster / multi-region placement & recovery | ❌ | ⚠️ single K8s plane | ⚠️ | ❌ | ✅ core capability (cross-cluster scaling + recovery) |
| KV cache offload / transfer awareness | ❌ | ✅ | ✅ NIXL | ✅ | ❌ |
| Decision transparency / audit artifacts | ✅ strongest (full decision_report/log chains) | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| Stale-input detection (load beyond plan) | ✅ | ❌ | ❌ | ❌ | ❌ |
| Explicit state-corruption disclosure (no silent fallback) | ✅ | ❌ | ❌ | ❌ | ❌ |
| Cost/latency tuning profiles | ✅ `balanced` / `cost_saver` + explicit `--headroom-threshold` (0.65–0.85), benchmarked 5-seed | ⚠️ | ⚠️ | ✅ | ⚠️ |

## 3. Gap Ranking (implementation priority)

1. **Prometheus/OpenMetrics export** (low cost, high ops value). Reconcile already emits structured signals/actions; a metrics exporter is all that is needed to plug into existing monitoring stacks. Today each cycle requires a human to read decision_log.md.
2. **Predictive autoscaling**. `analyzer/workload.py` already detects time patterns (peak/valley), but reconcile is purely reactive trailing-streak logic; using the existing time pattern to look ahead at the next window avoids "react only after the peak arrives, then wait 3 more windows to confirm".
3. **Recommendation executor (apply + rollback)**. Dynamo/AIBrix mutate K8s directly; AutoPilot's actions.json is human-executed. A semi-automatic executor with per-action audit and dry-run semantics (plan already has `--dry-run`) is the right first step.
4. **Prefill/Decode disaggregation planning**. For long-generation workloads (scenario_2_long_generation), P/D disaggregation is now mainstream; the planner only covers TP/PP within a single replica and lacks a disaggregated topology dimension.
5. **Multi-cluster placement**. SkyPilot-style "one YAML declaration + cross-cluster scheduling + failure recovery"; lower priority for the self-hosted private-cloud use case.

### Implementation status (original five gaps landed)

| # | Gap | Implementation | Evidence |
|---|-----|----------------|----------|
| 1 | Prometheus export | `reporter/metrics_exporter.py`: reconcile now emits `metrics.txt` (monitoring metrics share the same semantics as decision signals; active-signal keys are drift-guarded by a test that syncs them with the reporter's disclosure keys) | Predecessor commit `9a13497` |
| 2 | Predictive scale-up | Reconcile decision engine: when TTFT sits in the 80%–100% band (or has one mild breach <1.25× SLO) with load evidence (TTFT jump plus queue or request-rate growth), emits a low-priority scale_up recommendation at 0.65 confidence; a severe overload window (p95 ≥1.25× SLO + GPU ≥90%) takes the 0.80 fast path; discloses `predictive_scale_up_blocked` when the pool has no spare GPUs | Commits `7ecdf31`, `5ba36e9`, `385bd06` |
| 3 | Apply + rollback | `reconciler/executor.py` + `autopilot apply/rollback`: validate-before-write atomic apply, byte-exact backup, apply_log.json, double-rollback rejection; dry-run writes nothing | PR #1 (`a2489e3`) |
| 4 | P/D disaggregation advisory | `planner/disaggregation.py`: phase-dominated workloads on >= 2-pool clusters get a two-pool split advisory that states the unmodeled KV transfer overhead and never changes the recommended plan | PR #2 (`a800765`) |
| 5 | Multi-pool placement | `planner/placement.py`: when a pool is at capacity, overflow replicas are placed cheapest-same-GPU-type-pool first; partial absorption discloses an explicit shortfall and the unmodeled cross-pool routing cost | PR #3 (`8f93260`) |
| 6 | Cost/latency tuning (follow-up) | `decision_engine.resolve_headroom_threshold`: `balanced` (70%) / `cost_saver` (75%) headroom profiles plus explicit in-range threshold override; quiet idle reclaim and latest-window chaining guard; config validated before I/O and exposed via CLI/benchmark flags | PRs #27, #32, #34, #35, #36 |

### Benchmark cost gap status (5 seeds)

Latest measured results (`docs/benchmark.md`): default `balanced` leads all reference arms on time-to-capacity and TTFT violation rate for all three presets (`paper-5min` 20.0s / 24.1% / 8705ms / 305; `slow-ramp-30min` 0.05% / 299ms / 317; `local-m4-5min` 8.4s / 2.4% / 1274ms / 3428), while `cost_saver` trades latency for lower paper/slow cost (294.6 / 295.5; local unchanged). Remaining honest gaps: cost premium on `paper-5min` (~6% balanced, ~2.6% cost_saver) and `local-m4-5min` (~5.8%), `slow-ramp` still above llm-d cost (236) and its p95 299ms still above Dynamo (239ms), plus no learned seasonal forecast or closed-loop rollback. Pending-capacity awareness and latency-slack tail reclaim were prototyped but rejected for regressing latency or oscillation and are not defaults.

## 4. AutoPilot Differentiators (keep these)

- **Decision explainability**: plan/reconcile both produce full decision-chain reports, including quantified trade-offs for rejected alternatives.
- **No silent fallback**: duplicate YAML/JSON keys are rejected explicitly, corrupted state files are disclosed with the reason, and estimates from non-exact profiles drop confidence explicitly.
- **Cooldown counted by window index**: missing telemetry windows neither inflate nor erase evidence duration (competitors generally count raw records).
- **`load_beyond_plan` stale-input detection**: when observed rates fall outside the plan's valid range, the tool says the plan inputs are stale instead of blindly tuning on latency signals.

## 5. Sources

- NVIDIA Dynamo Planner: <https://docs.dynamo.nvidia.com/dynamo/v1.1.0/components/planner>
- AIBrix Autoscaler: <https://aibrix.readthedocs.io/latest/designs/aibrix-autoscaler.html>
- llm-d docs: <https://llm-d.ai/docs/0.7>
- SkyPilot Endpoints: <https://skypilot.ai/blog/skypilot-endpoints>
- TokenScale (arXiv 2512.03416): <https://arxiv.org/abs/2512.03416v1>
- Scissorhands (arXiv 2501.08090): <https://arxiv.org/abs/2501.08090>
