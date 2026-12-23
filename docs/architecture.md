# System Architecture

## Overview

AutoPilot is composed of a set of composable modules, each with a single responsibility:

```
src/autopilot/
├── cli.py                     # Click CLI — parses arguments, invokes the orchestrator
├── orchestrator.py            # Chains modules to complete the plan/reconcile workflows
├── loader.py                  # Deserializes YAML/JSONL into Pydantic models
├── models/                    # Pydantic v2 data contracts
│   ├── model_spec.py          # Large model architecture definitions
│   ├── cluster.py             # GPU resource pool specs
│   ├── backend.py             # Inference backend capability definitions
│   ├── traffic.py             # Per-request traffic records + WorkloadSummary
│   ├── profile.py             # Runtime profiles
│   ├── slo.py                 # SLO objectives and constraints
│   ├── plan.py                # Deployment plan + PlanResult
│   └── telemetry.py           # Runtime metrics + ReconcileAction/Result
├── analyzer/
│   └── workload.py            # Traffic → WorkloadSummary
├── estimator/
│   ├── memory.py              # Architecture → GPU memory requirements
│   └── profile_lookup.py      # Configuration → latency estimates (with multi-level fallback)
├── planner/
│   ├── candidate_generator.py # Exhaustive search of the space + pruning
│   └── scorer.py              # Multi-objective scoring and ranking
├── reconciler/
│   ├── analyzer.py            # Telemetry → trend summary
│   ├── decision_engine.py     # Trends → adjustment actions
│   ├── safeguards.py          # Oscillation prevention controls
│   └── state.py               # Cross-cycle state persistence (cooldown windows)
└── reporter/
    ├── plan_reporter.py       # PlanResult → decision_report.md
    └── reconcile_reporter.py  # ReconcileResult → decision_log.md
```

## Data Flow — Plan

```
model.yaml ─────────┐
cluster.yaml ───────┤
backends.yaml ──────┤──→ loader.py ──→ typed models
traffic.jsonl ──────┤                      │
profiles.yaml ──────┤                      ▼
slo.yaml ───────────┘              orchestrator.plan_workflow()
                                           │
                    ┌──────────────────────┼───────────────────────┐
                    ▼                      ▼                       ▼
           workload.analyze()    memory.MemoryEstimator    profile_lookup.ProfileLookup
                    │                      │                       │
                    └──────────────────────┼───────────────────────┘
                                           ▼
                              candidate_generator.generate_candidates()
                                           │
                                           ▼
                              scorer.score_and_rank()
                                           │
                                           ▼
                              PlanResult (recommended plan + alternatives)
                                           │
                                           ▼
                              reporter → deployment_plan.yaml
                                        → alternatives.json
                                        → decision_report.md
```

## Data Flow — Reconcile

```
deployment_plan.yaml ──┐
telemetry.jsonl ───────┘──→ loader.py ──→ typed models
                                              │
                                              ▼
                                   orchestrator.reconcile_workflow()
                                              │
                              ┌────────────────┼────────────────┐
                              ▼                                 ▼
                   analyzer.analyze_telemetry()      decision_engine.decide_actions()
                              │                                 │
                              └────────────────┬────────────────┘
                                               ▼
                                    safeguards.is_allowed()
                                               │
                                               ▼
                                    ReconcileResult (action list)
                                               │
                                               ▼
                                    reporter → actions.json
                                             → decision_log.md
```

## Design Principles

1. **Typed contracts** — all data passed between modules goes through Pydantic models with validation rules
2. **Determinism** — identical inputs always produce identical outputs (no randomness in scoring)
3. **Explicit confidence** — every estimate carries a confidence score (0-1) that states data quality
4. **Safe degradation** — when profile data is missing, conservative estimates are used and flagged with low confidence
5. **Separation of concerns** — the Plan phase is purely offline; the Reconcile phase is purely reactive; models are shared but state is not
