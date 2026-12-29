# System Architecture

## Overview

`plan` explores deployment configurations offline using static inputs. `reconcile`
uses runtime telemetry to recommend adjustments to a plan. Both workflows use the
same typed data models. The [CLI guide](cli.md) also covers applying, rolling back,
and locally verifying a plan.

## Project Structure

```
src/autopilot/
├── cli.py                      # Click command entry points
├── orchestrator.py             # Public imports for plan_workflow and reconcile_workflow
├── loader.py                   # Load and validate YAML and JSONL inputs
├── models/                     # Pydantic v2 input and result models
├── workflows/
│   ├── plan.py                 # Planning and artifact writing
│   └── reconcile.py            # Telemetry analysis, decisions, and artifact writing
├── analyzer/
│   ├── workload.py             # Analyze request logs
│   ├── capacity.py             # Estimate per-replica serving capacity
│   └── seasonality.py          # Detect and forecast repeating traffic patterns
├── estimator/
│   ├── memory.py               # Estimate per-GPU memory requirements
│   └── profile_lookup.py       # Match runtime profiles or select fallbacks
├── planner/
│   ├── candidate_generator.py  # Search and prune deployment configurations
│   └── scorer.py               # Estimate latency, score, and rank candidates
├── reconciler/
│   ├── analyzer.py             # Summarize telemetry trends
│   ├── decision_engine.py      # Public imports for the decision engine
│   ├── decision/               # Signal detection and action selection
│   ├── safeguards.py           # Cooldown and per-cycle action limits
│   ├── state.py                # Persist cooldown across reconcile runs
│   └── executor.py             # Apply and roll back plan file changes
├── reporter/                   # Format console messages, reports, and metrics
└── verifier/                   # Launch local backends and measure serving latency
```

## Data Flow — Plan

```
model.yaml ────────────┐
cluster.yaml ──────────┤
backends.yaml ─────────┤
traffic.jsonl ─────────┤
runtime_profiles.yaml ─┤
slo.yaml ──────────────┘
           │
           ▼
     Load typed inputs → Analyze workload
           │
           ▼
     Generate feasible candidates with memory estimates and runtime profiles
           │
           ▼
     Estimate latency, score, and rank candidates
           │
           ▼
     Write deployment_plan.yaml, alternatives.json, and decision_report.md
```

## Data Flow — Reconcile

```
deployment_plan.yaml ──┐
telemetry.jsonl ────────┘
           │
           ▼
     Load typed inputs and resolve SLO constraints
           │
           ▼
     Analyze telemetry → Propose actions → Check safeguards
           │
           ▼
     Write actions.json, decision_log.md, and metrics.txt
     Persist reconcile_state.json when an action is recommended
```

## Design Principles

1. **Typed contracts** — all data passed between modules goes through Pydantic models with validation rules
2. **Determinism** — identical inputs always produce identical outputs (no randomness in scoring)
3. **Explicit confidence** — every estimate carries a confidence score (0-1) that states data quality
4. **Safe degradation** — when profile data is missing, conservative estimates are used and flagged with low confidence
5. **Scoped state** — offline planning and telemetry-driven reconciliation share data models. Reconcile stores cooldown state across runs.
