"""Randomized (fixed-seed) property tests: generated plans and closed-loop actions must satisfy their own declared hard constraints.

Per-case assertions only cover scenarios the test author thought of. Here a
fixed seed generates a set of mutated configs/telemetry, and several
properties that must hold for any input are checked uniformly:

- Plan: the TTFT/ITL, per-GPU memory, capacity headroom, and GPU count
  (pool capacity and GPU budget) of recommended and alternative plans must
  genuinely be within constraints — otherwise "feasible plans" amount to
  ordering hardware against wrong capacity.
- Plan: the backend capabilities a plan enables (KV dtype / TP / PP /
  precision / prefix cache / chunked prefill) must all be within the
  selected backend's own declared ranges, otherwise deploying the artifact
  will fail at startup.
- Reconcile: actions must not be no-ops (same before/after values), scale-up
  must not exceed pool capacity or the GPU budget, replicas/concurrency/TP
  must not drop to illegal values, and no duplicate actions may be produced
  during cooldown.
- Reconcile: "current deployment is within acceptable parameters" must not
  coexist with risk signals in the telemetry, nor appear when the observed
  load far exceeds the plan's planning assumptions — that "acceptable"
  verdict only holds for the planned load.
"""

import json
import math
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from autopilot.loader import InputLoadError
from autopilot.orchestrator import plan_workflow, reconcile_workflow
from autopilot.planner.candidate_generator import MIN_MAX_NUM_SEQS
from autopilot.reconciler.decision_engine import LOAD_BEYOND_PLAN_FACTOR

EXAMPLE = (
    Path(__file__).resolve().parent.parent
    / "examples"
    / "scenario_1_customer_service"
)
# Fixed seed: failures can be reproduced down to the exact config
SEED = 20260620


def _dump(tmp_path: Path, name: str, data: object) -> str:
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True))
    return str(path)


def _mutated_configs(rng: random.Random, count: int):
    model_base = yaml.safe_load((EXAMPLE / "model.yaml").read_text())
    cluster_base = yaml.safe_load((EXAMPLE / "cluster.yaml").read_text())
    backends_base = yaml.safe_load((EXAMPLE / "backends.yaml").read_text())
    slo_base = yaml.safe_load((EXAMPLE / "slo.yaml").read_text())

    for _ in range(count):
        model = dict(model_base)
        model["num_layers"] = rng.choice([16, 24, 28, 32, 40, 48, 60, 80])
        model["num_kv_heads"] = rng.choice([2, 4, 8, 10, 20])
        model["hidden_size"] = rng.choice([2048, 2560, 4096, 5120])
        model["max_model_len"] = rng.choice([4096, 8192, 16384, 32768])
        model["supported_precisions"] = rng.choice(
            [["bf16"], ["fp8"], ["bf16", "fp8"], ["fp16"]]
        )

        cluster = {"gpu_pools": []}
        for pool in cluster_base["gpu_pools"]:
            mutated = dict(pool)
            mutated["count"] = rng.choice([1, 2, 4, 8])
            mutated["memory_gb"] = rng.choice([24, 40, 48, 80])
            mutated["topology"] = rng.choice(["nvlink", "pcie"])
            mutated["hourly_cost_per_gpu"] = rng.choice([0.5, 1.0, 2.8, 6.0])
            cluster["gpu_pools"].append(mutated)

        backends = {"backends": {}}
        for name, spec in backends_base["backends"].items():
            mutated = dict(spec)
            mutated["tp_values"] = rng.choice([[1, 2, 4], [1, 2, 4, 8], [2, 4], [1, 8]])
            mutated["pp_values"] = rng.choice([[1], [1, 2]])
            mutated["supported_precisions"] = rng.choice(
                [["bf16"], ["bf16", "fp8"], ["fp8"], ["fp16", "bf16"]]
            )
            backends["backends"][name] = mutated

        slo = {
            "objective": dict(slo_base["objective"]),
            "constraints": dict(slo_base["constraints"]),
        }
        slo["constraints"]["p95_ttft_ms"] = rng.choice([500, 800, 1200, 3000])
        slo["constraints"]["p95_itl_ms"] = rng.choice([20, 45, 80, 150])
        slo["constraints"]["minimum_capacity_headroom"] = rng.choice(
            [0.1, 0.2, 0.3, 0.5]
        )
        slo["constraints"]["minimum_quality_retention"] = rng.choice(
            [0.95, 0.98, 0.99]
        )
        slo["constraints"]["maximum_gpu_count"] = rng.choice([2, 4, 8, 16])
        yield model, cluster, backends, slo


def test_generated_plans_respect_declared_constraints(tmp_path):
    """Regression: recommended/alternative plans must genuinely satisfy the SLO, memory, and GPU count limits stated in the report."""
    rng = random.Random(SEED)
    traffic = (EXAMPLE / "traffic.jsonl").read_text()
    profiles = str(EXAMPLE / "runtime_profiles.yaml")
    checked = 0

    for index, (model, cluster, backends, slo) in enumerate(
        _mutated_configs(rng, 40)
    ):
        case = tmp_path / f"case{index}"
        case.mkdir()
        traffic_path = case / "traffic.jsonl"
        traffic_path.write_text(traffic)
        try:
            result = plan_workflow(
                model_path=_dump(case, "model", model),
                cluster_path=_dump(case, "cluster", cluster),
                backends_path=_dump(case, "backends", backends),
                traffic_path=str(traffic_path),
                profiles_path=profiles,
                slo_path=_dump(case, "slo", slo),
                output_dir=str(case / "out"),
                write_output=False,
            )
        except InputLoadError:
            # The mutated combination is itself invalid (divisibility/field
            # constraints), unrelated to the properties under test
            continue
        except RuntimeError as error:
            # No solution is a legitimate conclusion, but it must be explainable
            assert str(error).startswith("Cannot generate any feasible deployment plan")
            continue

        pools = {pool["id"]: pool for pool in cluster["gpu_pools"]}
        constraints = slo["constraints"]
        for plan in [result.recommended, *result.alternatives]:
            checked += 1
            pool = pools[plan.gpu_pool]
            total_gpus = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
            assert plan.estimated_p95_ttft_ms <= constraints["p95_ttft_ms"] + 1e-9
            assert plan.estimated_p95_itl_ms <= constraints["p95_itl_ms"] + 1e-9
            assert plan.estimated_peak_memory_per_gpu_gb <= pool["memory_gb"] + 1e-9
            assert (
                plan.estimated_capacity_headroom + 1e-9
                >= constraints["minimum_capacity_headroom"]
            )
            assert plan.estimated_memory_headroom >= -1e-9
            assert total_gpus <= pool["count"]
            assert total_gpus <= constraints["maximum_gpu_count"]
            if plan.gpu_pool_capacity is not None:
                assert plan.gpu_pool_capacity == pool["count"]
            assert math.isclose(
                plan.estimated_hourly_cost,
                total_gpus * pool["hourly_cost_per_gpu"],
            )
            assert 0 < plan.confidence <= 1.0
            assert math.isfinite(plan.score)

    # A decent share of the mutated configs should yield plans, otherwise the
    # assertions are effectively not running
    assert checked >= 10


def test_candidates_respect_backend_declared_capabilities(tmp_path):
    """Regression: recommended/alternative plans must not enable capabilities the backend does not declare.

    KV dtype / TP / PP / precision / prefix cache / chunked prefill must all be
    within the declared ranges of **the backend the plan itself selects**. Such
    out-of-range usage does not raise an exception during generation; it only
    makes the operator's vLLM/SGLang fail to start when fed
    deployment_plan.yaml (e.g. the backend does not support fp8 KV, tp is not
    in tp_values, pp is unimplemented).
    """
    rng = random.Random(SEED + 1)
    traffic = (EXAMPLE / "traffic.jsonl").read_text()
    profiles = str(EXAMPLE / "runtime_profiles.yaml")
    checked = 0

    for index, (model, cluster, backends, slo) in enumerate(
        _mutated_configs(rng, 30)
    ):
        # On top of the generic mutations, tighten capability declarations to
        # specifically create "capability boundary" scenarios
        for spec in backends["backends"].values():
            spec["supported_kv_cache_dtypes"] = rng.choice(
                [["auto"], ["auto", "fp8"], ["fp8"]]
            )
            features = dict(spec.get("features") or {})
            features["prefix_cache"] = rng.choice([True, False])
            features["chunked_prefill"] = rng.choice([True, False])
            spec["features"] = features

        case = tmp_path / f"cap{index}"
        case.mkdir()
        traffic_path = case / "traffic.jsonl"
        traffic_path.write_text(traffic)
        try:
            result = plan_workflow(
                model_path=_dump(case, "model", model),
                cluster_path=_dump(case, "cluster", cluster),
                backends_path=_dump(case, "backends", backends),
                traffic_path=str(traffic_path),
                profiles_path=profiles,
                slo_path=_dump(case, "slo", slo),
                output_dir=str(case / "out"),
                write_output=False,
            )
        except InputLoadError:
            continue
        except RuntimeError as error:
            assert str(error).startswith("Cannot generate any feasible deployment plan")
            continue

        for plan in [result.recommended, *result.alternatives]:
            spec = backends["backends"][plan.backend]
            assert plan.precision in spec["supported_precisions"]
            assert plan.precision in model["supported_precisions"]
            assert plan.tensor_parallel in spec["tp_values"]
            assert plan.pipeline_parallel in spec["pp_values"]
            assert plan.kv_cache_dtype in spec["supported_kv_cache_dtypes"]
            if plan.enable_prefix_cache:
                assert spec["features"]["prefix_cache"], (
                    f"{plan.backend} enabled prefix_cache without declaring it"
                )
            if plan.enable_chunked_prefill:
                assert spec["features"]["chunked_prefill"], (
                    f"{plan.backend} enabled chunked_prefill without declaring it"
                )
            checked += 1

    assert checked >= 10


_TELEMETRY_RPS = 12.5


def _telemetry_rows(
    count: int,
    *,
    ttft: float,
    itl: float,
    error_rate: float,
    kv: float,
    utilization: float,
    oom: int,
    queue_depth: int,
) -> list[dict]:
    start = datetime(2026, 6, 20, tzinfo=UTC)
    return [
        {
            "timestamp": (start + timedelta(minutes=5 * i)).isoformat().replace(
                "+00:00", "Z"
            ),
            "request_rate": _TELEMETRY_RPS,
            "queue_depth": queue_depth,
            "p95_ttft_ms": ttft,
            "p95_itl_ms": itl,
            "gpu_utilization": utilization,
            "kv_cache_utilization": kv,
            "oom_count": oom,
            "error_rate": error_rate,
        }
        for i in range(count)
    ]


def test_reconcile_actions_respect_limits_and_cooldown(tmp_path):
    """Regression: actions must not be no-ops/out-of-range, no duplicate actions during cooldown, and healthy verdicts must not coexist with risks."""
    plan_dir = tmp_path / "plan"
    plan_workflow(
        model_path=str(EXAMPLE / "model.yaml"),
        cluster_path=str(EXAMPLE / "cluster.yaml"),
        backends_path=str(EXAMPLE / "backends.yaml"),
        traffic_path=str(EXAMPLE / "traffic.jsonl"),
        profiles_path=str(EXAMPLE / "runtime_profiles.yaml"),
        slo_path=str(EXAMPLE / "slo.yaml"),
        output_dir=str(plan_dir),
    )
    plan = yaml.safe_load((plan_dir / "deployment_plan.yaml").read_text())
    slo = yaml.safe_load((EXAMPLE / "slo.yaml").read_text())["constraints"]
    plan_path = str(plan_dir / "deployment_plan.yaml")

    rng = random.Random(SEED)
    for trial in range(40):
        windows = rng.choice([1, 2, 3, 4, 6])
        ttft = rng.choice([300.0, 600.0, 900.0, 1500.0])
        itl = rng.choice([10.0, 25.0, 50.0, 120.0])
        error_rate = rng.choice([0.0, 0.01, 0.08, 0.35])
        kv = rng.choice([0.2, 0.5, 0.88, 0.93, 0.99])
        utilization = rng.choice([0.1, 0.3, 0.6, 0.95])
        oom = rng.choice([0, 0, 1, 3])
        queue_depth = rng.choice([0, 2, 10, 40])

        rows = _telemetry_rows(
            windows,
            ttft=ttft,
            itl=itl,
            error_rate=error_rate,
            kv=kv,
            utilization=utilization,
            oom=oom,
            queue_depth=queue_depth,
        )
        telemetry_path = tmp_path / f"telemetry{trial}.jsonl"
        telemetry_path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n"
        )
        out = tmp_path / f"reconcile{trial}"
        result = reconcile_workflow(
            plan_path=plan_path,
            telemetry_path=str(telemetry_path),
            output_dir=str(out),
            slo_path=str(EXAMPLE / "slo.yaml"),
        )

        for action in result.actions:
            assert action.from_value != action.to_value, f"no-op action: {action}"
            if action.action == "scale_replicas":
                target = int(action.to_value)
                assert target >= 1
                if target > int(action.from_value):
                    needed = (
                        target * plan["tensor_parallel"] * plan["pipeline_parallel"]
                    )
                    assert plan["gpu_pool_capacity"] is None or (
                        needed <= plan["gpu_pool_capacity"]
                    )
                    assert needed <= slo["maximum_gpu_count"]
            if action.action == "adjust_max_num_seqs":
                # Batch reduction must not go below the planner's floor: the
                # planner never emits smaller configs, otherwise the next plan
                # round would bump it back up, creating oscillation
                assert int(action.to_value) >= MIN_MAX_NUM_SEQS
            if action.action == "change_tp":
                assert int(action.to_value) >= 1
                assert int(action.from_value) % int(action.to_value) == 0

        report = (out / "decision_log.md").read_text()
        # Freshness of the plan input: this round's telemetry is fixed at
        # 12.5 req/s while the plan was sized for EXAMPLE traffic's peak
        # (0.5 req/s) — at a 25x gap, "No action needed / within acceptable
        # parameters" describes a much smaller load and cannot hold.
        beyond_plan = _TELEMETRY_RPS > LOAD_BEYOND_PLAN_FACTOR * plan[
            "planned_peak_rps"
        ]
        assert beyond_plan, "premise changed: telemetry rate must clearly exceed the plan's planned peak"
        benign = (
            oom == 0
            and kv <= 0.90
            and error_rate <= 0.05
            and ttft <= slo["p95_ttft_ms"]
            and itl <= slo["p95_itl_ms"]
            and not (utilization < 0.25 and windows >= 5)
            and not beyond_plan
        )
        if "within acceptable parameters" in report:
            assert benign, (
                "risk signals reported as healthy: "
                f"windows={windows} ttft={ttft} itl={itl} err={error_rate} "
                f"kv={kv} util={utilization} oom={oom} beyond_plan={beyond_plan}"
            )

        # Cooldown: re-running the same telemetry immediately must not produce
        # actions again
        replay = tmp_path / f"reconcile{trial}_replay"
        replay.mkdir()
        state = out / "reconcile_state.json"
        if state.exists():
            (replay / "reconcile_state.json").write_text(state.read_text())
        again = reconcile_workflow(
            plan_path=plan_path,
            telemetry_path=str(telemetry_path),
            output_dir=str(replay),
            slo_path=str(EXAMPLE / "slo.yaml"),
        )
        if result.actions:
            assert not again.actions, "duplicate actions produced during cooldown"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
