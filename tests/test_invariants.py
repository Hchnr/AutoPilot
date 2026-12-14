"""随机（固定种子）属性测试：输出方案与闭环动作必须满足自身声明的硬约束.

逐条断言只能覆盖到写测试时想到的场景。这里用固定种子生成一组变异配置/遥测，
统一检查几条对任何输入都必须成立的性质：

- Plan：推荐与备选方案的 TTFT/ITL、单卡显存、容量余量、卡数（池容量与 GPU 预算）
  都要真的在约束内——否则「可行方案」等于让人按错误容量下单。
- Plan：方案启用的后端能力（KV dtype / TP / PP / 精度 / prefix cache / chunked
  prefill）必须都在该后端自己的声明范围内，否则产物拿去启动会直接失败。
- Reconcile：动作不得是空操作（改前改后相同）、扩容不得越过池容量与 GPU 预算、
  副本/并发/TP 不得降到非法值、冷却期内不得重复产出动作。
- Reconcile：「当前部署在可接受范围内」不得与遥测中的风险信号同时出现，也不得在
  观测负载远超 plan 规划假设时出现——那份「可接受」只对被规划的那个负载成立。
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
# 固定种子：失败时可复现到具体那一组配置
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
    """回归: 推荐/备选方案必须真的满足报告里声明的 SLO、显存与卡数上限."""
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
            # 变异后组合本身非法（整除/字段约束），与被测性质无关
            continue
        except RuntimeError as error:
            # 无解是合法结论，但必须是可解释的无解
            assert str(error).startswith("无法生成任何可行部署方案")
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

    # 变异配置里应有相当一部分能给出方案，否则断言等于没跑
    assert checked >= 10


def test_candidates_respect_backend_declared_capabilities(tmp_path):
    """回归: 推荐/备选方案不得启用后端未声明的能力.

    KV dtype / TP / PP / 精度 / prefix cache / chunked prefill 都必须在**该方案自己
    选中的后端**的声明范围内。这类越界不会在生成阶段抛异常，只会让运维把
    deployment_plan.yaml 直接喂给 vLLM/SGLang 时启动失败（例如后端不支持 fp8 KV、
    tp 不在 tp_values、pp 未实现）。
    """
    rng = random.Random(SEED + 1)
    traffic = (EXAMPLE / "traffic.jsonl").read_text()
    profiles = str(EXAMPLE / "runtime_profiles.yaml")
    checked = 0

    for index, (model, cluster, backends, slo) in enumerate(
        _mutated_configs(rng, 30)
    ):
        # 在通用变异之上再收紧能力声明，专门制造「能力边界」场景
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
            assert str(error).startswith("无法生成任何可行部署方案")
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
                    f"{plan.backend} 未声明 prefix_cache 却启用了"
                )
            if plan.enable_chunked_prefill:
                assert spec["features"]["chunked_prefill"], (
                    f"{plan.backend} 未声明 chunked_prefill 却启用了"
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
    """回归: 动作不得空转/越界，冷却期内不得重复动作，健康声明不得与风险同屏."""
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
            assert action.from_value != action.to_value, f"空操作动作: {action}"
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
                # 降批量不得低于规划器下限：规划器不会产出更小的配置，否则下一轮
                # plan 会把它抬回去，形成震荡
                assert int(action.to_value) >= MIN_MAX_NUM_SEQS
            if action.action == "change_tp":
                assert int(action.to_value) >= 1
                assert int(action.from_value) % int(action.to_value) == 0

        report = (out / "decision_log.md").read_text()
        # plan 输入的时效性：本轮 telemetry 固定 12.5 req/s，而 plan 是按 EXAMPLE
        # traffic 的峰值（0.5 req/s）选型的——25 倍差距下，「No action needed /
        # within acceptable parameters」描述的是另一个（小得多的）负载，不成立。
        beyond_plan = _TELEMETRY_RPS > LOAD_BEYOND_PLAN_FACTOR * plan[
            "planned_peak_rps"
        ]
        assert beyond_plan, "前提变了：telemetry 速率须明显超出 plan 的规划峰值"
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
                "把风险信号报成健康: "
                f"windows={windows} ttft={ttft} itl={itl} err={error_rate} "
                f"kv={kv} util={utilization} oom={oom} beyond_plan={beyond_plan}"
            )

        # 冷却期：同一遥测立刻重跑一次，不得再次产出动作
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
            assert not again.actions, "冷却期内重复产出动作"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__]))
