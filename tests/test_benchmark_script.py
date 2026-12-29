"""Tests for the offline autoscaler comparison script.

The script lives under ``scripts/`` (not an importable package), so it is
loaded by path. Tests pin determinism, shared-workload semantics, metric
definitions, policy integration with the real reconcile engine, aggregation
and the live-results JSON contract.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "autoscaler_benchmark.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("autoscaler_benchmark", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _load()


def _spec(**overrides):
    base = {
        "shape": "paper",
        "duration": 60.0,
        "qps_low": 0.4,
        "qps_high": 1.2,
        "startup_delay": 5.0,
        "max_replicas": 4,
        "slo_ttft_ms": 2000.0,
        "input_tokens_min": 64,
        "input_tokens_max": 256,
        "output_tokens": 16,
        "seed": 0,
    }
    base.update(overrides)
    return bench.TraceSpec(**base)


# ---------------------------------------------------------------------------
# Workload and capacity model
# ---------------------------------------------------------------------------


def test_policy_factories_cover_all_declared_policies() -> None:
    assert tuple(bench.POLICY_FACTORIES) == bench.POLICIES
    for name in bench.POLICIES:
        assert bench.POLICY_FACTORIES[name].name == name


def test_offered_qps_paper_shape_and_zero_after_trace() -> None:
    spec = bench.TraceSpec()
    assert bench.offered_qps(spec, -1.0) == 0.0
    assert bench.offered_qps(spec, 0.0) == 5.0
    assert bench.offered_qps(spec, 60.0) == 5.0
    assert bench.offered_qps(spec, 90.0) == pytest.approx(10.0)
    assert bench.offered_qps(spec, 120.0) == 15.0
    assert bench.offered_qps(spec, 240.0) == 15.0
    assert bench.offered_qps(spec, 270.0) == pytest.approx(10.0)
    assert bench.offered_qps(spec, 299.999) == pytest.approx(5.0, abs=0.01)
    assert bench.offered_qps(spec, 300.0) == 0.0


def test_offered_qps_slow_ramp_has_longer_ramp() -> None:
    spec = bench.TraceSpec(shape="slow-ramp", duration=1800.0)
    assert bench.offered_qps(spec, 180.0) == 5.0
    assert bench.offered_qps(spec, 630.0) == pytest.approx(10.0)
    assert bench.offered_qps(spec, 1080.0) == 15.0
    assert bench.offered_qps(spec, 1530.0) == 15.0
    with pytest.raises(ValueError, match="unknown trace shape"):
        bench.offered_qps(bench.TraceSpec(shape="nope"), 1.0)


def test_offered_qps_periodic_shape_repeats_each_cycle() -> None:
    spec = bench.TraceSpec(
        shape="periodic",
        duration=240.0,
        qps_low=1.0,
        qps_high=12.0,
        period_seconds=120.0,
    )
    for t in (0.0, 10.0, 42.0, 54.0, 90.0, 119.5):
        assert bench.offered_qps(spec, t) == pytest.approx(
            bench.offered_qps(spec, t + 120.0)
        )
    assert bench.offered_qps(spec, 0.0) == 1.0
    assert bench.offered_qps(spec, 60.0) == 12.0
    assert bench.offered_qps(spec, 240.0) == 0.0
    with pytest.raises(ValueError, match="requires period_seconds"):
        bench.offered_qps(
            bench.TraceSpec(shape="periodic", period_seconds=0.0), 1.0
        )


def test_periodic_preset_drives_opt_in_forecast_sizing() -> None:
    kwargs = {
        "shape": "periodic",
        "duration": 720.0,
        "period_seconds": 240.0,
        "qps_low": 1.0,
        "qps_high": 12.0,
        "startup_delay": 5.0,
    }
    off = bench.simulate(
        "autopilot", bench.PAPER_GPU_PROFILE, bench.TraceSpec(**kwargs)
    )
    assert not [
        action
        for action in off["autopilot_actions"]
        if action["reason"].startswith("Forecast sizing")
    ]
    on = bench.simulate(
        "autopilot",
        bench.PAPER_GPU_PROFILE,
        bench.TraceSpec(**kwargs, autopilot_forecast_period_windows=16),
    )
    forecast = [
        action
        for action in on["autopilot_actions"]
        if action["reason"].startswith("Forecast sizing")
    ]
    assert forecast
    assert all(action["action"] == "scale_replicas" for action in forecast)
    assert all(action["to"] > action["from"] for action in forecast)
    assert all(
        row["replicas"] >= 1 for row in on["autopilot_telemetry"]
    )


def test_periodic_forecast_does_not_increase_oscillations() -> None:
    kwargs = {
        "shape": "periodic",
        "duration": 720.0,
        "period_seconds": 240.0,
        "qps_low": 1.0,
        "qps_high": 12.0,
        "startup_delay": 5.0,
    }
    off = bench.simulate(
        "autopilot", bench.PAPER_GPU_PROFILE, bench.TraceSpec(**kwargs)
    )
    on = bench.simulate(
        "autopilot",
        bench.PAPER_GPU_PROFILE,
        bench.TraceSpec(**kwargs, autopilot_forecast_period_windows=16),
    )
    on_metrics = on["metrics"]
    off_metrics = off["metrics"]
    assert on_metrics["replica_oscillations"] <= off_metrics["replica_oscillations"]
    assert on_metrics["capacity_gap_seconds"] <= off_metrics["capacity_gap_seconds"]
    assert on_metrics["p95_ttft_ms"] <= off_metrics["p95_ttft_ms"]


def test_cli_forecast_period_flag_is_opt_in_and_validated(
    tmp_path: Path,
) -> None:
    out = tmp_path / "periodic"
    assert (
        bench.main(
            [
                "simulate",
                "--preset",
                "periodic-40min",
                "--seeds",
                "0",
                "--policies",
                "autopilot",
                "--duration",
                "60",
                "--startup-delay",
                "2",
                "--autopilot-forecast-period-windows",
                "40",
                "--autopilot-scale-down-damping-factor",
                "0.25",
                "--autopilot-forecast-damping-factor",
                "0.75",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    payload = json.loads((out / "results.json").read_text(encoding="utf-8"))
    trace = payload["metadata"]["trace"]
    assert trace["autopilot_forecast_period_windows"] == 40
    assert trace.get("autopilot_forecast_horizon_windows") is None
    assert trace["autopilot_scale_down_damping_factor"] == 0.25
    assert trace["autopilot_forecast_damping_factor"] == 0.75
    assert trace["period_seconds"] == 600.0
    with pytest.raises(SystemExit):
        bench.main(
            [
                "simulate",
                "--preset",
                "periodic-40min",
                "--seeds",
                "0",
                "--policies",
                "autopilot",
                "--autopilot-forecast-period-windows",
                "1",
            ]
        )
    with pytest.raises(SystemExit):
        bench.main(
            [
                "simulate",
                "--preset",
                "periodic-40min",
                "--seeds",
                "0",
                "--policies",
                "autopilot",
                "--autopilot-scale-down-damping-factor",
                "1.5",
            ]
        )
    with pytest.raises(SystemExit):
        bench.main(
            [
                "simulate",
                "--preset",
                "periodic-40min",
                "--seeds",
                "0",
                "--policies",
                "autopilot",
                "--autopilot-forecast-damping-factor",
                "-0.1",
            ]
        )


def test_required_replicas_matches_serial_work_and_clamps_to_one() -> None:
    spec = bench.TraceSpec()
    profile = bench.PAPER_GPU_PROFILE
    work = bench.request_work_seconds(profile, spec)
    assert work == pytest.approx(1024 / 15000 + 256 / 3000)
    assert bench.required_replicas(0.0, profile, spec) == 1
    assert bench.required_replicas(5.0, profile, spec) == 1
    assert bench.required_replicas(15.0, profile, spec) == 3


def test_local_m4_profile_reads_measured_values() -> None:
    profile = bench.load_local_m4_profile()
    assert profile.name == "local-m4"
    assert profile.prefill_tps == pytest.approx(3682.0)
    assert profile.decode_tps == pytest.approx(180.0, abs=2.0)
    assert profile.slots == 16


def test_metric_helpers_handle_empty_and_ordering() -> None:
    assert bench._nearest_rank_p95([]) == 0.0
    assert bench._nearest_rank_p95([float(i) for i in range(1, 101)]) == 95.0
    assert bench._weighted_p95([]) == 0.0
    assert bench._weighted_p95([(100.0, 90), (900.0, 10)]) == 900.0
    rng = random.Random(7)
    spec = _spec()
    samples = [bench._sample_input_tokens(rng, spec) for _ in range(50)]
    assert all(64 <= value <= 256 for value in samples)


# ---------------------------------------------------------------------------
# Simulation contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("policy", bench.POLICIES)
def test_every_policy_produces_finite_metrics(policy: str) -> None:
    result = bench.simulate(policy, bench.PAPER_GPU_PROFILE, _spec())
    metrics = result["metrics"]
    for key in bench.REQUIRED_METRICS:
        assert key in metrics
    assert metrics["requests"] > 0
    assert 0.0 <= metrics["ttft_violation_rate"] <= 1.0
    assert metrics["p95_ttft_ms"] >= 0.0
    assert metrics["p95_itl_ms"] >= 0.0
    assert metrics["replica_oscillations"] >= 0
    assert metrics["replica_seconds"] > 0.0
    if metrics["time_to_capacity_s"] is not None:
        assert metrics["time_to_capacity_s"] >= 0.0
    assert result["seed"] == 0


def test_simulated_service_cannot_precede_arrival(monkeypatch: pytest.MonkeyPatch) -> None:
    views = []

    class ObserveQueue:
        def __init__(self, profile, spec):
            pass

        def on_tick(self, view):
            views.append((view.t, view.waiting, view.active))
            return 1

    monkeypatch.setitem(bench.POLICY_FACTORIES, "keda", ObserveQueue)
    profile = bench.CapacityProfile("check", 25600.0, 250.0, 32, 50.0, 5.0)
    spec = bench.TraceSpec(
        duration=0.5,
        qps_low=2.0,
        qps_high=2.0,
        input_tokens_min=256,
        input_tokens_max=256,
        output_tokens=8,
        seed=9,
    )
    result = bench.simulate("keda", profile, spec)
    assert views[0] == (0.0, 0, 0)
    assert result["metrics"]["requests"] == 1
    assert result["metrics"]["p95_ttft_ms"] == pytest.approx(60.0)
    assert result["metrics"]["p95_itl_ms"] == pytest.approx(9.0)


def test_delayed_tokens_are_not_observed_before_delivery(monkeypatch: pytest.MonkeyPatch) -> None:
    import benchmark_simulator

    views = []
    arrivals = iter([1])

    class ObserveTokens:
        def __init__(self, profile, spec):
            pass

        def on_tick(self, view):
            views.append(view)
            return 1

    monkeypatch.setitem(bench.POLICY_FACTORIES, "keda", ObserveTokens)
    monkeypatch.setattr(benchmark_simulator, "_poisson", lambda *_args: next(arrivals, 0))
    profile = bench.CapacityProfile("delayed", 25600.0, 250.0, 32, 2000.0, 5.0)
    spec = bench.TraceSpec(
        duration=3.0, qps_low=2.0, qps_high=2.0,
        input_tokens_min=256, input_tokens_max=256, output_tokens=8, seed=9,
    )
    result = bench.simulate("keda", profile, spec)
    assert result["metrics"]["requests"] == 1
    assert result["metrics"]["p95_ttft_ms"] == pytest.approx(2010.0)
    observed_tokens = [view.t for view in views if view.itl_samples_this_tick]
    observed_first_tokens = [view.t for view in views if view.ttft_ms_this_tick]
    assert observed_first_tokens and observed_tokens
    assert 2.0 <= observed_first_tokens[0] <= observed_tokens[0]


def test_autopilot_closes_window_after_completed_ticks(monkeypatch: pytest.MonkeyPatch) -> None:
    import benchmark_policies

    closed_at = []
    original = benchmark_policies.AutoPilotPolicy.on_tick

    def record_closed_window(policy, view):
        windows = len(policy.telemetry)
        result = original(policy, view)
        if len(policy.telemetry) > windows:
            closed_at.append(view.t)
        return result

    monkeypatch.setattr(benchmark_policies.AutoPilotPolicy, "on_tick", record_closed_window)
    bench.simulate("autopilot", bench.PAPER_GPU_PROFILE, _spec(duration=35.0))
    assert closed_at[:2] == [15.0, 30.0]


def test_simulation_is_deterministic_per_seed() -> None:
    spec = _spec()
    first = bench.simulate("keda", bench.PAPER_GPU_PROFILE, spec)
    second = bench.simulate("keda", bench.PAPER_GPU_PROFILE, spec)
    assert first == second
    other_seed = bench.simulate(
        "keda", bench.PAPER_GPU_PROFILE, _spec(seed=1)
    )
    assert other_seed["metrics"]["requests"] != first["metrics"]["requests"]


def test_autopilot_arm_drives_real_reconcile_engine_on_configured_cadence() -> None:
    from datetime import datetime

    result = bench.simulate("autopilot", bench.PAPER_GPU_PROFILE, _spec(duration=95.0))
    telemetry = result["autopilot_telemetry"]
    assert len(telemetry) == 6  # 15s windows over 95s
    stamps = [datetime.fromisoformat(entry["timestamp"]) for entry in telemetry]
    assert all((b - a).total_seconds() == 15.0 for a, b in zip(stamps, stamps[1:], strict=False))
    assert "autopilot_actions" in result
    for action in result["autopilot_actions"]:
        assert action["action"] in {
            "scale_replicas",
            "adjust_max_num_seqs",
            "change_gpu_pool",
        }
        assert action["reason"]


def test_autopilot_arm_supports_legacy_300s_cadence_override() -> None:
    from datetime import datetime

    result = bench.simulate(
        "autopilot",
        bench.PAPER_GPU_PROFILE,
        _spec(
            duration=700.0,
            autopilot_window_seconds=300,
            autopilot_cooldown_windows=3,
        ),
    )
    telemetry = result["autopilot_telemetry"]
    assert len(telemetry) == 2  # 300s windows over 700s
    stamps = [datetime.fromisoformat(entry["timestamp"]) for entry in telemetry]
    assert (stamps[1] - stamps[0]).total_seconds() == 300.0


def test_autopilot_arm_scales_under_sustained_overload() -> None:
    # The 5->15->5 QPS slow ramp overloads one replica for many consecutive
    # 300s windows; the as-shipped engine must eventually react and record it.
    result = bench.simulate(
        "autopilot",
        bench.PAPER_GPU_PROFILE,
        bench.TraceSpec(
            shape="slow-ramp", duration=1200.0, startup_delay=10.0, max_replicas=4
        ),
    )
    assert result["metrics"]["first_scale_up_s"] is not None
    assert result["autopilot_actions"]
    first = result["autopilot_actions"][0]
    assert first["action"] == "scale_replicas"
    assert first["to"] >= 2


def test_autopilot_arm_uses_predictive_and_proportional_steps_on_burst() -> None:
    # Paper burst with the 15s cadence: the first action comes from the
    # averaged-GPU headroom branch (3-window average >=70%, confidence 0.60)
    # scaling 1->2. A mild breach triggers predictive 2->3 (confidence 0.65).
    # A later severe overload triggers the fast path for 3->4 (confidence 0.80).
    result = bench.simulate(
        "autopilot", bench.PAPER_GPU_PROFILE, bench.TraceSpec(seed=3)
    )
    actions = result["autopilot_actions"]
    scale_actions = [a for a in actions if a["action"] == "scale_replicas"]
    assert scale_actions[0]["from"] == 1
    assert scale_actions[0]["to"] == 2
    assert scale_actions[0]["confidence"] == 0.60
    assert "averaging above" in scale_actions[0]["reason"]

    predictive = [a for a in actions if a["reason"].startswith("Predictive:")]
    assert len(predictive) >= 1
    assert predictive[0]["action"] == "scale_replicas"
    assert predictive[0]["from"] == 2
    assert predictive[0]["to"] == 3
    assert predictive[0]["confidence"] == 0.65

    fast_path = [
        a
        for a in actions
        if a["action"] == "scale_replicas" and "fast-path" in a["reason"]
    ]
    assert [(a["from"], a["to"]) for a in fast_path[:1]] == [(3, 4)]
    assert all(a["confidence"] == 0.8 for a in fast_path)
    assert result["metrics"]["time_to_capacity_s"] == 26.5


def test_autopilot_arm_does_not_act_within_first_window() -> None:
    result = bench.simulate("autopilot", bench.PAPER_GPU_PROFILE, _spec(duration=120.0))
    assert result["autopilot_actions"] == []
    assert result["metrics"]["first_scale_up_s"] is None
    assert result["scale_events"] == []


def test_keda_scales_when_queue_exceeds_target() -> None:
    spec = _spec()
    profile = bench.CapacityProfile(
        "tiny", prefill_tps=200.0, decode_tps=20.0, slots=4, base_ttft_ms=10, base_itl_ms=1
    )
    result = bench.simulate("keda", profile, spec)
    assert result["metrics"]["first_scale_up_s"] is not None
    assert result["metrics"]["scale_up_events"] >= 1
    assert result["metrics"]["peak_required_replicas"] > 1


def test_startup_delay_is_reflected_in_time_to_capacity() -> None:
    slow_start = bench.simulate(
        "keda",
        bench.PAPER_GPU_PROFILE,
        bench.TraceSpec(
            duration=120.0, qps_low=15.0, qps_high=15.0, startup_delay=20.0
        ),
    )
    no_start = bench.simulate(
        "keda",
        bench.PAPER_GPU_PROFILE,
        bench.TraceSpec(
            duration=120.0, qps_low=15.0, qps_high=15.0, startup_delay=0.0
        ),
    )
    fast = no_start["metrics"]["time_to_capacity_s"]
    slow = slow_start["metrics"]["time_to_capacity_s"]
    assert fast is not None and slow is not None
    assert 15.0 <= fast <= 15.5
    assert 35.0 <= slow <= 35.5
    assert slow - fast >= 19.0


# ---------------------------------------------------------------------------
# Aggregation, rendering and live-run import
# ---------------------------------------------------------------------------


def test_aggregate_runs_means_stds_and_na_handling() -> None:
    runs = [
        {
            "policy": "keda",
            "metrics": {
                "time_to_capacity_s": 10.0,
                "ttft_violation_rate": 0.2,
                "p95_ttft_ms": 100.0,
                "p95_itl_ms": 10.0,
                "replica_oscillations": 0,
                "replica_seconds": 100.0,
                "requests": 10,
                "cost_per_1k_requests": 1000.0,
                "scale_up_events": 1,
                "scale_down_events": 0,
                "capacity_gap_seconds": 3.0,
            },
        },
        {
            "policy": "keda",
            "metrics": {
                "time_to_capacity_s": 20.0,
                "ttft_violation_rate": 0.4,
                "p95_ttft_ms": 300.0,
                "p95_itl_ms": 30.0,
                "replica_oscillations": 2,
                "replica_seconds": 300.0,
                "requests": 30,
                "cost_per_1k_requests": 3000.0,
                "scale_up_events": 3,
                "scale_down_events": 2,
                "capacity_gap_seconds": 9.0,
            },
        },
        {
            "policy": "autopilot",
            "metrics": {
                "time_to_capacity_s": None,
                "ttft_violation_rate": 0.5,
                "p95_ttft_ms": 500.0,
                "p95_itl_ms": 20.0,
                "replica_oscillations": 0,
                "replica_seconds": 200.0,
                "requests": 10,
                "cost_per_1k_requests": 2000.0,
                "scale_up_events": 0,
                "scale_down_events": 0,
                "capacity_gap_seconds": 5.0,
            },
        },
    ]
    rows = bench.aggregate_runs(runs)
    assert [row["policy"] for row in rows] == ["keda", "autopilot"]
    keda = rows[0]
    assert keda["seeds"] == 2
    assert keda["p95_ttft_ms_mean"] == pytest.approx(200.0)
    assert keda["p95_ttft_ms_std"] == pytest.approx(100.0)
    assert keda["scale_up_events_mean"] == pytest.approx(2.0)
    assert keda["scale_down_events_mean"] == pytest.approx(1.0)
    assert keda["capacity_gap_seconds_mean"] == pytest.approx(6.0)
    autopilot = rows[1]
    assert autopilot["time_to_capacity_s_mean"] is None
    assert autopilot["time_to_capacity_s_std"] == 0.0


def test_render_markdown_single_vs_multi_seed_and_none() -> None:
    row_single = bench.aggregate_runs(
        [
            {
                "policy": "keda",
                "metrics": {
                    "time_to_capacity_s": None,
                    "ttft_violation_rate": 0.25,
                    "p95_ttft_ms": 1234.0,
                    "p95_itl_ms": 20.0,
                    "replica_oscillations": 1,
                    "replica_seconds": 100.0,
                    "requests": 10,
                    "cost_per_1k_requests": 250.0,
                },
            }
        ]
    )
    text = bench.render_markdown(row_single, "# header")
    assert "| policy | time→cap (s) |" in text
    assert "| keda | n/a | 25.0% | 1234 | 20 | 1.0 | 250 |" in text
    assert " ± " not in text.split("Metrics:")[0]
    assert "Metrics: mean ± population std" in text

    row_multi = bench.aggregate_runs(
        [
            {
                "policy": "keda",
                "metrics": {
                    "time_to_capacity_s": 10.0,
                    "ttft_violation_rate": 0.2,
                    "p95_ttft_ms": 100.0,
                    "p95_itl_ms": 10.0,
                    "replica_oscillations": 0,
                    "replica_seconds": 100.0,
                    "requests": 10,
                    "cost_per_1k_requests": 100.0,
                },
            },
            {
                "policy": "keda",
                "metrics": {
                    "time_to_capacity_s": 20.0,
                    "ttft_violation_rate": 0.4,
                    "p95_ttft_ms": 300.0,
                    "p95_itl_ms": 30.0,
                    "replica_oscillations": 2,
                    "replica_seconds": 300.0,
                    "requests": 30,
                    "cost_per_1k_requests": 300.0,
                },
            },
        ]
    )
    multi = bench.render_markdown(row_multi, "# header")
    assert "15.0 ± 5.0" in multi
    assert "30.0% ± 10.0%" in multi
    assert "200 ± 100" in multi


def test_analyze_live_validates_and_renders(tmp_path: Path) -> None:
    metrics = {
        "time_to_capacity_s": 12.0,
        "ttft_violation_rate": 0.1,
        "p95_ttft_ms": 900.0,
        "p95_itl_ms": 25.0,
        "replica_oscillations": 1,
        "replica_seconds": 500.0,
        "requests": 1000,
    }
    path_a = tmp_path / "keda.json"
    path_b = tmp_path / "llm-d.json"
    path_a.write_text(
        json.dumps({"policy": "keda", "metrics": metrics}), encoding="utf-8"
    )
    path_b.write_text(
        json.dumps({"policy": "llm-d", "seed": 3, "metrics": metrics}),
        encoding="utf-8",
    )
    loaded = bench.load_live_run(path_a)
    assert loaded["seed"] == 0
    report = bench.analyze_live([path_a, path_b])
    assert "Live-cluster results" in report
    assert "Schema per arm:" in report
    assert "| keda | 12.0 | 10.0% | 900 | 25 | 1.0 | 500 |" in report
    assert "| llm-d | 12.0 | 10.0% | 900 | 25 | 1.0 | 500 |" in report


def test_load_live_run_rejects_bad_schema(tmp_path: Path) -> None:
    missing_top = tmp_path / "bad_top.json"
    missing_top.write_text(json.dumps({"policy": "keda"}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected keys 'policy' and 'metrics'"):
        bench.load_live_run(missing_top)

    missing_metric = tmp_path / "bad_metric.json"
    missing_metric.write_text(
        json.dumps({"policy": "keda", "metrics": {"requests": 1}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="metrics missing keys"):
        bench.load_live_run(missing_metric)


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"policy": "kedda"}, "unknown policy"),
        ({"metrics": []}, "metrics must be an object"),
        ({"ttft_violation_rate": -0.1}, "ttft_violation_rate"),
        ({"ttft_violation_rate": 1.1}, "ttft_violation_rate"),
        ({"p95_ttft_ms": float("inf")}, "p95_ttft_ms"),
        ({"requests": True}, "requests"),
        ({"replica_oscillations": 0.5}, "replica_oscillations"),
        ({"seed": "0"}, "seed must be an integer"),
    ],
)
def test_live_run_rejects_invalid_values(tmp_path: Path, update, message) -> None:
    metrics = {key: 0 for key in bench.REQUIRED_METRICS}
    payload = {"policy": "keda", "metrics": metrics, "seed": 0}
    for key, value in update.items():
        if key in metrics:
            metrics[key] = value
        else:
            payload[key] = value
    path = tmp_path / "run.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"run\.json: .*{message}"):
        bench.load_live_run(path)


def test_analyze_live_rejects_duplicate_seed(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    metrics = {key: 0 for key in bench.REQUIRED_METRICS}
    path.write_text(json.dumps({"policy": "keda", "metrics": metrics}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate result"):
        bench.analyze_live([path, path])


def test_recorded_trace_uses_actual_arrivals_and_token_lengths(monkeypatch):
    from benchmark_policies import _Request

    views = []

    class Observe:
        def __init__(self, profile, spec):
            pass

        def on_tick(self, view):
            views.append(view)
            return 1

    monkeypatch.setitem(bench.POLICY_FACTORIES, "keda", Observe)
    spec = bench.TraceSpec(duration=2.0, qps_low=0, qps_high=3)
    trace = [
        _Request(0.0, 10, 2),
        _Request(0.49, 20, 4),
        _Request(0.50, 30, 8),
    ]
    result = bench.simulate("keda", bench.PAPER_GPU_PROFILE, spec, replay_requests=trace)
    assert result["metrics"]["requests"] == 3
    assert views[0].arrivals == 0 and views[0].waiting == 0
    assert views[1].arrivals == 2
    assert views[1].arrivals_input_tokens == 30
    assert views[1].arrivals_output_tokens == 6
    assert views[2].arrivals == 1 and views[2].arrivals_output_tokens == 8
    assert result == bench.simulate("keda", bench.PAPER_GPU_PROFILE, spec, replay_requests=trace)


def test_cli_recorded_trace_is_content_addressed_and_reproducible(tmp_path: Path):
    import hashlib

    trace = tmp_path / "traffic.jsonl"
    body = (
        '{"timestamp_ms": 2500, "input_tokens": 30, "output_tokens": 8}\n'
        '{"timestamp_ms": 2000, "input_tokens": 10, "output_tokens": 2}\n'
        '{"timestamp_ms": 2490, "input_tokens": 20, "output_tokens": 4}\n'
    )
    trace.write_text(body, encoding="utf-8")
    out = tmp_path / "out"
    assert bench.main([
        "simulate", "--trace", str(trace), "--policies", "keda,llm-d",
        "--seeds", "7", "--out", str(out),
    ]) == 0
    result = json.loads((out / "results.json").read_text())
    metadata = result["metadata"]
    assert metadata["workload_source"]["sha256"] == hashlib.sha256(body.encode()).hexdigest()
    assert metadata["workload_source"]["requests"] == 3
    assert metadata["trace"]["duration"] == 1.5
    assert metadata["trace"]["expected_input_tokens"] == 20
    assert all(run["metrics"]["requests"] == 3 for run in metadata["runs"])
    assert "recorded trace" in (out / "report.md").read_text()
    with pytest.raises(SystemExit):
        bench.main(["simulate", "--trace", str(trace), "--seeds", "0,1"])
    with pytest.raises(SystemExit):
        bench.main(["simulate", "--trace", str(trace), "--duration", "0.5"])
    trace.write_text('{"timestamp_ms": 1, "input_tokens": 1, "output_tokens": 0}\n')
    with pytest.raises(SystemExit):
        bench.main(["simulate", "--trace", str(trace)])


def test_simulation_records_code_and_runtime_provenance() -> None:
    rows, metadata = bench.run_simulation(
        preset="paper-5min", seeds=[0], policies=["keda"],
        overrides={"duration": 1.0}, live_header=None,
    )
    assert rows and metadata["result_kind"] == "simulation"
    provenance = metadata["provenance"]
    assert len(provenance["source_sha256"]) == 64
    assert provenance["python"] and provenance["platform"] and provenance["machine"]
    assert provenance["git_commit"] is None or len(provenance["git_commit"]) == 40


def test_source_fingerprint_tracks_code_edits_and_is_order_stable(tmp_path: Path) -> None:
    from benchmark_provenance import source_fingerprint

    (tmp_path / "scripts").mkdir()
    (tmp_path / "src/autopilot").mkdir(parents=True)
    (tmp_path / "scripts/b.py").write_text("print(1)")
    (tmp_path / "src/autopilot/a.py").write_text("VALUE = 1")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    first = source_fingerprint(tmp_path)
    assert first == source_fingerprint(tmp_path)
    (tmp_path / "src/autopilot/a.py").write_text("VALUE = 2")
    assert first != source_fingerprint(tmp_path)


def test_analyze_records_exact_input_hash_and_optional_provenance(tmp_path: Path) -> None:
    import hashlib

    metrics = {key: 0 for key in bench.REQUIRED_METRICS}
    path = tmp_path / "run.json"
    body = json.dumps({
        "policy": "keda", "metrics": metrics,
        "provenance": {"hardware": "H100", "runtime": "v1", "trace": "trace-a"},
    }).encode()
    path.write_bytes(body)
    runs, sources = bench.collect_live_runs([path])
    assert runs[0]["policy"] == "keda"
    assert sources[0]["sha256"] == hashlib.sha256(body).hexdigest()
    assert sources[0]["provenance"]["hardware"] == "H100"
    assert "trace-a" in bench.analyze_live([path])
    path.write_text(json.dumps({"policy": "keda", "metrics": metrics, "provenance": "oops"}))
    with pytest.raises(ValueError, match="provenance must be an object"):
        bench.analyze_live([path])


def test_cli_simulate_and_analyze_write_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "sim"
    code = bench.main(
        [
            "simulate",
            "--preset",
            "paper-5min",
            "--seeds",
            "0",
            "--policies",
            "keda,autopilot",
            "--duration",
            "40",
            "--startup-delay",
            "2",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert (out / "report.md").exists()
    payload = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert [row["policy"] for row in payload["aggregate"]] == ["keda", "autopilot"]
    assert payload["metadata"]["trace"]["seeds"] == [0]
    assert payload["metadata"]["elapsed_s"] >= 0.0
    assert "40 s" in payload["metadata"]["description"]
    assert payload["metadata"]["trace"]["dt"] == 0.5
    assert "Autoscaler benchmark — paper-5min" in (out / "report.md").read_text()

    live_dir = tmp_path / "live"
    live_dir.mkdir()
    for policy in ("keda", "dynamo"):
        (live_dir / f"{policy}.json").write_text(
            json.dumps(
                {
                    "policy": policy,
                    "metrics": {
                        "time_to_capacity_s": 1.0,
                        "ttft_violation_rate": 0.0,
                        "p95_ttft_ms": 100.0,
                        "p95_itl_ms": 10.0,
                        "replica_oscillations": 0,
                        "replica_seconds": 10.0,
                        "requests": 10,
                    },
                }
            ),
            encoding="utf-8",
        )
    out_live = tmp_path / "live_out"
    assert (
        bench.main(
            [
                "analyze",
                "--inputs",
                str(live_dir / "keda.json"),
                str(live_dir / "dynamo.json"),
                "--out",
                str(out_live),
            ]
        )
        == 0
    )
    assert "Live-cluster results" in (out_live / "report.md").read_text()
    live_result = json.loads((out_live / "results.json").read_text())
    assert live_result["result_kind"] == "externally_measured"
    assert len(live_result["runs"]) == len(live_result["sources"]) == 2
    assert all(len(source["sha256"]) == 64 for source in live_result["sources"])
    assert "Autoscaler benchmark" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments",
    [
        ["--duration", "-1"],
        ["--duration", "inf"],
        ["--qps-low", "nan"],
        ["--startup-delay", "-1"],
        ["--max-replicas", "0"],
        ["--seeds", "0,0"],
    ],
)
def test_cli_rejects_invalid_simulation_parameters(arguments) -> None:
    with pytest.raises(SystemExit) as exc:
        bench.main(["simulate", *arguments])
    assert exc.value.code == 2


def test_cli_rejects_unknown_policy() -> None:
    with pytest.raises(SystemExit):
        bench.main(["simulate", "--policies", "not-a-policy"])
