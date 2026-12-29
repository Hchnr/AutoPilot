"""Advisory P/D estimates expose their inputs and queueing assumptions."""

import json
import math

import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from autopilot.cli import main
from autopilot.planner.pd_what_if import PDScenario, estimate_pd_scenario


def _scenario():
    return {
        "demand": {"request_rate_rps": 2, "source": "measured"},
        "prefill": {
            "replicas": 1, "mean_service_ms": 100,
            "hourly_cost_per_replica": 2, "source": "measured",
        },
        "decode": {
            "replicas": 1, "mean_service_ms": 200,
            "hourly_cost_per_replica": 3, "source": "assumed",
        },
        "transfer": {
            "kv_bytes_per_request": 100000000,
            "bandwidth_bytes_per_second": 1000000000,
            "fixed_latency_ms": 0,
            "parallel_transfers": 1,
            "cost_per_gb": 0.1,
            "source": "measured",
        },
        "currency": "USD",
    }


def test_mm1_queue_and_hourly_cost():
    report = estimate_pd_scenario(PDScenario.model_validate(_scenario()))
    result = report["estimates"]
    assert report["status"] == "estimated"
    assert result["stages"]["prefill"]["mean_queue_ms"] == pytest.approx(25)
    assert result["stages"]["transfer"]["mean_queue_ms"] == pytest.approx(25)
    assert result["stages"]["decode"]["mean_queue_ms"] == pytest.approx(133.333333333)
    assert result["mean_response_ms"] == pytest.approx(583.333333333)
    assert result["bottleneck_capacity_rps"] == pytest.approx(5)
    assert result["cost"]["transfer_hourly"] == pytest.approx(72)
    assert result["cost"]["total_hourly"] == pytest.approx(77)
    assert result["cost"]["cost_per_1000_requests"] == pytest.approx(77 / 7.2)
    assert report["inputs"]["decode"]["source"] == "assumed"
    assert "not a TTFT, ITL, percentile" in " ".join(report["assumptions"])


def test_overload_never_emits_mean_latency():
    values = _scenario()
    values["demand"]["request_rate_rps"] = 5
    report = estimate_pd_scenario(PDScenario.model_validate(values))
    assert report["status"] == "unstable"
    assert report["estimates"]["unstable_stages"] == ["decode"]
    assert report["estimates"]["mean_response_ms"] is None
    assert report["estimates"]["stages"]["decode"]["mean_queue_ms"] is None


def test_missing_inputs_and_cost_are_distinct():
    values = _scenario()
    del values["transfer"]["bandwidth_bytes_per_second"]
    del values["prefill"]["hourly_cost_per_replica"]
    report = estimate_pd_scenario(PDScenario.model_validate(values))
    assert report["status"] == "insufficient_data"
    assert report["missing_inputs"] == ["transfer.bandwidth_bytes_per_second"]
    assert report["missing_cost_inputs"] == ["prefill.hourly_cost_per_replica"]
    assert report["estimates"] is None


def test_zero_demand_cost_and_wait():
    values = _scenario()
    values["demand"]["request_rate_rps"] = 0
    report = estimate_pd_scenario(PDScenario.model_validate(values))
    result = report["estimates"]
    assert result["mean_response_ms"] == pytest.approx(400)
    assert result["cost"]["total_hourly"] == pytest.approx(5)
    assert result["cost"]["cost_per_1000_requests"] is None


def test_parallel_servers_use_erlang_c():
    values = _scenario()
    values["prefill"]["replicas"] = 2
    values["prefill"]["mean_service_ms"] = 500
    values["decode"]["mean_service_ms"] = 20
    report = estimate_pd_scenario(PDScenario.model_validate(values))
    # lambda=2/s, mu=2/s, c=2 => P(wait)=1/3 and Wq=1/6 s.
    assert report["estimates"]["stages"]["prefill"]["mean_queue_ms"] == pytest.approx(1000 / 6)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1, True])
def test_invalid_traffic_is_rejected(invalid):
    values = _scenario()
    values["demand"]["request_rate_rps"] = invalid
    with pytest.raises(ValidationError):
        PDScenario.model_validate(values)


def test_extreme_service_time_cannot_cause_zero_division():
    values = _scenario()
    values["prefill"]["mean_service_ms"] = 1e-320
    with pytest.raises(ValidationError):
        PDScenario.model_validate(values)


def test_command_accepts_yaml_and_emits_json(tmp_path):
    scenario = tmp_path / "pd.yaml"
    scenario.write_text(yaml.safe_dump(_scenario()))
    result = CliRunner().invoke(main, ["pd-what-if", "--scenario", str(scenario)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["status"] == "estimated"
    assert math.isfinite(report["estimates"]["mean_response_ms"])
