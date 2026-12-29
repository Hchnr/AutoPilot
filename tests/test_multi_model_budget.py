"""Shared pool estimates remain conservative about unknown resource values."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from autopilot.cli import main
from autopilot.planner.multi_model_budget import (
    MultiModelScenario,
    estimate_multi_model_budget,
)

EXAMPLE_PLAN = Path("outputs/scenario_1/plan/deployment_plan.yaml")


def _scenario(path):
    return {
        "currency": "USD",
        "pools": [{
            "id": "h800-sxm",
            "gpu_type": "H800-80GB",
            "gpu_capacity": 8,
            "hourly_cost_per_gpu": 3.5,
            "shared_resources": {"cpu_cores": 24, "host_memory_gib": 128, "network_gbps": 10},
            "source": "measured",
            "version": "snapshot-v1",
        }],
        "services": [
            {
                "name": "model-a", "plan": str(path), "target_replicas": 1,
                "resources_per_replica": {"cpu_cores": 8, "host_memory_gib": 32, "network_gbps": 2},
                "source": "assumed", "version": "service-v1",
            },
            {
                "name": "model-b", "plan": str(path), "target_replicas": 2,
                "resources_per_replica": {"cpu_cores": 6, "host_memory_gib": 16, "network_gbps": 3},
                "source": "measured",
            },
        ],
    }


def test_sum_budget_without_assuming_memory_colocation():
    report = estimate_multi_model_budget(
        MultiModelScenario.model_validate(_scenario(EXAMPLE_PLAN)), Path(".")
    )
    pool = report["pools"][0]
    assert pool["status"] == "exceeded"
    # The fixture plan requires 4 GPUs per replica.
    assert pool["gpu"]["known_demand"] == 12
    assert pool["gpu"]["capacity"] == 8
    assert pool["shared_resources"]["cpu_cores"]["known_demand"] == 20
    assert pool["shared_resources"]["network_gbps"]["known_demand"] == 8
    assert pool["gpu_hourly_cost"] == pytest.approx(42)
    assert report["gpu_hourly_cost"]["total"] == pytest.approx(42)
    assert pool["services"][0]["plan_revision_sha256"] == hashlib.sha256(EXAMPLE_PLAN.read_bytes()).hexdigest()
    assert pool["services"][0]["memory_estimate_is_measured"] is False
    assert "models are not assumed to share GPU memory" in " ".join(report["assumptions"])
    assert "memory" not in pool["gpu"]


def test_missing_values_do_not_become_zero_and_exceedance_is_still_visible():
    scenario = _scenario(EXAMPLE_PLAN)
    scenario["services"][1]["resources_per_replica"].pop("cpu_cores")
    scenario["pools"][0]["shared_resources"]["cpu_cores"] = 7
    scenario["pools"][0].pop("hourly_cost_per_gpu")
    result = estimate_multi_model_budget(MultiModelScenario.model_validate(scenario), Path("."))
    pool = result["pools"][0]
    cpu = pool["shared_resources"]["cpu_cores"]
    assert cpu["known_demand"] == 8
    assert cpu["unknown_services"] == ["model-b"]
    assert cpu["status"] == "exceeded"
    assert result["gpu_hourly_cost"]["total"] is None
    assert result["gpu_hourly_cost"]["unknown_pools"] == ["h800-sxm"]


def test_unknown_pool_and_zero_replica_resources():
    scenario = _scenario(EXAMPLE_PLAN)
    scenario["pools"] = []
    scenario["services"][0]["target_replicas"] = 0
    scenario["services"][0]["resources_per_replica"] = {}
    result = estimate_multi_model_budget(MultiModelScenario.model_validate(scenario), Path("."))
    pool = result["pools"][0]
    assert not pool["declared"]
    assert pool["gpu"]["status"] == "unknown"
    assert pool["gpu_type_compatibility"] == "unknown"
    assert "model-a" not in pool["shared_resources"]["cpu_cores"]["unknown_services"]
    assert pool["status"] == "unknown"


def test_different_gpu_type_is_marked_incompatible():
    scenario = _scenario(EXAMPLE_PLAN)
    scenario["pools"][0]["gpu_type"] = "L40S"
    scenario["pools"][0]["gpu_capacity"] = 100
    result = estimate_multi_model_budget(MultiModelScenario.model_validate(scenario), Path("."))
    assert result["pools"][0]["gpu_type_compatibility"] == "mismatch"
    assert result["pools"][0]["status"] == "incompatible"


def test_exact_budget_is_within():
    scenario = _scenario(EXAMPLE_PLAN)
    scenario["pools"][0]["gpu_capacity"] = 12
    scenario["pools"][0]["shared_resources"]["cpu_cores"] = 20
    report = estimate_multi_model_budget(MultiModelScenario.model_validate(scenario), Path("."))
    assert report["pools"][0]["status"] == "within_budget"


def test_duplicate_services_and_bad_numbers_rejected():
    scenario = _scenario(EXAMPLE_PLAN)
    scenario["services"][1]["name"] = scenario["services"][0]["name"]
    with pytest.raises(ValidationError, match="service names must be unique"):
        MultiModelScenario.model_validate(scenario)
    scenario = _scenario(EXAMPLE_PLAN)
    scenario["services"][1]["target_replicas"] = True
    with pytest.raises(ValidationError):
        MultiModelScenario.model_validate(scenario)


def test_cli_resolves_relative_plan_paths(tmp_path):
    (tmp_path / "plan.yaml").write_bytes(EXAMPLE_PLAN.read_bytes())
    scenario = _scenario("plan.yaml")
    scenario_path = tmp_path / "scenario.yaml"
    scenario_path.write_text(yaml.safe_dump(scenario))
    result = CliRunner().invoke(main, ["multi-model-budget", "--scenario", str(scenario_path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["pools"][0]["gpu"]["known_demand"] == 12
