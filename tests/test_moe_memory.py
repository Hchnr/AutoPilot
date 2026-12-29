"""MoE budgets require declared placement and scoped evidence for each rank."""

import copy
import json

import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from autopilot.cli import main
from autopilot.planner.moe_memory import MoEScenario, evaluate_moe_memory


def _scenario():
    return {
        "model": "example-moe", "model_revision": "revision-1", "backend": "example",
        "backend_version": "1.2", "precision": "bf16", "kv_dtype": "bf16",
        "tensor_parallel": 1, "pipeline_parallel": 1, "expert_parallel": 2, "rank_count": 2,
        "context_tokens": 1024, "concurrency": 8, "placement_mode": "whole_experts_per_rank",
        "expert_layers": [{"layer": 3, "expert_count": 2, "experts_per_token": 1}],
        "ranks": [
            {"rank": i, "node": f"node-{i}", "gpu": "device-0", "gpu_type": "H100",
             "gpu_memory_gib": 80, "reserve_gib": 8,
             "experts": [{"layer": 3, "expert": i}],
             "memory": {"source": "measured", "component_sources": {
                            k: "measured" for k in ("weights_gib", "kv_cache_gib",
                                                    "runtime_workspace_gib", "other_gib")},
                        "evidence": f"test://rank-{i}",
                        "measured_at": "2026-12-29T00:00:00Z", "samples": 50,
                        "tested_context_tokens": 2048, "tested_concurrency": 8,
                        "weights_gib": 40, "kv_cache_gib": 4,
                        "runtime_workspace_gib": 10, "other_gib": 0,
                        "disjoint_components": True}}
            for i in range(2)
        ],
    }


def _eval(data):
    return evaluate_moe_memory(MoEScenario.model_validate(data))


def test_complete_measured_placement_produces_only_conditional_budget_result():
    report = _eval(_scenario())
    assert report["status"] == "within_declared_budget"
    assert report["advisory_only"] is True
    assert report["per_rank"][0]["component_sum_gib"] == 54
    assert report["per_rank"][0]["remaining_gib"] == 18
    assert report["missing_or_insufficient"] == []
    assert any("not a runnable deployment plan" in x for x in report["limitations"])
    assert any("Inter-node networking" in x for x in report["limitations"])


def test_replicas_are_reported_and_overbudget_is_per_device():
    data = _scenario()
    data["ranks"][1]["experts"].append({"layer": 3, "expert": 0})
    data["ranks"][0]["memory"]["weights_gib"] = 70
    report = _eval(data)
    assert report["replicated_experts"] == [{"layer": 3, "expert": 0, "ranks": [0, 1]}]
    assert report["status"] == "over_declared_budget"
    assert report["over_budget_ranks"] == [0]


def test_unknown_when_evidence_or_placement_are_incomplete():
    data = _scenario()
    data["ranks"][1]["experts"] = []
    data["ranks"][0]["memory"]["source"] = "estimated"
    data["ranks"][0]["memory"]["tested_concurrency"] = 4
    data["ranks"][1]["memory"]["weights_gib"] = None
    report = _eval(data)
    assert report["status"] == "unknown"
    assert report["unplaced_experts"] == [{"layer": 3, "expert": 1}]
    assert report["per_rank"][1]["sum_within_declared_budget"] is None
    assert "ranks[0].memory.source=measured" in report["missing_or_insufficient"]
    assert "ranks[0].memory.tested_concurrency below requested concurrency" in report["missing_or_insufficient"]
    assert report["per_rank"][0]["memory_source"] == "estimated"


def test_shared_device_prevents_optimistic_rank_budgets():
    data = _scenario()
    data["ranks"][1]["node"] = data["ranks"][0]["node"]
    report = _eval(data)
    assert report["status"] == "unknown"
    assert "ranks[1].gpu shared with rank 0" in report["missing_or_insufficient"]


def test_mixed_component_sources_and_uncovered_context_are_unknown():
    data = _scenario()
    data["ranks"][0]["memory"]["component_sources"]["weights_gib"] = "estimated"
    data["ranks"][1]["memory"]["tested_context_tokens"] = 512
    data["ranks"][1]["memory"]["disjoint_components"] = False
    report = _eval(data)
    assert report["status"] == "unknown"
    assert "ranks[0].memory.component_sources.weights_gib=measured" in report["missing_or_insufficient"]
    assert "ranks[1].memory.tested_context_tokens below requested context" in report["missing_or_insufficient"]
    assert "ranks[1].memory.disjoint_components=true" in report["missing_or_insufficient"]


def test_empty_inputs_produce_missing_list():
    report = _eval({})
    assert report["status"] == "unknown"
    assert {"rank_count", "expert_layers", "ranks"} <= set(report["missing_or_insufficient"])


@pytest.mark.parametrize("mutation, error", [
    (lambda d: d["expert_layers"][0].update(experts_per_token=3), "exceeds expert_count"),
    (lambda d: d["ranks"][1].update(rank=0), "duplicate rank"),
    (lambda d: d["ranks"][0]["experts"].append({"layer": 3, "expert": 0}), "duplicate expert"),
    (lambda d: d["ranks"][0]["experts"].append({"layer": 4, "expert": 0}), "unknown expert"),
    (lambda d: d["ranks"][0]["memory"].update(weights_gib=float("nan")), "finite"),
    (lambda d: d["ranks"][0]["memory"].update(measured_at="2026-12-29T00:00:00"), "timezone"),
    (lambda d: d.update(placement_mode="expert_sharding"), "whole_experts_per_rank"),
    (lambda d: d.update(expert_parallel=3), "exceeds rank_count"),
    (lambda d: d["ranks"][0]["memory"].update(weights_gib=0), "greater than 0"),
])
def test_rejects_invalid_inputs(mutation, error):
    data = copy.deepcopy(_scenario())
    mutation(data)
    with pytest.raises((ValueError, ValidationError), match=error):
        _eval(data)


def test_cli_machine_readable_and_does_not_modify_scenario(tmp_path):
    path = tmp_path / "moe.yaml"
    text = yaml.safe_dump(_scenario())
    path.write_text(text)
    result = CliRunner().invoke(main, ["moe-memory-what-if", "--scenario", str(path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["status"] == "within_declared_budget"
    assert path.read_text() == text
