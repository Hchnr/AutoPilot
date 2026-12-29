"""Full-context memory projections use the same model as candidate generation."""

import hashlib
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from autopilot.cli import main
from autopilot.loader import load_model_spec
from autopilot.orchestrator import plan_workflow

EXAMPLE = Path("examples/scenario_1_customer_service")


def _run(output=None, **kwargs):
    paths = [EXAMPLE / name for name in (
        "model.yaml", "cluster.yaml", "backends.yaml", "traffic.jsonl",
        "runtime_profiles.yaml", "slo.yaml",
    )]
    return plan_workflow(*paths, output_dir=output, **kwargs)


def test_scenarios_use_planned_overhead_and_revision(tmp_path):
    result = _run(tmp_path)
    scenarios = json.loads((tmp_path / "memory_scenarios.json").read_text())
    plan_bytes = (tmp_path / "deployment_plan.yaml").read_bytes()
    assert scenarios == result.memory_details["memory_scenarios"]
    assert scenarios["plan_revision_sha256"] == hashlib.sha256(plan_bytes).hexdigest()
    assert scenarios["typical_p99"]["estimated_memory_gib"] == pytest.approx(
        result.recommended.estimated_peak_memory_per_gpu_gb
    )
    assert scenarios["max_context"]["concurrent_sequences"] == result.recommended.max_num_seqs
    assert scenarios["max_context"]["context_tokens_per_sequence"] == load_model_spec(
        EXAMPLE / "model.yaml"
    ).max_model_len
    assert scenarios["max_context"]["estimated_memory_gib"] >= scenarios["typical_p99"]["estimated_memory_gib"]
    assert scenarios["kind"] == "modeled_estimate"
    assert "not a measured peak" in scenarios["assumptions"]
    assert "CPU offload" in scenarios["assumptions"]
    report = (tmp_path / "decision_report.md").read_text()
    assert "Full-context scenario" in report


def test_custom_concurrency_is_available_on_dry_run():
    result = _run(write_output=False, memory_scenario_max_seqs=1)
    scenarios = result.memory_details["memory_scenarios"]
    assert scenarios["max_context"]["concurrent_sequences"] == 1
    assert scenarios["plan_revision_sha256"] is None


@pytest.mark.parametrize("value", [0, -1, True, 1.5, 1000000])
def test_invalid_concurrency_does_not_write_output(tmp_path, value):
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="memory_scenario_max_seqs"):
        _run(output, memory_scenario_max_seqs=value)
    assert not output.exists()


def test_cli_exposes_full_context_scenario():
    args = ["plan"]
    for flag, filename in (
        ("--model", "model.yaml"), ("--cluster", "cluster.yaml"),
        ("--backends", "backends.yaml"), ("--traffic", "traffic.jsonl"),
        ("--profiles", "runtime_profiles.yaml"), ("--slo", "slo.yaml"),
    ):
        args += [flag, str(EXAMPLE / filename)]
    result = CliRunner().invoke(
        main, args + ["--dry-run", "--memory-scenario-max-seqs", "1"]
    )
    assert result.exit_code == 0, result.output
    assert "Full-context memory estimate:" in result.output
    assert "for 1 sequences" in result.output
    assert "modeled scenario, not a measured peak" in result.output


def test_high_full_context_reports_modeled_fit_failure(tmp_path):
    import yaml

    model = yaml.safe_load((EXAMPLE / "model.yaml").read_text())
    model["max_model_len"] = 1000000
    model_path = tmp_path / "model.yaml"
    model_path.write_text(yaml.safe_dump(model))
    result = plan_workflow(
        model_path=model_path,
        cluster_path=EXAMPLE / "cluster.yaml",
        backends_path=EXAMPLE / "backends.yaml",
        traffic_path=EXAMPLE / "traffic.jsonl",
        profiles_path=EXAMPLE / "runtime_profiles.yaml",
        slo_path=EXAMPLE / "slo.yaml",
        write_output=False,
    )
    scenarios = result.memory_details["memory_scenarios"]
    assert scenarios["typical_p99"]["estimated_fits"]
    assert not scenarios["max_context"]["estimated_fits"]
    assert scenarios["max_context"]["estimated_memory_gib"] > scenarios["gpu_memory_gib"]


def test_scenario_revision_detects_later_plan_changes(tmp_path):
    from autopilot.reconciler.executor import apply_actions

    result = _run(tmp_path / "plan")
    plan_path = tmp_path / "plan/deployment_plan.yaml"
    scenarios = json.loads((tmp_path / "plan/memory_scenarios.json").read_text())
    action_path = tmp_path / "actions.json"
    replicas = result.recommended.replicas
    action_path.write_text(json.dumps([{
        "action": "scale_replicas", "field": "replicas",
        "from_value": replicas, "to_value": replicas + 1, "reason": "test", "confidence": 1.0
    }]))
    apply_actions(plan_path, action_path, tmp_path / "apply")
    assert hashlib.sha256(plan_path.read_bytes()).hexdigest() != scenarios["plan_revision_sha256"]
