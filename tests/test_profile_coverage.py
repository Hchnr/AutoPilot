"""Measurement coverage must distinguish observations from assumptions."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from autopilot.cli import main
from autopilot.estimator.coverage import profile_coverage_report
from autopilot.models.profile import ProfileMeasurement, ProfilesConfig, RuntimeProfile


def _profile(tp: int, measurement: ProfileMeasurement | None = None) -> RuntimeProfile:
    return RuntimeProfile(
        gpu_type="H800",
        backend="vllm",
        precision="bf16",
        tp=tp,
        measurement=measurement,
        maximum_prefill_tokens_per_second=10000,
        maximum_decode_tokens_per_second=2000,
        base_ttft_ms=100,
        base_itl_ms=20,
    )


def test_coverage_distinguishes_measured_estimated_and_unknown():
    now = datetime(2026, 12, 29, tzinfo=UTC)
    measured = ProfileMeasurement(
        source="measured", measured_at=now - timedelta(days=91),
        sample_count=100, concurrency=8, input_tokens=1000, output_tokens=200,
        pipeline_parallel=1, kv_cache_dtype="fp8", dataset_id="trace-a",
    )
    future = ProfileMeasurement(source="measured", measured_at=now + timedelta(seconds=1))
    estimated = ProfileMeasurement(source="estimated", measured_at=now)
    report = profile_coverage_report(
        ProfilesConfig(profiles=[
            _profile(1, measured), _profile(2, estimated), _profile(4), _profile(8, future)
        ]),
        now,
    )
    assert report["sources"] == {"measured": 2, "estimated": 1, "undeclared": 1}
    assert [p["freshness"] for p in report["profiles"]] == [
        "stale", "unknown", "unknown", "future"
    ]
    assert report["profiles"][0]["missing_measurement_fields"] == []
    assert "sample_count" in report["profiles"][2]["missing_measurement_fields"]
    assert "not measured error or a statistical confidence interval" in report["interpretation"]


@pytest.mark.parametrize(
    "fields",
    [
        {"source": "measured", "measured_at": "2026-12-29T00:00:00"},
        {"source": "measured", "sample_count": 0},
        {"source": "measured", "sample_count": True},
        {"source": "measured", "concurrency": -1},
        {"source": "estimated", "unknown_field": 4},
    ],
)
def test_measurement_rejects_ambiguous_invalid_values(fields):
    with pytest.raises(ValidationError):
        ProfileMeasurement.model_validate(fields)


def test_profile_coverage_cli_reads_legacy_and_annotated_profiles(tmp_path: Path):
    source = Path("examples/scenario_1_customer_service/runtime_profiles.yaml")
    data = yaml.safe_load(source.read_text())
    data["profiles"][0]["measurement"] = {
        "source": "measured", "measured_at": "2026-12-29T00:00:00Z",
        "sample_count": 15, "dataset_id": "test-run",
    }
    path = tmp_path / "profiles.yaml"
    path.write_text(yaml.safe_dump(data))
    result = CliRunner().invoke(main, ["profile-coverage", "--profiles", str(path)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["sources"]["measured"] == 1
    assert report["sources"]["undeclared"] == len(data["profiles"]) - 1
    assert report["profiles"][0]["measurement"]["dataset_id"] == "test-run"


def test_profile_validate_cli_compares_plan_with_saved_metrics(tmp_path: Path):
    plan = Path("outputs/scenario_1/plan/deployment_plan.yaml")
    data = yaml.safe_load(plan.read_text())
    data["estimated_p95_ttft_ms"] = 100.0
    data["estimated_p95_itl_ms"] = 10.0
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(data))
    (tmp_path / "metrics.json").write_text(json.dumps({
        "plan": "plan.yaml",
        "summary": {"requests": 100, "errors": 5, "p95_ttft_ms": 200, "p95_itl_ms": 5},
    }))
    (tmp_path / "cases.jsonl").write_text(json.dumps({
        "plan": "plan.yaml", "verification_metrics": "metrics.json", "dataset_id": "holdout"
    }) + "\n")
    result = CliRunner().invoke(main, [
        "profile-validate",
        "--profiles", "examples/scenario_1_customer_service/runtime_profiles.yaml",
        "--cases", str(tmp_path / "cases.jsonl"),
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["cases"][0]["ttft"]["relative_error"] == -0.5
    assert report["cases"][0]["itl"]["relative_error"] == 1.0
    assert report["cases"][0]["errors"] == 5
    assert report["aggregates"]["ttft"]["underestimated_cases"] == 1
    assert report["per_configuration"][0]["aggregates"]["ttft"]["cases"] == 1
    assert report["dataset_independence"].startswith("unverified")
    assert "not a statistical confidence interval" in report["limitations"]


def test_profile_validate_rejects_calibration_dataset_overlap(tmp_path: Path):
    source = Path("examples/scenario_1_customer_service/runtime_profiles.yaml")
    profiles = yaml.safe_load(source.read_text())
    profiles["profiles"][0]["measurement"] = {"source": "measured", "dataset_id": "training"}
    (tmp_path / "profiles.yaml").write_text(yaml.safe_dump(profiles))
    (tmp_path / "cases.jsonl").write_text(json.dumps({
        "plan": "ignored", "verification_metrics": "ignored", "dataset_id": "training"
    }) + "\n")
    result = CliRunner().invoke(main, [
        "profile-validate", "--profiles", str(tmp_path / "profiles.yaml"),
        "--cases", str(tmp_path / "cases.jsonl"),
    ])
    assert result.exit_code != 0
    assert "also declared in the profile measurements" in result.output


def test_profile_validate_reports_unavailable_metrics(tmp_path: Path):
    plan = yaml.safe_load(Path("outputs/scenario_1/plan/deployment_plan.yaml").read_text())
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    (tmp_path / "metrics.json").write_text(json.dumps({
        "summary": {"requests": 1, "errors": 0, "p95_ttft_ms": 0, "p95_itl_ms": None}
    }))
    (tmp_path / "cases.jsonl").write_text(json.dumps({
        "plan": "plan.yaml", "verification_metrics": "metrics.json", "dataset_id": "holdout"
    }) + "\n")
    result = CliRunner().invoke(main, [
        "profile-validate", "--profiles", "examples/scenario_1_customer_service/runtime_profiles.yaml",
        "--cases", str(tmp_path / "cases.jsonl"),
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["cases"][0]["ttft"]["relative_error"] is None
    assert report["cases"][0]["itl"] is None
    assert report["aggregates"]["itl"]["cases"] == 0


def test_profile_validate_rejects_unavailable_or_inconsistent_run(tmp_path: Path):
    plan = yaml.safe_load(Path("outputs/scenario_1/plan/deployment_plan.yaml").read_text())
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    (tmp_path / "metrics.json").write_text(json.dumps({
        "summary": {"requests": 2, "errors": 2, "p95_ttft_ms": 100, "p95_itl_ms": 10}
    }))
    (tmp_path / "cases.jsonl").write_text(json.dumps({
        "plan": "plan.yaml", "verification_metrics": "metrics.json", "dataset_id": "holdout"
    }) + "\n")
    result = CliRunner().invoke(main, [
        "profile-validate", "--profiles", "examples/scenario_1_customer_service/runtime_profiles.yaml",
        "--cases", str(tmp_path / "cases.jsonl"),
    ])
    assert result.exit_code != 0
    assert "must contain successful requests" in result.output
