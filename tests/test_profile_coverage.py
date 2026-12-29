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
