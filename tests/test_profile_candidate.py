"""A verify run is evidence for review, never a fabricated runtime profile."""

import hashlib
import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from autopilot.cli import main
from autopilot.estimator.profile_candidate import candidate_report
from autopilot.models.profile import ProfilesConfig

PLAN = Path("outputs/scenario_1/plan/deployment_plan.yaml")


def _metrics(tmp_path, *, context=None, summary=None):
    path = tmp_path / "verify_metrics.json"
    payload = {
        "plan": "plan.yaml",
        "summary": summary or {
            "requests": 5, "errors": 1, "wall_seconds": 2.0,
            "output_tokens": 40, "throughput_tps": 20.0,
            "p50_ttft_ms": 10.0, "p95_ttft_ms": 20.0,
            "p50_itl_ms": 2.0, "p95_itl_ms": 3.0,
        },
    }
    if context is not None:
        payload["measurement_context"] = context
    path.write_text(json.dumps(payload))
    return path


def test_extracts_new_metrics_and_marks_required_calibration_gaps(tmp_path):
    metrics = _metrics(tmp_path, context={
        "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
        "started_at": "2026-12-29T01:00:00+00:00", "concurrency": 4,
        "max_tokens_per_request": 100, "runtime_version": None,
        "ttft_sample_count": 4, "itl_sample_count": 36,
        "throughput_method": "server_reported_completion_tokens_per_wall_second",
        "itl_method": "verified_token_gaps",
    })
    result = CliRunner().invoke(main, ["profile-candidate", "--plan", str(PLAN), "--metrics", str(metrics)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["status"] == "review_required"
    assert report["importable_profile"] is False
    assert report["provenance"]["plan_association"] == "matching_sha256"
    assert report["provenance"]["runtime_version"] is None
    assert report["observed"]["successful_requests"] == 4
    assert report["observed"]["throughput_tps"] == 20
    assert report["observed"]["itl_sample_count"] == 36
    assert {x["field"] for x in report["missing_required_profile_fields"]} == {
        "maximum_prefill_tokens_per_second", "maximum_decode_tokens_per_second",
        "base_ttft_ms", "base_itl_ms",
    }
    assert {"runtime_version", "runtime_memory_overhead_gb", "input_token_counts"} <= set(report["missing_measurements"])
    with pytest.raises(ValidationError):
        ProfilesConfig.model_validate(report)


def test_legacy_and_missing_samples_stay_unknown(tmp_path):
    metrics = _metrics(tmp_path, summary={"requests": 2, "errors": 2})
    report = candidate_report(PLAN, metrics)
    assert report["provenance"]["plan_association"] == "unverified"
    assert report["observed"]["successful_requests"] == 0
    assert report["observed"]["throughput_tps"] is None
    assert report["observed"]["itl_method"] == "unverified_legacy_semantics"
    assert "itl_sample_count" in report["missing_measurements"]
    assert "p95_itl_ms" in report["missing_measurements"]


@pytest.mark.parametrize("summary, context, error", [
    ({"requests": 1, "errors": 2}, None, "errors exceed requests"),
    ({"requests": 1, "errors": 0, "p95_ttft_ms": float("nan")}, None, "finite"),
    ({"requests": 1, "errors": 0}, {"plan_sha256": "wrong"}, "SHA256"),
    ({"requests": 1, "errors": 0}, {"ttft_sample_count": 2}, "sample count"),
    ({"requests": True, "errors": 0}, None, "boolean"),
])
def test_rejects_invalid_metrics(tmp_path, summary, context, error):
    metrics = _metrics(tmp_path, context=context, summary=summary)
    result = CliRunner().invoke(main, ["profile-candidate", "--plan", str(PLAN), "--metrics", str(metrics)])
    assert result.exit_code != 0
    assert error in result.output
