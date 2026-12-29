import json

import pytest
from click.testing import CliRunner

from autopilot.analysis.goodput import (
    RequestOutcome,
    evaluate_goodput,
    load_request_outcomes,
)
from autopilot.cli import main


def test_goodput_bounds_and_groups_include_failures_and_unknown():
    outcomes = [
        RequestOutcome(status="success", group="chat", ttft_ms=80, itl_p95_ms=10, e2e_ms=900),
        RequestOutcome(status="success", group="chat", ttft_ms=120, itl_p95_ms=10, e2e_ms=900),
        RequestOutcome(status="success", group="batch", ttft_ms=70, e2e_ms=800),
        RequestOutcome(status="timeout", group="batch"),
        RequestOutcome(status="rejected", group="batch"),
    ]
    result = evaluate_goodput(
        outcomes, ttft_limit_ms=100, itl_limit_ms=20, e2e_limit_ms=1000,
        duration_seconds=10, hourly_cost=36,
    )
    assert result["overall"]["satisfied"] == 1
    assert result["overall"]["violated"] == 3
    assert result["overall"]["inconclusive"] == 1
    assert result["overall"]["attainment_lower_bound"] == pytest.approx(0.2)
    assert result["overall"]["attainment_upper_bound"] == pytest.approx(0.4)
    assert result["groups"]["chat"]["satisfied"] == 1
    assert result["groups"]["batch"]["inconclusive"] == 1
    assert result["overall"]["goodput_requests_per_second"] == pytest.approx(0.1)
    assert result["cost_per_1000_satisfied_requests"] == pytest.approx(100)


def test_known_threshold_violation_remains_failed_with_another_missing():
    report = evaluate_goodput(
        [RequestOutcome(status="success", ttft_ms=101)],
        ttft_limit_ms=100, itl_limit_ms=10,
    )
    assert report["overall"]["violated"] == 1


@pytest.mark.parametrize("bad", [
    '{"status":"success","ttft_ms":NaN}',
    '{"status":"success","ttft_ms":-1}',
    '{"status":"invalid"}',
    '{"status":"success","unexpected":1}',
    '{bad',
])
def test_input_rejects_invalid_records_with_line_number(tmp_path, bad):
    path = tmp_path / "requests.jsonl"
    path.write_text('\n' + bad + '\n', encoding="utf-8")
    with pytest.raises(ValueError, match="requests.jsonl:2"):
        load_request_outcomes(path)


def test_cli_evaluates_request_level_and_preserves_unknown(tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text(
        json.dumps({"status": "success", "ttft_ms": 80, "itl_p95_ms": 10}) + "\n"
        + json.dumps({"status": "success", "ttft_ms": 80}) + "\n",
        encoding="utf-8",
    )
    slo = tmp_path / "slo.yaml"
    slo.write_text("objective: {}\nconstraints: {p95_ttft_ms: 100, p95_itl_ms: 20}\n")
    result = CliRunner().invoke(main, [
        "evaluate-goodput", "--requests", str(path), "--slo", str(slo),
        "--duration-seconds", "10",
    ])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    assert summary["overall"]["satisfied"] == 1
    assert summary["overall"]["inconclusive"] == 1
    assert summary["overall"]["attainment_lower_bound"] == 0.5
    assert summary["overall"]["attainment_upper_bound"] == 1.0


def test_no_nonfinite_duration_or_unpriced_duration():
    outcome = [RequestOutcome(status="timeout")]
    with pytest.raises(ValueError, match="duration"):
        evaluate_goodput(outcome, ttft_limit_ms=1, itl_limit_ms=1, duration_seconds=float("nan"))
    with pytest.raises(ValueError, match="hourly_cost"):
        evaluate_goodput(outcome, ttft_limit_ms=1, itl_limit_ms=1, hourly_cost=10)
