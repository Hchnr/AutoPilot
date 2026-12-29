"""Endpoint-snapshot quality and routing analysis contracts."""

import json
from datetime import UTC, datetime

import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from autopilot.analysis.routing import EndpointSnapshot, analyze_routing, load_snapshots
from autopilot.cli import main

AS_OF = datetime(2026, 12, 29, 12, tzinfo=UTC)


def _record(endpoint, **overrides):
    values = {
        "pool": "chat",
        "endpoint": endpoint,
        "observed_at": "2026-12-29T11:59:55Z",
        "window_start": "2026-12-29T11:55:00Z",
        "window_end": "2026-12-29T11:59:50Z",
        "ready": True,
        "active_requests": 10,
        "queued_requests": 1,
        "kv_utilization": 0.5,
        "prefix_lookups_delta": 100,
        "prefix_hits_delta": 80,
        "completed_requests_delta": 100,
        "failed_requests_delta": 4,
        "p95_ttft_ms": 300,
    }
    values.update(overrides)
    return EndpointSnapshot.model_validate(values)


def test_complete_pool_aggregates_deltas_and_discloses_load_skew():
    rows = [_record("a", active_requests=3, prefix_hits_delta=90),
            _record("b", active_requests=20, prefix_lookups_delta=300, prefix_hits_delta=150)]
    pool = analyze_routing(rows, as_of=AS_OF)["pools"]["chat"]
    assert pool["fresh_ready_endpoints"] == 2
    assert pool["prefix_hit_rate"] == {"numerator": 240, "denominator": 400, "ratio": 0.6}
    assert pool["request_failure_rate"]["ratio"] == 0.04
    assert pool["endpoint_p95_ttft_ms"] == {"min": 300, "max": 300}
    assert pool["active_requests"]["sum"] == 23
    assert [item["code"] for item in pool["recommendations"]] == ["investigate_load_skew"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"active_requests": None, "prefix_hits_delta": None},
        {"observed_at": "2026-12-29T12:00:01Z"},
        {"window_start": "2026-12-29T11:45:00Z", "window_end": "2026-12-29T11:50:00Z"},
        {"window_start": "2026-12-29T11:54:00Z"},
    ],
)
def test_incomplete_stale_future_or_misaligned_does_not_aggregate(overrides):
    pool = analyze_routing([_record("a"), _record("b", **overrides)], as_of=AS_OF)["pools"]["chat"]
    assert pool["active_requests"] is None
    assert pool["prefix_hit_rate"] is None
    assert pool["recommendations"]


def test_zero_denominator_does_not_fabricate_rate():
    rows = [_record("a", prefix_lookups_delta=0, prefix_hits_delta=0)]
    rate = analyze_routing(rows, as_of=AS_OF)["pools"]["chat"]["prefix_hit_rate"]
    assert rate == {"numerator": 0, "denominator": 0, "ratio": None}


def test_not_ready_endpoint_is_excluded_but_disclosed():
    pool = analyze_routing([_record("a"), _record("b", ready=False)], as_of=AS_OF)["pools"]["chat"]
    assert pool["fresh_ready_endpoints"] == 1
    assert pool["fresh_not_ready_endpoints"] == 1
    assert pool["active_requests"]["sum"] == 10


def test_duplicate_endpoints_and_invalid_counts_are_rejected():
    with pytest.raises(ValueError, match="duplicate endpoint"):
        analyze_routing([_record("a"), _record("a")], as_of=AS_OF)
    with pytest.raises(ValidationError, match="cannot exceed"):
        _record("a", prefix_hits_delta=101)
    with pytest.raises(ValidationError, match="timezone"):
        _record("a", observed_at="2026-12-29T11:59:55")
    with pytest.raises(ValidationError):
        _record("a", ready="yes")
    with pytest.raises(ValidationError, match="ISO 8601"):
        _record("a", observed_at=1700000000)


def test_cli_reads_endpoint_deltas_and_reports_invalid_jsonl(tmp_path):
    row = _record("a").model_dump(mode="json")
    path = tmp_path / "snapshot.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    output = tmp_path / "analysis.json"
    result = CliRunner().invoke(main, [
        "analyze-routing", "--snapshot", str(path), "--as-of", "2026-12-29T12:00:00Z",
        "--output", str(output),
    ])
    assert result.exit_code == 0, result.output
    data = json.loads(output.read_text())
    original = path.read_bytes()
    same_path = CliRunner().invoke(main, [
        "analyze-routing", "--snapshot", str(path), "--output", str(path),
    ])
    assert same_path.exit_code != 0
    assert path.read_bytes() == original
    assert data["scope"] == "read-only snapshot analysis"
    assert data["pools"]["chat"]["prefix_hit_rate"]["ratio"] == 0.8
    path.write_text('{"pool":"a","pool":"b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot.jsonl:1.*duplicate key"):
        load_snapshots(path)
