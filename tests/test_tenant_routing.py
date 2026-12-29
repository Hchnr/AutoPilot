import json
from datetime import UTC, datetime, timedelta

import pytest
import yaml
from click.testing import CliRunner

from autopilot.analysis.tenant_routing import (
    Observation,
    TenantRequest,
    analyze_tenants,
)
from autopilot.cli import main

START = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)


def config(**overrides):
    values = {
        "window_start": START,
        "window_end": START + timedelta(minutes=1),
        "observed_until": START + timedelta(minutes=2),
        "minimum_requests": 1,
        "tenants": [
            {"tenant": "a", "ttft_limit_ms": 100, "itl_limit_ms": 20, "attainment_target": 0.8},
            {"tenant": "b", "ttft_limit_ms": 300, "itl_limit_ms": 30, "attainment_target": 0.9},
        ],
    }
    values.update(overrides)
    return Observation.model_validate(values)


def req(request_id, tenant="a", **overrides):
    values = {
        "request_id": request_id, "tenant": tenant,
        "received_at": START + timedelta(seconds=10),
        "completed_at": START + timedelta(seconds=70),
        "status": "success", "pool": "chat", "endpoint": "pod-1",
        "ttft_ms": 90, "ttft_quality": "measured", "itl_p95_ms": 10, "itl_quality": "measured",
    }
    values.update(overrides)
    return TenantRequest.model_validate(values)


def test_unequal_slos_pool_distribution_and_jain():
    report = analyze_tenants(config(), [
        req("1"), req("2", ttft_ms=101, endpoint="pod-2"),
        req("3", tenant="b", ttft_ms=200), req("4", tenant="b", ttft_ms=250),
    ])
    a, b = report["tenants"]["a"], report["tenants"]["b"]
    assert (a["satisfied"], a["violated"], a["objective"]) == (1, 1, "not_met")
    assert b["satisfied"] == 2 and b["objective"] == "met"
    assert a["pools"] == {"chat": 2} and len(a["endpoints"]) == 2
    assert report["attainment_equality_jain_index"] == pytest.approx(0.9)


def test_unknown_itl_pending_rejection_and_absent_tenant_are_disclosed():
    report = analyze_tenants(config(), [
        req("1", itl_quality="chunk_proxy"),
        req("2", status="pending", completed_at=None, pool=None, endpoint=None),
        req("3", status="rejected", pool=None, endpoint=None),
        req("4", ttft_ms=101, itl_quality="missing"),
    ])
    a, b = report["tenants"]["a"], report["tenants"]["b"]
    assert (a["satisfied"], a["violated"], a["inconclusive"]) == (0, 2, 2)
    assert a["attainment_lower_bound"] == 0 and a["attainment_upper_bound"] == 0.5
    assert a["objective"] == "not_met" and a["pending"] == 1
    assert a["unknown_pool_requests"] == 2 and a["unknown_endpoint_requests"] == 2
    assert b["requests"] == 0 and b["objective"] == "unknown"
    assert b["attainment_lower_bound"] is None
    assert report["attainment_equality_jain_index"] is None


def test_insufficient_samples_and_all_zero_attainment_do_not_claim_fairness():
    rows = [req("1", status="timeout"), req("2", tenant="b", status="error")]
    assert analyze_tenants(config(), rows)["attainment_equality_jain_index"] is None
    report = analyze_tenants(config(minimum_requests=2), [req("1"), req("2", tenant="b")])
    assert report["attainment_equality_jain_index"] is None
    assert report["tenants"]["a"]["objective"] == "unknown"


@pytest.mark.parametrize("rows, expected", [
    ([req("1"), req("1")], "duplicate request_id"),
    ([req("1", tenant="missing")], "no SLO configured"),
    ([req("1", received_at=START + timedelta(minutes=1))], "outside the arrival window"),
    ([req("1", completed_at=START + timedelta(minutes=3))], "after observed_until"),
])
def test_invalid_scope_rejected(rows, expected):
    with pytest.raises(ValueError, match=expected):
        analyze_tenants(config(), rows)


def test_invalid_timestamps_and_routes_rejected():
    with pytest.raises(ValueError, match="timezone"):
        req("1", received_at="2026-12-29T12:00:00")
    with pytest.raises(ValueError, match="endpoint requires pool"):
        req("1", pool=None)
    with pytest.raises(ValueError, match="pending requests"):
        req("1", status="pending")
    with pytest.raises(ValueError, match="tenant names must be unique"):
        config(tenants=[config().tenants[0], config().tenants[0]])


def test_cli_jsonl_output_and_duplicate_keys(tmp_path):
    observation = tmp_path / "observation.yaml"
    observation.write_text(yaml.safe_dump(config().model_dump(mode="json")), encoding="utf-8")
    requests = tmp_path / "requests.jsonl"
    requests.write_text(req("1").model_dump_json() + "\n", encoding="utf-8")
    result = CliRunner().invoke(main, ["analyze-tenant-routing", "--observation", str(observation), "--requests", str(requests)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["tenants"]["a"]["satisfied"] == 1
    result = CliRunner().invoke(main, ["analyze-tenant-routing", "--observation", str(observation), "--requests", str(requests), "--output", str(requests)])
    assert result.exit_code != 0 and "output must differ" in result.output
    requests.write_text('{"tenant":"a","tenant":"b"}\n', encoding="utf-8")
    result = CliRunner().invoke(main, ["analyze-tenant-routing", "--observation", str(observation), "--requests", str(requests)])
    assert result.exit_code != 0 and "duplicate key" in result.output


def test_ttft_proxy_and_undeclared_quality_are_not_used():
    report = analyze_tenants(config(), [
        req("1", ttft_quality="first_content_proxy"),
        req("2", ttft_quality="missing"),
        req("3", tenant="b"),
    ])
    assert report["tenants"]["a"]["inconclusive"] == 2
    assert report["tenants"]["a"]["objective"] == "unknown"
    assert report["attainment_equality_jain_index"] is None
