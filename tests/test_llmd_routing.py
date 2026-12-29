import json
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml
from click.testing import CliRunner

from autopilot.analysis.llmd import Inventory, Target, _parse_gauges, collect_llmd
from autopilot.analysis.routing import analyze_routing, load_snapshots
from autopilot.cli import main

METRICS = '''# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="m",engine="0"} 12
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="m",engine="0"} 2
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{model_name="m",engine="0"} 0.4
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="m",engine="0"} 300
'''


@pytest.fixture
def metrics_server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/metrics")
                self.end_headers()
                return
            if self.path != "/public" and self.headers.get("Authorization") != "Bearer secret":
                self.send_response(401)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(METRICS.encode())

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    thread.join()
    server.server_close()


def test_end_to_end_metrics_and_failure_disclosed(metrics_server, monkeypatch, tmp_path):
    monkeypatch.setenv("LLMD_TOKEN", "secret")
    now = datetime.now(UTC).isoformat()
    path = tmp_path / "inventory.yaml"
    path.write_text(yaml.safe_dump({"bearer_token_env": "LLMD_TOKEN", "targets": [
        {"pool": "chat", "endpoint": "a", "url": metrics_server + "/metrics", "ready": True, "readiness_observed_at": now},
        {"pool": "chat", "endpoint": "b", "url": metrics_server + "/redirect", "ready": True, "readiness_observed_at": now},
    ]}))
    output = tmp_path / "snapshots.jsonl"
    result = CliRunner().invoke(main, ["collect-llmd-routing", "--inventory", str(path), "--output", str(output)])
    assert result.exit_code == 0, result.output
    rows = load_snapshots(output)
    assert rows[0].active_requests == 12 and rows[0].queued_requests == 2
    assert rows[0].kv_utilization == 0.4 and rows[0].prefix_hits_delta is None
    assert rows[0].source_status == "ok" and rows[0].source_scraped_at is not None
    assert rows[1].source_status == "failed" and rows[1].ready is None
    analysis = CliRunner().invoke(main, ["analyze-routing", "--snapshot", str(output)])
    assert analysis.exit_code == 0, analysis.output
    pool = json.loads(analysis.output)["pools"]["chat"]
    assert pool["fresh_unknown_ready_endpoints"] == ["b"]
    assert pool["failed_source_endpoints"] == ["b"]
    assert pool["active_requests"] is None and pool["prefix_hit_rate"] is None


def test_ambiguous_series_and_mismatched_labels_are_unknown():
    assert _parse_gauges(METRICS + 'vllm:num_requests_running{model_name="m",engine="1"} 5\n') == {}
    assert _parse_gauges(METRICS.replace('vllm:num_requests_waiting{model_name="m",engine="0"}', 'vllm:num_requests_waiting{model_name="other",engine="0"}')) == {}
    assert _parse_gauges(METRICS.replace(' 0.4', ' NaN')).get("kv_utilization") is None


def test_readiness_must_be_fresh(metrics_server, monkeypatch):
    monkeypatch.setenv("LLMD_TOKEN", "secret")
    old = datetime.now(UTC) - timedelta(minutes=3)
    inventory = Inventory(bearer_token_env="LLMD_TOKEN", targets=[Target(
        pool="chat", endpoint="a", url=metrics_server + "/metrics", ready=True, readiness_observed_at=old,
    )])
    row = collect_llmd(inventory)[0]
    assert row.ready is None and row.active_requests == 12
    pool = analyze_routing([row], as_of=datetime.now(UTC))["pools"]["chat"]
    assert pool["fresh_unknown_ready_endpoints"] == ["a"]
    assert pool["active_requests"] is None


def test_inventory_rejects_unsafe_urls_and_duplicate_targets():
    with pytest.raises(ValueError):
        Target(pool="p", endpoint="a", url="http://user:pass@host/metrics")
    with pytest.raises(ValueError):
        Target(pool="p", endpoint="a", url="http://host/metrics?token=secret")
    a = Target(pool="p", endpoint="a", url="http://host/metrics")
    with pytest.raises(ValueError):
        Inventory(targets=[a, a])


def test_per_endpoint_scrape_age_blocks_fleet_aggregate():
    now = datetime.now(UTC)
    from autopilot.analysis.routing import EndpointSnapshot

    row = EndpointSnapshot(
        pool="chat", endpoint="a", ready=True, observed_at=now,
        window_start=now - timedelta(seconds=120), window_end=now,
        source_scraped_at=now - timedelta(seconds=90), source_status="ok",
        active_requests=10,
    )
    pool = analyze_routing([row], as_of=now, max_age_seconds=60)["pools"]["chat"]
    assert pool["stale_endpoints"] == ["a"]
    assert pool["active_requests"] is None


def test_readiness_is_strictly_boolean():
    from autopilot.analysis.routing import EndpointSnapshot

    now = datetime.now(UTC)
    with pytest.raises(ValueError, match="ready must be"):
        EndpointSnapshot.model_validate({
            "pool": "p", "endpoint": "e", "ready": 1,
            "observed_at": now, "window_start": now - timedelta(seconds=1),
            "window_end": now,
        })


def test_unauthenticated_scrape_is_supported(metrics_server):
    now = datetime.now(UTC)
    inventory = Inventory(targets=[Target(
        pool="chat", endpoint="a", url=metrics_server + "/public",
        ready=True, readiness_observed_at=now,
    )])
    row = collect_llmd(inventory)[0]
    assert row.source_status == "ok" and row.ready is True and row.active_requests == 12
