"""Prometheus adapter contract and CLI integration tests."""

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import pytest
import yaml
from click.testing import CliRunner

from autopilot.cli import main
from autopilot.loader import load_telemetry


class PrometheusStub(BaseHTTPRequestHandler):
    values = {
        "request_rate": 1.5,
        "queue_depth": 0,
        "gpu_utilization": 0.6,
        "kv_cache_utilization": 0.3,
        "oom_count": 0,
        "error_rate": 0,
        "ttft_buckets": 0.15,
        "itl_buckets": 0.02,
        "ttft_count": 30,
        "itl_count": 40,
    }
    overrides = {}
    requests = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"])).decode()
        args = parse_qs(body)
        query = args["query"][0]
        at = int(args["time"][0])
        self.requests.append((query, at))
        if query.startswith("timestamp_"):
            value = at - 5
        elif query.startswith("scrapes_"):
            value = 15
        elif "ttft_count" in query:
            value = self.values["ttft_count"]
        elif "itl_count" in query:
            value = self.values["itl_count"]
        elif "ttft_buckets" in query:
            value = self.values["ttft_buckets"]
        elif "itl_buckets" in query:
            value = self.values["itl_buckets"]
        else:
            value = self.values[query]
        value = self.overrides.get(query, value)
        result = [] if value is None else [{"metric": {}, "value": [at, str(value)]}]
        if value == "multi":
            result = [{"value": [at, "1"]}, {"value": [at, "2"]}]
        response = json.dumps({"status": "success", "data": {"resultType": "vector", "result": result}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, *_args):
        pass


@pytest.fixture
def prometheus():
    PrometheusStub.requests = []
    PrometheusStub.overrides = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), PrometheusStub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


def make_config(tmp_path, server):
    queries = {}
    for name in (
        "request_rate",
        "queue_depth",
        "gpu_utilization",
        "kv_cache_utilization",
        "oom_count",
        "error_rate",
    ):
        queries[name] = {
            "value": name, "source_timestamp": f"timestamp_{name}",
            "source_samples": f"scrapes_{name}[{{{{window}}}}]",
        }
    for name, short in (("p95_ttft_ms", "ttft"), ("p95_itl_ms", "itl")):
        queries[name] = {
            "bucket_rates": f"rate({short}_buckets[{{{{window}}}}])",
            "sample_count": f"sum(increase({short}_count[{{{{window}}}}]))",
            "source_timestamp": f"timestamp_{short}",
            "source_samples": f"scrapes_{short}[{{{{window}}}}]",
        }
    config = tmp_path / "prometheus.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "url": f"http://127.0.0.1:{server.server_port}",
                "windows": 2,
                "window_seconds": 300,
                "max_source_age_seconds": 30,
                "min_latency_samples": 20,
                "queries": queries,
            }
        )
    )
    return config


def test_collect_cli_generates_loadable_windows_and_quality(tmp_path, prometheus):
    config = make_config(tmp_path, prometheus)
    output = tmp_path / "telemetry.jsonl"
    end = int(time.time()) // 300 * 300
    result = CliRunner().invoke(
        main,
        ["collect-prometheus", "--config", str(config), "--output", str(output), "--end-time", str(end)],
    )
    assert result.exit_code == 0, result.output
    windows = load_telemetry(output)
    assert len(windows) == 2
    assert [w.p95_ttft_ms for w in windows] == [150, 150]
    assert [w.p95_itl_ms for w in windows] == [20, 20]
    assert [w.queue_depth for w in windows] == [0, 0]
    quality = json.loads((tmp_path / "telemetry.jsonl.quality.json").read_text())
    assert quality["telemetry_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert len(quality["query_config_sha256"]) == 64
    assert quality["end_time"] == end
    assert quality["windows"][0]["source_age_seconds"]["p95_ttft_ms"] == 5
    assert quality["windows"][0]["source_sample_count"]["p95_ttft_ms"] == 15
    assert quality["windows"][0]["latency_sample_count"]["p95_ttft_ms"] == 30
    assert ("histogram_quantile(0.95, sum by (le) (rate(ttft_buckets[300s])))", end) in PrometheusStub.requests
    assert ("histogram_quantile(0.95, sum by (le) (rate(itl_buckets[300s])))", end) in PrometheusStub.requests

    plan = Path(__file__).parent.parent / "outputs/scenario_1/plan/deployment_plan.yaml"
    run = CliRunner().invoke(main, ["reconcile", "--plan", str(plan), "--telemetry", str(output), "--output", str(tmp_path / "out")])
    assert run.exit_code == 0, run.output
    assert (tmp_path / "out" / "decision_log.md").exists()


@pytest.mark.parametrize(
    ("query", "value", "message"),
    [
        ("timestamp_request_rate", 1, "stale"),
        ("queue_depth", None, "exactly one"),
        ("gpu_utilization", "NaN", "not finite"),
        ("request_rate", "multi", "exactly one"),
        ("sum(increase(ttft_count[300s]))", 19, "below minimum"),
        ("oom_count", 0.5, "whole number"),
        ("scrapes_ttft[300s]", 1, "source scrape count"),
    ],
)
def test_bad_quality_never_publishes_telemetry(tmp_path, prometheus, query, value, message):
    config = make_config(tmp_path, prometheus)
    PrometheusStub.overrides[query] = value
    output = tmp_path / "telemetry.jsonl"
    result = CliRunner().invoke(main, ["collect-prometheus", "--config", str(config), "--output", str(output)])
    assert result.exit_code != 0
    assert message in result.output
    assert not output.exists()


def test_rejects_precomputed_histogram_quantile(tmp_path, prometheus):
    config = make_config(tmp_path, prometheus)
    document = yaml.safe_load(config.read_text())
    document["queries"]["p95_ttft_ms"]["bucket_rates"] = "histogram_quantile(0.95, x)"
    config.write_text(yaml.safe_dump(document))
    result = CliRunner().invoke(main, ["collect-prometheus", "--config", str(config), "--output", str(tmp_path / "out")])
    assert result.exit_code != 0
    assert "retain raw le buckets" in result.output


def test_collection_failure_preserves_existing_outputs(tmp_path, prometheus):
    config = make_config(tmp_path, prometheus)
    output = tmp_path / "telemetry.jsonl"
    output.write_text("existing data")
    PrometheusStub.overrides["timestamp_request_rate"] = 1
    result = CliRunner().invoke(
        main, ["collect-prometheus", "--config", str(config), "--output", str(output)]
    )
    assert result.exit_code != 0
    assert output.read_text() == "existing data"
    assert not (tmp_path / "telemetry.jsonl.quality.json").exists()


def test_no_sample_data_is_not_replaced_with_zero(tmp_path, prometheus):
    config = make_config(tmp_path, prometheus)
    PrometheusStub.overrides["sum(increase(ttft_count[300s]))"] = 0
    result = CliRunner().invoke(
        main, ["collect-prometheus", "--config", str(config), "--output", str(tmp_path / "out")]
    )
    assert result.exit_code != 0
    assert "sample count 0 below minimum" in result.output
