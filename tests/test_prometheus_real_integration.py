"""Opt-in integration against Prometheus using synthetic loopback metrics.

Set AUTOPILOT_PROMETHEUS_BINARY to an executable Prometheus binary. This test
checks the query engine and collector against generated data, not a real vLLM,
GPU exporter, Kubernetes cluster, or production telemetry deployment.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from autopilot.cli import main

pytestmark = pytest.mark.prometheus_integration
BINARY = os.environ.get("AUTOPILOT_PROMETHEUS_BINARY")


class SyntheticExporter(BaseHTTPRequestHandler):
    """Increasing counters with fixed bucket proportions, sampled by Prometheus."""

    scrapes = 0
    first_scrape_time: float | None = None
    lock = threading.Lock()

    def do_GET(self):
        if self.path != "/metrics":
            self.send_error(404)
            return
        with self.lock:
            type(self).scrapes += 1
            n = type(self).scrapes
            if type(self).first_scrape_time is None:
                type(self).first_scrape_time = time.time()
        body = (
            "# TYPE synthetic_requests_total counter\n"
            f"synthetic_requests_total {10 * n}\n"
            "# TYPE synthetic_queue gauge\nsynthetic_queue 2\n"
            "# TYPE synthetic_gpu gauge\nsynthetic_gpu 0.4\n"
            "# TYPE synthetic_kv gauge\nsynthetic_kv 0.2\n"
            "# TYPE synthetic_oom gauge\nsynthetic_oom 0\n"
            "# TYPE synthetic_errors gauge\nsynthetic_errors 0\n"
            "# TYPE synthetic_ttft_seconds histogram\n"
            f'synthetic_ttft_seconds_bucket{{le="0.1"}} {5 * n}\n'
            f'synthetic_ttft_seconds_bucket{{le="0.2"}} {10 * n}\n'
            f'synthetic_ttft_seconds_bucket{{le="+Inf"}} {10 * n}\n'
            f"synthetic_ttft_seconds_count {10 * n}\n"
            f"synthetic_ttft_seconds_sum {1.5 * n}\n"
            "# TYPE synthetic_itl_seconds histogram\n"
            f'synthetic_itl_seconds_bucket{{le="0.01"}} {5 * n}\n'
            f'synthetic_itl_seconds_bucket{{le="0.02"}} {10 * n}\n'
            f'synthetic_itl_seconds_bucket{{le="+Inf"}} {10 * n}\n'
            f"synthetic_itl_seconds_count {10 * n}\n"
            f"synthetic_itl_seconds_sum {0.15 * n}\n"
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def _port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _metric(value: str, source: str) -> dict[str, str]:
    return {
        "value": value,
        "source_timestamp": f"timestamp({source})",
        "source_samples": f"count_over_time({source}[{{{{window}}}}])",
    }


def _histogram(source: str) -> dict[str, str]:
    return {
        "bucket_rates": f"rate({source}_bucket[{{{{window}}}}])",
        "sample_count": f"increase({source}_count[{{{{window}}}}])",
        "source_timestamp": f"timestamp({source}_count)",
        "source_samples": f"count_over_time({source}_count[{{{{window}}}}])",
    }


def _config(prometheus_port: int) -> dict:
    return {
        "url": f"http://127.0.0.1:{prometheus_port}",
        "window_seconds": 4,
        "windows": 2,
        "max_source_age_seconds": 3,
        "min_source_samples": 2,
        "min_latency_samples": 1,
        "timeout_seconds": 3,
        "queries": {
            "request_rate": _metric("rate(synthetic_requests_total[{{window}}])", "synthetic_requests_total"),
            "queue_depth": _metric("synthetic_queue", "synthetic_queue"),
            "gpu_utilization": _metric("synthetic_gpu", "synthetic_gpu"),
            "kv_cache_utilization": _metric("synthetic_kv", "synthetic_kv"),
            "oom_count": _metric("synthetic_oom", "synthetic_oom"),
            "error_rate": _metric("synthetic_errors", "synthetic_errors"),
            "p95_ttft_ms": _histogram("synthetic_ttft_seconds"),
            "p95_itl_ms": _histogram("synthetic_itl_seconds"),
        },
    }


@pytest.mark.skipif(
    not BINARY,
    reason="set AUTOPILOT_PROMETHEUS_BINARY to run the real Prometheus integration",
)
def test_prometheus_engine_with_synthetic_loopback_metrics(tmp_path: Path) -> None:
    assert BINARY
    assert Path(BINARY).is_file() and os.access(BINARY, os.X_OK), "Prometheus must be an executable file"
    SyntheticExporter.scrapes = 0
    SyntheticExporter.first_scrape_time = None
    exporter = ThreadingHTTPServer(("127.0.0.1", 0), SyntheticExporter)
    thread = threading.Thread(target=exporter.serve_forever, daemon=True)
    thread.start()
    prom_port = _port()
    config_path = tmp_path / "prometheus.yml"
    config_path.write_text(yaml.safe_dump({
        "global": {"scrape_interval": "1s", "scrape_timeout": "1s"},
        "scrape_configs": [{
            "job_name": "synthetic", "static_configs": [{
                "targets": [f"127.0.0.1:{exporter.server_port}"],
            }],
        }],
    }), encoding="utf-8")
    logfile = tmp_path / "prometheus.log"
    process = None
    try:
        with logfile.open("wb") as log:
            process = subprocess.Popen([
                BINARY,
                f"--config.file={config_path}",
                f"--storage.tsdb.path={tmp_path / 'data'}",
                f"--web.listen-address=127.0.0.1:{prom_port}",
            ], stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 40
            ready = False
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(f"Prometheus exited during startup; log: {logfile.read_text(errors='replace')[-4000:]}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{prom_port}/-/ready", timeout=1) as response:
                        ready = response.status == 200
                except (urllib.error.URLError, OSError):
                    pass
                # The oldest of two 4-second windows must contain at least two
                # real scrapes, evaluated at an already completed boundary.
                end = int(time.time()) // 4 * 4
                with SyntheticExporter.lock:
                    scrapes = SyntheticExporter.scrapes
                    first_scrape = SyntheticExporter.first_scrape_time
                if ready and scrapes >= 8 and first_scrape is not None and end - 4 >= first_scrape + 4:
                    break
                time.sleep(0.2)
            else:
                pytest.fail("Prometheus did not become ready and scrape enough windows within 40 seconds")

            cfg = _config(prom_port)
            collector_config = tmp_path / "collector.yml"
            collector_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            output = tmp_path / "telemetry.jsonl"
            result = CliRunner().invoke(main, [
                "collect-prometheus", "--config", str(collector_config),
                "--output", str(output), "--end-time", str(end),
            ])
            assert result.exit_code == 0, result.output
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            assert len(rows) == 2
            assert [int(datetime.fromisoformat(row["timestamp"]).timestamp()) for row in rows] == [end - 4, end]
            for row in rows:
                assert row["request_rate"] > 0
                assert row["queue_depth"] == 2
                assert row["gpu_utilization"] == pytest.approx(0.4)
                assert row["kv_cache_utilization"] == pytest.approx(0.2)
                assert row["p95_ttft_ms"] == pytest.approx(190, abs=1)
                assert row["p95_itl_ms"] == pytest.approx(19, abs=0.1)
            quality = json.loads((tmp_path / "telemetry.jsonl.quality.json").read_text())
            assert quality["telemetry_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
            assert len(quality["windows"]) == 2
            assert all(row["source_sample_count"]["queue_depth"] >= 2 for row in quality["windows"])

            # Real PromQL returns an empty vector for a missing input; do not
            # publish telemetry or a quality sidecar for that collection.
            cfg["queries"]["queue_depth"]["value"] = "synthetic_missing_queue"
            collector_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            missing_output = tmp_path / "missing.jsonl"
            failed = CliRunner().invoke(main, [
                "collect-prometheus", "--config", str(collector_config),
                "--output", str(missing_output), "--end-time", str(end),
            ])
            assert failed.exit_code != 0
            assert "queue_depth: expected exactly one time series" in failed.output
            assert not missing_output.exists()
            assert not (tmp_path / "missing.jsonl.quality.json").exists()
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=8)
        exporter.shutdown()
        exporter.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()
        if process is not None:
            assert process.poll() is not None
