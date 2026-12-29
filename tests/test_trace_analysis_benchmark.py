import json
import subprocess
import sys
from pathlib import Path


def test_trace_analysis_benchmark_runs_existing_trace():
    root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, "scripts/benchmark_trace_analysis.py",
         "examples/scenario_1_customer_service/traffic.jsonl"],
        cwd=root, text=True, capture_output=True, check=True,
    )
    metrics = json.loads(result.stdout)
    assert metrics["records"] > 0
    assert len(metrics["traffic_sha256"]) == 64
    assert metrics["load_seconds"] >= 0
    assert metrics["analysis_seconds"] >= 0
    assert metrics["workload_summary"]["total_requests"] == metrics["records"]
    assert metrics["peak_rss_bytes"] is None or metrics["peak_rss_bytes"] > 0
