"""Live-run analysis helpers for the autoscaler benchmark.

``analyze`` validates externally recorded arm results with the same metric
contract as ``simulate`` and renders the same markdown table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from benchmark_model import REQUIRED_METRICS  # noqa: E402
from benchmark_simulator import aggregate_runs, render_markdown  # noqa: E402


def load_live_run(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "metrics" not in payload or "policy" not in payload:
        raise ValueError(f"{path}: expected keys 'policy' and 'metrics'")
    metrics = payload["metrics"]
    missing = [key for key in REQUIRED_METRICS if key not in metrics]
    if missing:
        raise ValueError(f"{path}: metrics missing keys: {', '.join(missing)}")
    if "cost_per_1k_requests" not in metrics:
        requests = metrics.get("requests") or 0
        metrics["cost_per_1k_requests"] = (
            float(metrics["replica_seconds"]) / requests * 1000.0 if requests else 0.0
        )
    payload.setdefault("seed", 0)
    return payload


def analyze_live(inputs: list[Path]) -> str:
    runs = [load_live_run(path) for path in inputs]
    rows = aggregate_runs(runs)
    schema = (
        '{"policy": "...", "metrics": {'
        + ", ".join(f'"{key}"' for key in REQUIRED_METRICS)
        + "}}"
    )
    return render_markdown(
        rows,
        "Live-cluster results (externally measured; not reproducible from this "
        f"repository alone). Schema per arm: {schema}.",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------



