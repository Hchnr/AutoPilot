"""Live-run analysis helpers for the autoscaler benchmark.

``analyze`` validates externally recorded arm results with the same metric
contract as ``simulate`` and renders the same markdown table.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from benchmark_model import POLICIES, REQUIRED_METRICS  # noqa: E402
from benchmark_simulator import aggregate_runs, render_markdown  # noqa: E402

_COUNT_METRICS = {"requests", "replica_oscillations", "scale_up_events", "scale_down_events"}
_OPTIONAL_METRICS = {"cost_per_1k_requests", "capacity_gap_seconds", "scale_up_events", "scale_down_events"}


def load_live_run(path: Path, *, raw: bytes | None = None) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_bytes() if raw is None else raw)
    except (OSError, ValueError, UnicodeError) as exc:
        raise ValueError(f"{path}: cannot read benchmark results: {exc}") from exc
    if not isinstance(payload, dict) or "metrics" not in payload or "policy" not in payload:
        raise ValueError(f"{path}: expected keys 'policy' and 'metrics'")
    policy = payload["policy"]
    if policy not in POLICIES:
        raise ValueError(f"{path}: unknown policy {policy!r}; expected one of {', '.join(POLICIES)}")
    metrics = payload["metrics"]
    if not isinstance(metrics, dict):
        raise ValueError(f"{path}: metrics must be an object")
    missing = [key for key in REQUIRED_METRICS if key not in metrics]
    if missing:
        raise ValueError(f"{path}: metrics missing keys: {', '.join(missing)}")
    for key in (*REQUIRED_METRICS, *sorted(_OPTIONAL_METRICS & metrics.keys())):
        value = metrics[key]
        if key == "time_to_capacity_s" and value is None:
            continue
        try:
            finite_number = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            finite_number = False
        if not finite_number or value < 0:
            raise ValueError(f"{path}: {key} must be a finite non-negative number")
        if key in _COUNT_METRICS and int(value) != value:
            raise ValueError(f"{path}: {key} must be a whole number")
        if key == "ttft_violation_rate" and value > 1:
            raise ValueError(f"{path}: {key} must be in [0, 1]")
    if "cost_per_1k_requests" not in metrics:
        requests = metrics["requests"]
        metrics["cost_per_1k_requests"] = (
            metrics["replica_seconds"] / requests * 1000.0 if requests else 0.0
        )
        if not math.isfinite(metrics["cost_per_1k_requests"]):
            raise ValueError(f"{path}: derived cost_per_1k_requests is not finite")
    seed = payload.setdefault("seed", 0)
    if type(seed) is not int:
        raise ValueError(f"{path}: seed must be an integer")
    return payload


def collect_live_runs(inputs: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load live results and record a hash and optional provenance for each input."""
    runs = []
    sources = []
    seen = set()
    for path in inputs:
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"{path}: cannot read benchmark results: {exc}") from exc
        run = load_live_run(path, raw=raw)
        key = (run["policy"], run["seed"])
        if key in seen:
            raise ValueError(f"{path}: duplicate result for policy {key[0]!r}, seed {key[1]}")
        seen.add(key)
        runs.append(run)
        provenance = run.get("provenance")
        if provenance is not None and not isinstance(provenance, dict):
            raise ValueError(f"{path}: provenance must be an object")
        sources.append({
            "input": str(path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "policy": run["policy"],
            "seed": run["seed"],
            "provenance": provenance,
        })
    return runs, sources


def analyze_live(inputs: list[Path]) -> str:
    runs, sources = collect_live_runs(inputs)
    return render_live(runs, sources)


def render_live(runs: list[dict[str, Any]], sources: list[dict[str, Any]]) -> str:
    rows = aggregate_runs(runs)
    schema = (
        '{"policy": "...", "metrics": {'
        + ", ".join(f'"{key}"' for key in REQUIRED_METRICS)
        + "}}"
    )
    report = render_markdown(
        rows,
        "Live-cluster results (externally measured; not reproducible from this "
        f"repository alone). Schema per arm: {schema}.",
    )
    lines = [
        "\n## Input provenance\n",
        "Input hashes identify the supplied files. User-provided provenance is not independently verified.\n",
    ]
    for source in sources:
        detail = json.dumps(source["provenance"], sort_keys=True, ensure_ascii=False)
        lines.append(
            f"- {source['policy']} seed {source['seed']}: SHA-256 "
            f"`{source['sha256']}`; provenance {detail if source['provenance'] is not None else 'not supplied'}"
        )
    return report + "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------



