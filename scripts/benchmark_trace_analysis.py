"""Measure workload trace loading and analysis on an existing JSONL trace."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from autopilot.analyzer.workload import analyze_workload  # noqa: E402
from autopilot.loader import load_traffic  # noqa: E402


def benchmark(path: Path) -> dict:
    """Return elapsed time, peak RSS and trace identity for one exact analysis."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    started = time.perf_counter()
    records = load_traffic(path)
    loaded = time.perf_counter()
    summary = analyze_workload(records)
    finished = time.perf_counter()
    peak_rss = None
    if sys.platform in ("darwin", "linux"):
        import resource

        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "linux":
            peak_rss *= 1024
    return {
        "traffic_sha256": digest.hexdigest(),
        "traffic_bytes": path.stat().st_size,
        "records": len(records),
        "load_seconds": loaded - started,
        "analysis_seconds": finished - loaded,
        "peak_rss_bytes": peak_rss,
        "peak_rss_scope": "whole process high-water mark",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "workload_summary": summary.model_dump(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traffic", type=Path, help="existing traffic JSONL")
    parser.add_argument("--output", type=Path, help="write JSON metrics to this file")
    args = parser.parse_args(argv)
    try:
        result = benchmark(args.traffic)
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
