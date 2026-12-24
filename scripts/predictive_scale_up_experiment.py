#!/usr/bin/env python3
"""Real-hardware predictive scale-up experiment for local llama.cpp.

Runs a 3-window load ramp against a single-replica deployment plan and emits
300s-aligned telemetry whose `queue_depth` is sampled from llama.cpp's
/metrics (`requests_deferred`). Reconcile should then emit a *predictive*
scale-up (`scale_replicas 1 -> 2`, confidence 0.65) while every window is
still inside the latency budget -- no SLO violation anywhere.

Reproduce from the repo root (Apple M4, llama-server on PATH, GGUF model):

    autopilot plan \
      --model examples/scenario_4_local_llamacpp/model.yaml \
      --cluster examples/scenario_4_local_llamacpp/cluster.yaml \
      --backends examples/scenario_4_local_llamacpp/backends.yaml \
      --traffic examples/scenario_4_local_llamacpp/traffic.jsonl \
      --profiles examples/scenario_4_local_llamacpp/runtime_profiles.yaml \
      --slo examples/scenario_4_local_llamacpp/slo.yaml \
      --output /tmp/pred_plan/

    python scripts/predictive_scale_up_experiment.py \
      --plan /tmp/pred_plan/deployment_plan.yaml \
      --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
      --out /tmp/predictive

    autopilot reconcile \
      --plan /tmp/pred_plan/deployment_plan.yaml \
      --telemetry /tmp/predictive/telemetry.jsonl \
      --slo examples/scenario_4_local_llamacpp/predictive_slo.yaml \
      --output /tmp/predictive/reconcile/

Design notes (each one was forced by a real measurement failure):

* Prompts are unique per request: identical prompts hit llama.cpp's prefix
  cache and collapse p95 TTFT to ~90ms, hiding the load signal.
* Prompt length is ~125 tokens (plus max_tokens=32) because the plan's
  context budget (kv_sizing_context_tokens) leaves ~256 tokens per slot.
* Chunks are paced to one every 16s so the observed request rate stays below
  the plan's 2x load-beyond-plan threshold (2.86 rps for this plan); faster
  pacing sets `load_beyond_plan` and blocks the predictive branch.
* Concurrency 20/24/32 exceeds the 16 parallel slots in each stage, so
  `requests_deferred` (and therefore queue_depth) rises monotonically across
  the three windows: 1 -> 3 -> 5 in the reference run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autopilot.loader import load_deployment_plan
from autopilot.verifier.bench import (
    BenchResult,
    MetricsSample,
    RequestSample,
    run_benchmark,
    summarize,
    write_telemetry,
)
from autopilot.verifier.plan_mapper import args_for_port, map_plan
from autopilot.verifier.server import ServerHandle, ServerPool

BASE_PROMPT = (
    "The history of harbor cities is a long story of trade, weather and patience. " * 8
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", required=True, help="single-replica deployment_plan.yaml")
    parser.add_argument("--model", required=True, help="path to the GGUF model file")
    parser.add_argument("--out", default="/tmp/predictive", help="output directory")
    parser.add_argument("--base-port", type=int, default=19170)
    parser.add_argument("--window-seconds", type=float, default=300.0)
    parser.add_argument("--stages", default="20,24,32", help="concurrency per window")
    parser.add_argument("--chunk-period", type=float, default=16.0)
    parser.add_argument("--max-tokens", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stages = [int(part) for part in args.stages.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    window = args.window_seconds

    plan = load_deployment_plan(args.plan)
    mapping = map_plan(plan, model_path=Path(args.model), port=args.base_port, ngl=0)
    pool = ServerPool(
        [
            ServerHandle("llama-server", args_for_port(mapping.args, args.base_port + i))
            for i in range(plan.replicas)
        ]
    )
    samples: list[RequestSample] = []
    metrics_samples: list[MetricsSample] = []
    chunks = []
    seq = 0
    pool.start()
    try:
        pool.wait_ready()
        epoch0 = time.time()
        t0 = time.monotonic()
        for i, conc in enumerate(stages):
            window_start = t0 + i * window
            window_end = t0 + (i + 1) * window
            target = window_start + 2.0
            sleep_for = target - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            chunk_index = 0
            while True:
                next_start = window_start + 2.0 + chunk_index * args.chunk_period
                if next_start > window_end - 15.0:
                    break
                wait = next_start - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                chunk_index += 1
                shift = time.monotonic() - t0
                prompts = []
                for _ in range(conc):
                    seq += 1
                    prompts.append(f"[case {seq}] " + BASE_PROMPT)
                res = run_benchmark(
                    pool.base_urls,
                    prompt=prompts,
                    max_tokens=args.max_tokens,
                    requests=conc,
                    concurrency=conc,
                    metrics_interval=5.0,
                )
                for s in res.samples:
                    s.start_offset_s += shift
                    s.end_offset_s += shift
                    samples.append(s)
                for m in res.metrics_samples:
                    metrics_samples.append(
                        MetricsSample(
                            offset_s=m.offset_s + shift,
                            queue_depth=m.queue_depth,
                            kv_cache_usage=m.kv_cache_usage,
                            requests_processing=m.requests_processing,
                        )
                    )
                s = summarize(res)
                queue_mean = (
                    sum(m.queue_depth for m in res.metrics_samples)
                    / len(res.metrics_samples)
                    if res.metrics_samples
                    else 0.0
                )
                chunks.append(
                    {
                        "window": i,
                        "concurrency": conc,
                        "ttft_p95": s["p95_ttft_ms"],
                        "itl_p95": s["p95_itl_ms"],
                        "errors": s["errors"],
                        "queue_mean": round(queue_mean, 2),
                    }
                )
                print(
                    f"window={i} c={conc} chunk={chunk_index} "
                    f"ttft_p95={s['p95_ttft_ms']} itl_p95={s['p95_itl_ms']} "
                    f"q={queue_mean:.1f}",
                    flush=True,
                )
        wall = min(time.monotonic() - t0, window * len(stages) - 1.0)
    finally:
        pool.stop()

    result = BenchResult(
        samples=samples, wall_seconds=wall, metrics_samples=metrics_samples
    )
    written = write_telemetry(
        result,
        None,
        out / "telemetry.jsonl",
        window_seconds=window,
        start_time=epoch0,
        total_slots=plan.max_num_seqs * plan.replicas,
    )
    (out / "run_log.json").write_text(
        json.dumps(
            {
                "plan": args.plan,
                "stages": stages,
                "window_seconds": window,
                "chunk_period": args.chunk_period,
                "max_tokens": args.max_tokens,
                "windows_written": written,
                "wall_seconds": round(wall, 1),
                "samples": len(samples),
                "chunks": chunks,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"done: windows={written} samples={len(samples)} wall={wall:.0f}s")


if __name__ == "__main__":
    main()
