"""CLI entry-point tests (previously 0% covered)."""

import json
import logging
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from autopilot import __version__
from autopilot.cli import (
    _echo_unresolved_signals,
    _has_unresolved_non_error_signal,
    main,
)
from autopilot.models.slo import DEFAULT_P95_ITL_MS, DEFAULT_P95_TTFT_MS

EYAMPLES = Path(__file__).parent.parent / "examples" / "scenario_1_customer_service"
EYAMPLES_S2 = Path(__file__).parent.parent / "examples" / "scenario_2_long_generation"


def _plan_args(output: str) -> list[str]:
    return [
        "plan",
        "--model",
        str(EYAMPLES / "model.yaml"),
        "--cluster",
        str(EYAMPLES / "cluster.yaml"),
        "--backends",
        str(EYAMPLES / "backends.yaml"),
        "--traffic",
        str(EYAMPLES / "traffic.jsonl"),
        "--profiles",
        str(EYAMPLES / "runtime_profiles.yaml"),
        "--slo",
        str(EYAMPLES / "slo.yaml"),
        "--output",
        output,
    ]


class TestCli:
    """CLI command test suite."""

    def test_version(self):
        result = CliRunner().invoke(main, ["--version"])
        assert result.exit_code == 0
        assert __version__ in result.output

    def test_help_lists_commands(self):
        result = CliRunner().invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "plan" in result.output
        assert "reconcile" in result.output

    def test_plan_writes_outputs(self, tmp_path):
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        assert (out / "deployment_plan.yaml").exists()
        assert "Recommended plan" in result.output

    def test_plan_dry_run_writes_nothing(self, tmp_path):
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)) + ["--dry-run"])
        assert result.exit_code == 0, result.output
        assert not out.exists()
        assert "dry-run" in result.output

    def test_plan_dry_run_without_output_option(self):
        """Regression: `--dry-run` writes nothing to disk, so it must not force `--output`.

        Previously dry-run also required an output directory, contradicting the
        README ("only prints the Recommended plan, writes no files"): users had to
        invent a path first and then wonder whether it got created/overwritten.
        """
        args = _plan_args("")
        del args[args.index("--output") : args.index("--output") + 2]
        result = CliRunner().invoke(main, args + ["--dry-run"])
        assert result.exit_code == 0, result.output
        assert "Recommended plan" in result.output
        assert "dry-run: no files written" in result.output
        assert "output directory" not in result.output

    def test_plan_without_output_option_points_at_dry_run(self):
        """Control: when artifacts really need to be written, a missing `--output` must give an actionable error, not a traceback."""
        args = _plan_args("")
        del args[args.index("--output") : args.index("--output") + 2]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 2
        assert "Missing --output" in result.output
        assert "--dry-run" in result.output
        # the error happens before loading/computation, so it must not compute first and fail afterwards
        assert "Recommended plan:" not in result.output

    def test_plan_warns_on_constraints_left_to_builtin_defaults(self, tmp_path):
        """Regression: constraints missing from slo.yaml silently filter candidates by
        built-in defaults; the terminal must call them out.

        The example slo.yaml has all six entries, so nobody noticed before: an SLO
        file that only sets ``p95_ttft_ms`` filters the other four items (ITL/quality/
        headroom/GPU count) by 45ms, 0.99, 20% and 16 cards, while the terminal and
        report present those numbers as if the user had declared them.
        """
        slo = tmp_path / "slo.yaml"
        slo.write_text(
            "objective:\n"
            "  primary: minimize_hourly_cost\n"
            "constraints:\n"
            "  p95_ttft_ms: 800\n",
            encoding="utf-8",
        )
        out = tmp_path / "plan"
        args = _plan_args(str(out))
        args[args.index("--slo") + 1] = str(slo)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "slo.yaml does not declare" in result.output
        assert f"P95 ITL {DEFAULT_P95_ITL_MS:g}ms" in result.output
        assert "max GPU count" in result.output
        # the declared TTFT must not appear in the "not declared" list
        warn_line = result.output.split("slo.yaml does not declare", 1)[1].split("\n", 1)[0]
        assert "P95 TTFT" not in warn_line
        report = (out / "decision_report.md").read_text(encoding="utf-8")
        assert "Assumed from built-in defaults" in report

    def test_plan_warns_when_rps_basis_is_assumed(self, tmp_path):
        """Regression: when observation span is under 1 second, the terminal must also
        state that the rate is assumed.

        When all records share one timestamp the rate can only be assumed as
        "record count / 1 second": 3 same-instant requests = 3 req/s. That assumption
        previously went only into decision_report.md; the terminal summary showed
        just score and confidence, reading as if the recommended config had been
        computed from measured throughput — while replica count and capacity may
        both be inflated by it.
        """
        records = "\n".join(
            '{"timestamp_ms": 1735732800000, "input_tokens": 600,'
            ' "output_tokens": 200}'
            for _ in range(3)
        )
        traffic = tmp_path / "traffic.jsonl"
        traffic.write_text(records + "\n", encoding="utf-8")
        out = tmp_path / "plan"
        args = _plan_args(str(out))
        args[args.index("--traffic") + 1] = str(traffic)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "observation span is under 1 second" in result.output
        assert "record count / 1 second" in result.output
        assert "not a measured value" in result.output

    def test_plan_no_rps_assumption_warning_for_measured_span(self, tmp_path):
        """Control: with a sufficient span (the example trace) the assumed-rate notice must not appear."""
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        assert "observation span is under 1 second" not in result.output

    def test_plan_reports_memory_headroom_is_not_worst_case(self, tmp_path):
        """Regression: the terminal must print the memory headroom and state that it is not a worst-case upper bound.

        Headroom is estimated using the P99 of per-request totals. In the example
        scenario 5357 tokens/sequence vs max_model_len 32768, requests near the window use 6.12x
        the assumed KV per sequence, and a few concurrent long-context requests can exhaust
        the headroom and OOM. The terminal previously printed neither headroom nor this caveat,
        """
        result = CliRunner().invoke(main, _plan_args(str(tmp_path / "plan")))
        assert result.exit_code == 0, result.output
        assert "Memory headroom 77.91% is not a worst-case upper bound" in result.output
        assert "5357 tokens/sequence" in result.output
        assert "6.12x the assumed" in result.output
        assert "OOM" in result.output

    def test_plan_worst_case_kv_ratio_just_above_one_keeps_precision(self, tmp_path):
        """Regression: when the KV amplification ratio is slightly above 1 it must not
        print "1.0x the assumed".

        When max_model_len is only 4% above the KV estimation context (P99 total
        context = 5000), the ratio is 1.04; ``:.1f`` would print "about 1.0x the
        assumed" — the warning says the headroom is not a worst-case upper bound
        while the number equals the assumption, self-contradictory.
        """
        model_path = tmp_path / "model.yaml"
        model_path.write_text(
            (EYAMPLES / "model.yaml")
            .read_text(encoding="utf-8")
            .replace("max_model_len: 32768", "max_model_len: 5200"),
            encoding="utf-8",
        )
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(
            (EYAMPLES / "slo.yaml")
            .read_text(encoding="utf-8")
            .replace("p95_ttft_ms: 800", "p95_ttft_ms: 5000"),
            encoding="utf-8",
        )
        traffic = tmp_path / "traffic.jsonl"
        traffic.write_text(
            "\n".join(
                json.dumps(
                    {
                        "timestamp_ms": 1735732800000 + i * 800,
                        "input_tokens": 3000,
                        "output_tokens": 2000,
                    }
                )
                for i in range(30)
            )
            + "\n",
            encoding="utf-8",
        )
        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--model") + 1] = str(model_path)
        args[args.index("--slo") + 1] = str(slo_path)
        args[args.index("--traffic") + 1] = str(traffic)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "is not a worst-case upper bound" in result.output
        assert "1.04x the assumed" in result.output
        assert "1.0x the assumed" not in result.output

    def test_plan_no_worst_case_note_when_sized_at_full_window(self, tmp_path):
        """Control: when the context is already capped by max_model_len, it must not still claim "is not a worst-case upper bound"."""
        model_text = (EYAMPLES / "model.yaml").read_text(encoding="utf-8")
        model_path = tmp_path / "model.yaml"
        model_path.write_text(
            model_text.replace("max_model_len: 32768", "max_model_len: 4096"),
            encoding="utf-8",
        )
        slo_text = (EYAMPLES / "slo.yaml").read_text(encoding="utf-8")
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(
            slo_text.replace("p95_ttft_ms: 800", "p95_ttft_ms: 5000"),
            encoding="utf-8",
        )
        traffic = tmp_path / "traffic.jsonl"
        traffic.write_text(
            "\n".join(
                json.dumps(
                    {
                        "timestamp_ms": 1735732800000 + i * 800,
                        "input_tokens": 3000,
                        "output_tokens": 2000,
                    }
                )
                for i in range(30)
            )
            + "\n",
            encoding="utf-8",
        )
        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--model") + 1] = str(model_path)
        args[args.index("--slo") + 1] = str(slo_path)
        args[args.index("--traffic") + 1] = str(traffic)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "is not a worst-case upper bound" not in result.output

    def test_plan_excludes_fp8_on_sm80_gpu(self, tmp_path):
        """Regression: backends.yaml's "fp8 requires gpu_arch >= sm_89" must actually take
        effect.

        constraints is free text and was previously never parsed: fp8 weights /
        fp8 KV could still be recommended on A100 (sm_80), but vLLM has no fp8 kernel
        on sm_80, so the plan fails at engine initialization. Here a 55B model
        (bf16 does not fit in 80GB, fp8 does) forces fp8 to be the only way out.
        """
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(
            "gpu_pools:\n"
            "  - id: a100-sxm\n"
            "    gpu_type: A100-80GB\n"
            "    count: 4\n"
            "    memory_gb: 80\n"
            "    topology: nvlink\n"
            "    hourly_cost_per_gpu: 2.0\n",
            encoding="utf-8",
        )
        model_path = tmp_path / "model.yaml"
        model_path.write_text(
            (EYAMPLES / "model.yaml")
            .read_text(encoding="utf-8")
            .replace('parameter_count: "32B"', 'parameter_count: "55B"'),
            encoding="utf-8",
        )
        backends_path = tmp_path / "backends.yaml"
        backends_text = (EYAMPLES / "backends.yaml").read_text(encoding="utf-8")
        backends_path.write_text(
            backends_text.replace("tp_values: [1, 2, 4, 8]", "tp_values: [1]").replace(
                "pp_values: [1, 2]", "pp_values: [1]"
            ),
            encoding="utf-8",
        )
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(
            (EYAMPLES / "slo.yaml").read_text(encoding="utf-8").replace(
                "p95_ttft_ms: 800", "p95_ttft_ms: 4000"
            ),
            encoding="utf-8",
        )
        args = _plan_args(str(tmp_path / "plan"))
        for flag, value in (
            ("--model", model_path),
            ("--cluster", cluster_path),
            ("--backends", backends_path),
            ("--slo", slo_path),
        ):
            args[args.index(flag) + 1] = str(value)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0, result.output
        assert "requiring fp8 but with GPU architecture below sm_89" in result.output

    def test_plan_allows_fp8_on_hopper_gpu(self, tmp_path):
        """Control: the same 55B model on H800 (sm_90) must still be plannable with fp8."""
        model_path = tmp_path / "model.yaml"
        model_path.write_text(
            (EYAMPLES / "model.yaml")
            .read_text(encoding="utf-8")
            .replace('parameter_count: "32B"', 'parameter_count: "55B"'),
            encoding="utf-8",
        )
        backends_path = tmp_path / "backends.yaml"
        backends_text = (EYAMPLES / "backends.yaml").read_text(encoding="utf-8")
        backends_path.write_text(
            backends_text.replace("tp_values: [1, 2, 4, 8]", "tp_values: [1]").replace(
                "pp_values: [1, 2]", "pp_values: [1]"
            ),
            encoding="utf-8",
        )
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(
            (EYAMPLES / "slo.yaml").read_text(encoding="utf-8").replace(
                "p95_ttft_ms: 800", "p95_ttft_ms: 4000"
            ),
            encoding="utf-8",
        )
        args = _plan_args(str(tmp_path / "plan"))
        for flag, value in (
            ("--model", model_path),
            ("--backends", backends_path),
            ("--slo", slo_path),
        ):
            args[args.index(flag) + 1] = str(value)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "precision=fp8" in result.output

    def test_plan_warns_when_gpu_arch_is_unknown(self, tmp_path, caplog):
        """When the model is not in the catalog the tool must not decide for the user; warn once for fp8 weights and once for fp8 KV."""
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(
            "gpu_pools:\n"
            "  - id: mi300x\n"
            "    gpu_type: MI300Y-192GB\n"
            "    count: 4\n"
            "    memory_gb: 192\n"
            "    topology: nvlink\n"
            "    hourly_cost_per_gpu: 2.0\n",
            encoding="utf-8",
        )
        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--cluster") + 1] = str(cluster_path)
        with caplog.at_level(logging.WARNING):
            result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        warnings = [r for r in caplog.records if "was not verified" in r.getMessage()]
        assert len(warnings) == 2, [r.getMessage() for r in caplog.records]
        messages = [r.getMessage() for r in warnings]
        assert any("fp8 weight precision" in m for m in messages)
        assert any("fp8 KV cache" in m for m in messages)

    def test_plan_flags_unmeasured_pipeline_parallel(self, tmp_path):
        """The terminal warns that an exact profile lookup is independent of PP."""
        cluster_text = (EYAMPLES / "cluster.yaml").read_text(encoding="utf-8")
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(
            cluster_text.replace("hourly_cost_per_gpu: 3.5", "hourly_cost_per_gpu: 0.0")
            .replace("hourly_cost_per_gpu: 1.5", "hourly_cost_per_gpu: 0.0"),
            encoding="utf-8",
        )
        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--cluster") + 1] = str(cluster_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "PP=2" in result.output
        assert "PP=2 has no separate calibration lookup" in result.output
        assert "Profile keys cover GPU, backend, precision and TP" in result.output
        assert "50% efficiency loss" in result.output

    def test_plan_no_pp_note_when_pipeline_is_one(self, tmp_path):
        """PP=1 has no overhead from pipeline bubbles."""
        result = CliRunner().invoke(main, _plan_args(str(tmp_path / "plan")))
        assert result.exit_code == 0, result.output
        assert "no separate calibration lookup" not in result.output

    def test_plan_warns_when_gpu_price_is_zero(self, tmp_path):
        """Regression: when the unit price is 0 the terminal must state that cost is
        "'no price'" rather than "free".

        hourly_cost_per_gpu = 0 (on-prem / not yet quoted) makes minimize_hourly_cost
        degenerate into the same constant across all candidates: ranking is actually
        decided by latency / throughput / quality alone. In practice, zeroing the unit
        price of both scenario_1 pools flipped the Recommended plan from TP=4 PP=1
        (score=0.840) to PP=2 (0.895), while the terminal and report only wrote
        "$0.00 / hour, $0 per month".
        """
        cluster_text = (EYAMPLES / "cluster.yaml").read_text(encoding="utf-8")
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(
            cluster_text.replace("hourly_cost_per_gpu: 3.5", "hourly_cost_per_gpu: 0.0")
            .replace("hourly_cost_per_gpu: 1.5", "hourly_cost_per_gpu: 0.0"),
            encoding="utf-8",
        )
        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--cluster") + 1] = str(cluster_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "all GPU pools in cluster.yaml have hourly_cost_per_gpu = 0" in result.output
        assert "mean 'no price', not 'free'" in result.output
        report = (tmp_path / "plan" / "decision_report.md").read_text(encoding="utf-8")
        assert "Cost is unknown, not free" in report

    def test_plan_no_price_warning_when_price_measured(self, tmp_path):
        """Control: with a real unit price the "'no price'" warning must not appear."""
        result = CliRunner().invoke(main, _plan_args(str(tmp_path / "plan")))
        assert result.exit_code == 0, result.output
        assert "'no price'" not in result.output
        report = (tmp_path / "plan" / "decision_report.md").read_text(encoding="utf-8")
        assert "Cost is unknown, not free" not in report

    def test_plan_warns_when_memory_gb_contradicts_gpu_type(self, tmp_path):
        """Regression: when the VRAM implied by the model name contradicts memory_gb, both terminal and report must call it out.

        VRAM feasibility, the max_num_seqs upper bound and memory headroom are all computed from
        memory_gb, while throughput/latency profiles are looked up by gpu_type. Duplicating a pool and
        changing only the model name (L40S-48GB keeping H800's memory_gb: 80) makes the "fits in 80GB"
        plan land on a 48GB card and OOM at startup, with no artifact mentioning the contradiction.
        """
        cluster_text = (EYAMPLES / "cluster.yaml").read_text(encoding="utf-8")
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(
            cluster_text.replace("memory_gb: 80", "memory_gb: 120").replace(
                "memory_gb: 48", "memory_gb: 80"
            ),
            encoding="utf-8",
        )
        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--cluster") + 1] = str(cluster_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "h800-sxm's memory_gb=120 disagrees with the 80GB implied by its model name H800-80GB" in result.output
        assert "l40s-pcie's memory_gb=80 disagrees with the 48GB implied by its model name L40S-48GB" in result.output
        report = (tmp_path / "plan" / "decision_report.md").read_text(encoding="utf-8")
        assert "disagrees with the GPU model name" in report

    def test_plan_no_memory_warning_when_memory_matches_type(self, tmp_path):
        """Control: when memory_gb matches the model name, the "inconsistent" warning must not appear."""
        result = CliRunner().invoke(main, _plan_args(str(tmp_path / "plan")))
        assert result.exit_code == 0, result.output
        assert "implied by its model name" not in result.output
        report = (tmp_path / "plan" / "decision_report.md").read_text(encoding="utf-8")
        assert "disagrees with the GPU model name" not in report

    def _scenario_plan_args(self, example_dir, output):
        return [
            "plan",
            "--model",
            str(example_dir / "model.yaml"),
            "--cluster",
            str(example_dir / "cluster.yaml"),
            "--backends",
            str(example_dir / "backends.yaml"),
            "--traffic",
            str(example_dir / "traffic.jsonl"),
            "--profiles",
            str(example_dir / "runtime_profiles.yaml"),
            "--slo",
            str(example_dir / "slo.yaml"),
            "--output",
            output,
        ]

    def test_plan_recommends_servable_config_for_long_window_models(self, tmp_path):
        """Regression: the Recommended plan itself must satisfy the hard constraint
        "vLLM can start".

        scenario_2 is a long-generation, short-input scenario: the chunked-prefill
        heuristic (is input P90 > 2048) judged it did not need chunking, so it recommended
        max_num_batched_tokens=6104 with max_model_len=32768 and chunked prefill off —
        a combination vLLM outright refuses to start, and the tool ended up telling
        readers to fix the config themselves. Generation now guarantees: if the budget
        cannot hold the model window, chunked prefill is turned on, and the Recommended
        plan is always startable.
        """
        result = CliRunner().invoke(
            main, self._scenario_plan_args(EYAMPLES_S2, str(tmp_path / "plan"))
        )
        assert result.exit_code == 0, result.output
        plan = yaml.safe_load(
            (tmp_path / "plan" / "deployment_plan.yaml").read_text(encoding="utf-8")
        )
        model = yaml.safe_load((EYAMPLES_S2 / "model.yaml").read_text(encoding="utf-8"))
        max_model_len = model["max_model_len"]
        assert plan["max_num_batched_tokens"] < max_model_len
        assert plan["enable_chunked_prefill"] is True
        assert plan["prefill_chunk_size"] <= plan["max_num_batched_tokens"]
        report = (tmp_path / "plan" / "decision_report.md").read_text(encoding="utf-8")
        assert "Chunked Prefill: enabled" in report

    def test_plan_lifts_batch_budget_when_backend_cannot_chunk(self, tmp_path):
        """Regression: when the backend does not support chunked prefill, the per-batch
        budget must cover the whole model window.

        Backends like TensorRT-LLM have no chunked prefill; with chunking off a single
        forward must hold the entire prompt: budget < max_model_len is refused at
        startup by vLLM. Previously scenario_2 still recommended 6104 / 32768 on such
        backends — a config that cannot start, with no explanation anywhere after the
        "please adjust the config yourself" warning was removed. Generation now sizes
        the budget to the window (the budget does not participate in latency/throughput
        estimation, so raising it changes no score or capacity conclusion).
        """
        backends = tmp_path / "backends_no_chunk.yaml"
        backends.write_text(
            (EYAMPLES_S2 / "backends.yaml")
            .read_text(encoding="utf-8")
            .replace("chunked_prefill: true", "chunked_prefill: false"),
            encoding="utf-8",
        )
        args = self._scenario_plan_args(EYAMPLES_S2, str(tmp_path / "plan"))
        args[args.index("--backends") + 1] = str(backends)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        plan = yaml.safe_load(
            (tmp_path / "plan" / "deployment_plan.yaml").read_text(encoding="utf-8")
        )
        model = yaml.safe_load((EYAMPLES_S2 / "model.yaml").read_text(encoding="utf-8"))
        assert plan["enable_chunked_prefill"] is False
        assert plan["max_num_batched_tokens"] >= model["max_model_len"]

    def test_relaxing_capacity_headroom_keeps_a_plan(self, tmp_path):
        """Regression: relaxing minimum_capacity_headroom must not make the plan vanish
        into thin air.

        With scenario_1 traffic amplified 20x and a single 8-card pool, the replica
        count is back-derived from ``ceil(throughput demand / (1 -
        minimum_capacity_headroom))``: 0.20 gives 8 replicas (TP=1, P95 TTFT 770ms, SLO
        met), while the 0.0 the config allows leaves only 7 replicas, TTFT rises to
        864ms over the SLO and the whole combination is eliminated — the tool reports
        "no feasible deployment plan can be generated" while the 8-replica plan
        satisfying the SLO sits in the same pool. When latency exceeds the SLO, replicas
        should be added first.
        """
        records = [
            line
            for line in (EYAMPLES / "traffic.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        # converted to "20x requests over the same span", peak rps scales 20x with it
        traffic = tmp_path / "traffic_x20.jsonl"
        traffic.write_text("\n".join(records * 20) + "\n", encoding="utf-8")

        cluster = yaml.safe_load(
            (EYAMPLES / "cluster.yaml").read_text(encoding="utf-8")
        )
        cluster["gpu_pools"] = [cluster["gpu_pools"][0]]
        cluster_path = tmp_path / "cluster_one_pool.yaml"
        cluster_path.write_text(yaml.safe_dump(cluster), encoding="utf-8")

        base_slo = yaml.safe_load((EYAMPLES / "slo.yaml").read_text(encoding="utf-8"))
        plans = {}
        for headroom in (0.20, 0.0):
            slo = json.loads(json.dumps(base_slo))
            slo["constraints"]["minimum_capacity_headroom"] = headroom
            slo["constraints"]["maximum_gpu_count"] = 8
            slo_path = tmp_path / f"slo_headroom_{headroom}.yaml"
            slo_path.write_text(yaml.safe_dump(slo), encoding="utf-8")
            output = tmp_path / f"plan_{headroom}"
            args = self._scenario_plan_args(EYAMPLES, str(output))
            args[args.index("--traffic") + 1] = str(traffic)
            args[args.index("--cluster") + 1] = str(cluster_path)
            args[args.index("--slo") + 1] = str(slo_path)
            result = CliRunner().invoke(main, args)
            assert result.exit_code == 0, result.output
            plans[headroom] = yaml.safe_load(
                (output / "deployment_plan.yaml").read_text(encoding="utf-8")
            )

        relaxed = plans[0.0]
        assert (
            relaxed["replicas"],
            relaxed["tensor_parallel"],
            relaxed["pipeline_parallel"],
        ) == (
            plans[0.20]["replicas"],
            plans[0.20]["tensor_parallel"],
            plans[0.20]["pipeline_parallel"],
        )
        assert relaxed["estimated_p95_ttft_ms"] <= base_slo["constraints"]["p95_ttft_ms"]

    @pytest.mark.parametrize(
        ("lengths", "sizing_context", "warning"),
        [
            ([(3000, 2000)] * 30, 4096, "30/30 requests (100%)"),
            ([(4095, 1)] * 99 + [(4096, 1)], 4096, "1/100 requests (1%)"),
            ([(3000, 100), (100, 3000)] * 150, 3100, None),
            (
                [(100, 100)] * 296 + [(4500, 100)] * 2 + [(100, 4500)] * 2,
                4096,
                "4/300 requests (1.33%)",
            ),
            ([(100, 100)] * 299 + [(4500, 100)], 200, "1/300 requests (0.33%)"),
            ([(100, 100)] * 99 + [(100, 101)], 201, None),
        ],
    )
    def test_plan_uses_joint_context_distribution(
        self, tmp_path, lengths, sizing_context, warning
    ):
        """Only observed per-request totals determine warnings and KV sizing."""
        model_text = (EYAMPLES / "model.yaml").read_text(encoding="utf-8")
        model_path = tmp_path / "model.yaml"
        model_path.write_text(
            model_text.replace("max_model_len: 32768", "max_model_len: 4096"),
            encoding="utf-8",
        )
        # relax TTFT so that "does not fit" is the plan only flaw, avoiding an early exit due to SLO infeasibility
        slo_text = (EYAMPLES / "slo.yaml").read_text(encoding="utf-8")
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(
            slo_text.replace("p95_ttft_ms: 800", "p95_ttft_ms: 5000"),
            encoding="utf-8",
        )
        traffic = tmp_path / "traffic.jsonl"
        traffic.write_text(
            "\n".join(
                json.dumps(
                    {
                        "timestamp_ms": 1735732800000 + i * 20_000,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    }
                )
                for i, (input_tokens, output_tokens) in enumerate(lengths)
            )
            + "\n",
            encoding="utf-8",
        )
        out = tmp_path / "plan"
        args = _plan_args(str(out))
        args[args.index("--model") + 1] = str(model_path)
        args[args.index("--slo") + 1] = str(slo_path)
        args[args.index("--traffic") + 1] = str(traffic)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        artifact = yaml.safe_load((out / "deployment_plan.yaml").read_text(encoding="utf-8"))
        assert artifact["kv_sizing_context_tokens"] == sizing_context
        report = (out / "decision_report.md").read_text(encoding="utf-8")
        for report_text in (result.output, report):
            if warning is None:
                assert "exceed the model context window" not in report_text
            else:
                assert f"{warning} exceed the model context window" in report_text
                assert "may truncate or reject" in report_text

    def test_plan_no_context_warning_when_trace_fits_window(self, tmp_path):
        """Control: when the example trace fits the window this warning must not appear."""
        result = CliRunner().invoke(main, _plan_args(str(tmp_path / "plan")))
        assert result.exit_code == 0, result.output
        assert "max_model_len" not in result.output

    def test_plan_warns_when_declared_e2e_budget_exceeded(self, tmp_path):
        """Regression: when the end-to-end budget is exceeded, the terminal summary must
        call it out too.

        `p99_e2e_ms` is declared yet does not participate in candidate filtering: the
        example scenario computes 8237.12ms against a declared 8000ms; the report has
        the ⚠️, but the terminal summary gave only score and confidence, reading as
        if "all three SLOs are met".
        """
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        assert "Estimated P99 end-to-end 8237.12ms" in result.output
        assert "p99_e2e_ms=8000ms" in result.output
        assert "this budget was not part of the screening" in result.output

    def test_plan_e2e_warning_shows_fractional_p99_output_tokens(self, tmp_path):
        """Regression: the "(P99 output N tokens − 1)" gate in the e2e warning was rounded
        with :.0f.

        With 100 requests where 99 output 50 tokens and the last outputs 100, the P99
        linear interpolation lands between ranks 98 and 99: 50 + 0.01 × 50 = 50.5; the old
        output wrote "P99 output 51 tokens − 1" while e2e actually computed 50.5 − 1, so
        rechecking against the text did not add up. Now it displays 50.5.
        """
        slo = (EYAMPLES / "slo.yaml").read_text(encoding="utf-8")
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(
            slo.replace("p99_e2e_ms: 8000", "p99_e2e_ms: 1"), encoding="utf-8"
        )
        traffic = tmp_path / "traffic.jsonl"
        traffic.write_text(
            "\n".join(
                json.dumps(
                    {
                        "timestamp_ms": 1735732800000 + i * 800,
                        "input_tokens": 10,
                        "output_tokens": 100 if i == 99 else 50,
                    }
                )
                for i in range(100)
            )
            + "\n",
            encoding="utf-8",
        )
        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--slo") + 1] = str(slo_path)
        args[args.index("--traffic") + 1] = str(traffic)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "(P99 output 50.5 token − 1)" in result.output
        assert "(P99 output 51 token − 1)" not in result.output

    def test_plan_e2e_warning_keeps_precision_when_budget_rounds_to_same_ms(
        self, tmp_path
    ):
        """Regression: with the budget set to 8237ms, the terminal summary must not print
        "8237ms already exceeds 8237ms".

        The example scenario computes e2e=8237.12ms; the old summary printed 8237ms via
        :.0f and, together with the :g threshold 8237ms, output "estimated P99
        end-to-end 8237ms already exceeds ... p99_e2e_ms=8237ms". Now two decimals are kept
        so readers can see it really breached; the same summary line in the report is
        synchronized.
        """
        slo = (EYAMPLES / "slo.yaml").read_text(encoding="utf-8")
        patched = slo.replace("p99_e2e_ms: 8000", "p99_e2e_ms: 8237")
        assert patched != slo
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(patched, encoding="utf-8")
        out = tmp_path / "plan"
        args = _plan_args(str(out))
        args[args.index("--slo") + 1] = str(slo_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "Estimated P99 end-to-end 8237.12ms already exceeds" in result.output
        assert "p99_e2e_ms=8237ms" in result.output
        report = (out / "decision_report.md").read_text(encoding="utf-8")
        assert "- Estimated P99 end-to-end latency: 8237.12ms" in report

    def test_plan_e2e_advice_names_the_gpu_limit_when_pool_is_full(self, tmp_path):
        """Regression: when the cluster has only 4 cards and the plan exactly fills them,
        it must not suggest "add replicas".

        The "4 cards total / pool capacity 4 cards" at the top of the report contradicts
        "add replicas or move to a faster pool": there are no spare cards in the pool,
        so that sentence cannot be executed that day. The quota must be computed first;
        when not even one more replica fits, say directly that the pool must be expanded
        or the quota raised.
        """
        cluster = (EYAMPLES / "cluster.yaml").read_text(encoding="utf-8")
        capped = cluster.replace("count: 8", "count: 4", 1)
        assert capped != cluster
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(capped, encoding="utf-8")
        out = tmp_path / "plan"
        args = _plan_args(str(out))
        args[args.index("--cluster") + 1] = str(cluster_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "Estimated P99 end-to-end" in result.output
        assert "pool capacity has only 0 left" in result.output
        assert "add replicas or move to a faster pool" not in result.output

    def test_plan_e2e_advice_keeps_add_replicas_when_a_replica_fits(self, tmp_path):
        """Control: with a default 8-card cluster where the plan only uses 4 cards, "add replicas or move to a faster pool" is retained."""
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        assert "add replicas or move to a faster pool" in result.output
        assert "0 cards remain idle" not in result.output

    def test_plan_no_e2e_warning_when_budget_not_declared(self, tmp_path):
        """Control: when p99_e2e_ms is not explicitly declared, no warning against the built-in default may fire."""
        slo = (EYAMPLES / "slo.yaml").read_text(encoding="utf-8")
        # drop the explicitly declared end-to-end budget, keep the rest of the constraints
        trimmed = "\n".join(
            line for line in slo.splitlines() if "p99_e2e_ms" not in line
        )
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(trimmed + "\n", encoding="utf-8")
        out = tmp_path / "plan"
        args = _plan_args(str(out))
        args[args.index("--slo") + 1] = str(slo_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "Estimated P99 end-to-end" not in result.output

    def test_plan_no_default_constraint_warning_when_slo_complete(self, tmp_path):
        """Control: when the example SLO has all six entries the "built-in default" notice must not appear."""
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        assert "slo.yaml does not declare" not in result.output
        report = (out / "decision_report.md").read_text(encoding="utf-8")
        assert "Assumed from built-in defaults" not in report

    def test_plan_reports_exact_confidence(self, tmp_path):
        """Regression: the terminal summary must include the Recommended plan confidence and, for exact matches, state the profile source."""
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        # the example scenario recommended combo (H800-80GB/vllm/fp8 tp=4) has an exact profile
        assert (
            "Recommended plan confidence: 1.00 (exact profile match on GPU, backend, precision and TP)"
            in result.output
        )
        assert "model undeclared, backend version undeclared, and PP values undeclared" in result.output

    def test_plan_records_declared_profile_scope(self, tmp_path):
        original = yaml.safe_load((EYAMPLES / "runtime_profiles.yaml").read_text())
        original["calibration"] = {
            "model_name": "historical-model",
            "backends": {"vllm": {"version": "0.6.9", "pipeline_parallel_values": [2]}},
        }
        profiles = tmp_path / "profiles.yaml"
        profiles.write_text(yaml.safe_dump(original), encoding="utf-8")
        out = tmp_path / "plan"
        args = _plan_args(str(out))
        args[args.index("--profiles") + 1] = str(profiles)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        report = (out / "decision_report.md").read_text(encoding="utf-8")
        for text in (result.output, report):
            assert "model historical-model, backend version 0.6.9, and PP values 2" in text
            assert "planned model qwen3-32b differs from calibration" in text
            assert "planned PP=1 is outside the declared scope" in text

        artifact = yaml.safe_load((out / "deployment_plan.yaml").read_text(encoding="utf-8"))
        assert artifact["profile_provenance"] == {
            "source": "exact",
            "planned_model": "qwen3-32b",
            "backend_version_requirement": ">=0.6.0",
            "calibration_model": "historical-model",
            "calibration_backend": {"version": "0.6.9", "pipeline_parallel_values": [2]},
        }
        alternatives = json.loads((out / "alternatives.json").read_text(encoding="utf-8"))
        assert alternatives
        assert all(alt["profile_provenance"]["planned_model"] == "qwen3-32b" for alt in alternatives)

    def test_plan_flags_degraded_confidence(self, tmp_path):
        """Regression: when the Recommended plan rests on a scaled/default profile, the
        terminal must advise load-testing first.

        Previously confidence went only into decision_report.md and the terminal
        showed just score: an exact match (1.0) and a conservative default (0.3) looked
        equally authoritative, while the latter means the latency/capacity estimates
        may be off by several times.
        """
        import yaml

        profiles = yaml.safe_load((EYAMPLES / "runtime_profiles.yaml").read_text())
        # move the measured H800 profile onto another card: H800 lookups fall back to cross-GPU scaling/conservative defaults
        #  (change only H800, avoiding a duplicate matching key with the existing L40S entry)
        for profile in profiles["profiles"]:
            if profile["gpu_type"] == "H800-80GB":
                profile["gpu_type"] = "A100-80GB"
        degraded = tmp_path / "runtime_profiles.yaml"
        degraded.write_text(yaml.safe_dump(profiles, allow_unicode=True))

        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--profiles") + 1] = str(degraded)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "Recommended plan confidence: " in result.output
        assert "exact profile match on GPU, backend, precision and TP" not in result.output
        assert "validate on the target GPU before rollout" in result.output

    def test_reconcile_runs(self, tmp_path):
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        recon_out = tmp_path / "recon"
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(recon_out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert (recon_out / "actions.json").exists()

    def test_reconcile_accepts_cost_mode_and_headroom_threshold(self, tmp_path):
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        recon_out = tmp_path / "recon"
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(recon_out),
                "--cost-mode",
                "cost_saver",
                "--headroom-threshold",
                "0.73",
            ],
        )
        assert result.exit_code == 0, result.output
        assert (recon_out / "actions.json").exists()

    def test_reconcile_rejects_out_of_range_headroom_threshold(self, tmp_path):
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
                "--headroom-threshold",
                "0.99",
            ],
        )
        assert result.exit_code != 0
        assert "Invalid value for '--headroom-threshold'" in result.output

    def test_verbose_flag_accepted(self, tmp_path):
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, ["-vv"] + _plan_args(str(out)))
        assert result.exit_code == 0, result.output

    def test_reconcile_empty_telemetry_reports_no_data(self, tmp_path):
        """Regression: with empty telemetry the CLI must not claim "the deployment is within acceptable parameters" (a zero-evidence conclusion)."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        empty = tmp_path / "empty.jsonl"
        empty.write_text("")
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(empty),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "No telemetry data available" in result.output
        assert "within acceptable parameters" not in result.output

    def test_reconcile_empty_telemetry_does_not_misreport_state_as_future(self, tmp_path):
        """Regression: with empty telemetry the current_window sentinel is 0; comparing it
        against legitimate historical windows in the state file must not falsely
        report "later than the current observation window / clock rollback", otherwise
        a data-less cycle would falsely claim cooldown history was discarded."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        empty = tmp_path / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        recon = tmp_path / "recon"
        recon.mkdir(parents=True, exist_ok=True)
        (recon / "reconcile_state.json").write_text(
            json.dumps({"last_action_window": 999_999_999}), encoding="utf-8"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(empty),
                "--output",
                str(recon),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "No telemetry data available" in result.output
        assert "later than the current observation window" not in result.output
        assert "the cooldown does not apply this cycle" not in result.output
        log = (recon / "decision_log.md").read_text(encoding="utf-8")
        assert "Cooldown history discarded" not in log

    def test_reconcile_healthy_telemetry_reports_acceptable(self, tmp_path):
        """Control: with normal telemetry and No adjustment needed, the deployment is
        within acceptable parameters.

        The request rate must be of the same order as the plan planning rate (here
        0.4 req/s vs the planned peak 0.5 req/s), otherwise "Observed load far exceeds
        the planning assumption" fires first — that is a different case, covered by
        test_reconcile_load_beyond_plan_is_not_reported_as_acceptable.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 0.40, "queue_depth": 1, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.55, "kv_cache_utilization": 0.40, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(4)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "No adjustment needed" in result.output
        assert "No telemetry data available" not in result.output

    def test_reconcile_load_beyond_plan_is_not_reported_as_acceptable(self, tmp_path):
        """Regression: when Observed load far exceeds the planning assumption, the CLI
        must disclose it and must not report "No adjustment needed".

        The plan replica count/capacity headroom/latency estimates are all computed from
        the traffic.jsonl rate. scenario_2 telemetry peaks at 5.50 req/s while the plan
        was computed at 0.18 req/s (30x); the report lists this warning up front, but the
        terminal printed only "No adjustment needed: the current deployment is within
        acceptable parameters" — presenting a stale plan input as "already tuned", and
        operators reading it would skip re-running plan.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES_S2 / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Observed load far exceeds the planning assumption" in result.output
        assert "a 11x difference" in result.output
        assert "re-run plan" in result.output
        assert "No adjustment needed" not in result.output

    def test_reconcile_load_beyond_plan_ratio_keeps_decimal_precision(self, tmp_path):
        """Regression: a 2.4x ratio printed via ``:.0f`` becomes "2x off", making terminal and report numbers disagree."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 1.2, "queue_depth": 1, '
                '"p95_ttft_ms": 500, "p95_itl_ms": 30, '
                '"gpu_utilization": 0.6, "kv_cache_utilization": 0.7, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(3)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "a 2.4x difference" in result.output

    def test_reconcile_load_beyond_plan_low_rates_do_not_round_to_zero(self, tmp_path):
        """Regression: low rates 0.004/0.002 req/s must not be flattened by ``:.2f`` into "0.00 vs 0.00"."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        plan_path = plan_out / "deployment_plan.yaml"
        plan_data = yaml.safe_load(plan_path.read_text())
        plan_data["planned_peak_rps"] = 0.001
        plan_data["planned_avg_rps"] = 0.0005
        plan_path.write_text(yaml.safe_dump(plan_data), encoding="utf-8")
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 0.004, "queue_depth": 1, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 15, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.4, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(4)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_path),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "0.004 req/s" in result.output
        assert "0.001 req/s" in result.output
        assert "mean 0.0005 req/s" in result.output
        assert "a 4x difference" in result.output
        assert "0.00 req/s" not in result.output
        log = (tmp_path / "recon" / "decision_log.md").read_text()
        assert "0.004 req/s" in log
        assert "0.001 req/s" in log
        assert "0.00 req/s" not in log

    def test_reconcile_plan_with_peak_but_no_avg_rps_does_not_crash(self, tmp_path):
        """Regression: when the plan only sets planned_peak_rps, reconcile must not crash into a bare traceback.

        `planned_avg_rps` is optional in the schema (default None); hand-written or trimmed plans often
        keep only the peak. Reports and the terminal both formatted via `{beyond.get('planned_avg_rps', 0):.2f}`:
        `.get(..., 0)` returns None for "key present but value None", so the
        `TypeError: unsupported format string passed to NoneType.__format__`,
        whole reconcile ended in a traceback (not even a ClickException) and no artifacts
        could be written.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        plan_path = plan_out / "deployment_plan.yaml"
        plan_path.write_text(
            "\n".join(
                line
                for line in plan_path.read_text().splitlines()
                if not line.startswith("planned_avg_rps:")
            )
            + "\n"
        )
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 5.0, "queue_depth": 1, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 15, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.4, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(6)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_path),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Traceback" not in result.output
        assert "Observed load far exceeds the planning assumption" in result.output
        # report peak only when there is no mean; never print None as 0 or "mean 0.00 req/s"
        assert "req/s peak" in result.output
        assert ", mean " not in result.output
        log = (tmp_path / "recon" / "decision_log.md").read_text()
        assert "is out of date" in log
        assert "(avg" not in log

    def test_reconcile_rejects_plan_with_batch_budget_below_seqs(self, tmp_path):
        """Regression: a plan whose per-batch token budget is < max_num_seqs must error, not be reported as acceptable."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        plan_path = plan_out / "deployment_plan.yaml"
        text = plan_path.read_text()
        budget = [
            line
            for line in text.splitlines()
            if line.startswith("max_num_batched_tokens:")
        ][0]
        plan_path.write_text(text.replace(budget, "max_num_batched_tokens: 8"))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 0.4, "queue_depth": 1, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 15, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.4, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(6)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_path),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code != 0
        assert "max_num_batched_tokens" in result.output
        assert "within acceptable parameters" not in result.output

    def test_historical_oom_disclosed_without_pool_migration(self, tmp_path):
        """Regression: a single OOM 16 windows ago must not trigger a pool change, and its timestamp must be disclosed."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T{10 + i // 12}:{(i * 5) % 60:02d}:00Z", '
                '"request_rate": 0.4, "queue_depth": 1, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 15, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.4, '
                f'"oom_count": {2 if i == 3 else 0}, "error_rate": 0.001'
                "}"
                for i in range(20)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "most recently 16 windows ago" in result.output
        assert "change_gpu_pool" not in result.output
        assert "current deployment is within" not in result.output

    def test_latest_window_error_spike_disclosed(self, tmp_path):
        """Regression: with the latest window error rate at 60% and the mean at 3%, "within acceptable parameters" must not be reported."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T{10 + i // 12}:{(i * 5) % 60:02d}:00Z", '
                '"request_rate": 0.4, "queue_depth": 1, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 15, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.4, '
                f'"oom_count": 0, "error_rate": {0.6 if i == 19 else 0.0}'
                "}"
                for i in range(20)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "The latest window's error rate 60%" in result.output
        assert "current deployment is within" not in result.output

    def test_latest_window_error_spike_two_decimal_collision_keeps_precision(
        self, tmp_path
    ):
        """Regression: a latest-window error rate of 5.004% against the 5% threshold must not print as "5% already exceeds 5%"."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T{10 + i // 12}:{(i * 5) % 60:02d}:00Z", '
                '"request_rate": 0.4, "queue_depth": 1, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 15, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.4, '
                f'"oom_count": 0, "error_rate": {0.05004 if i == 19 else 0.0}'
                "}"
                for i in range(20)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "The latest window's error rate 5.004% already exceeds the 5% health threshold" in result.output
        assert "The latest window's error rate 5% already exceeds the 5%" not in result.output

    def test_load_beyond_plan_with_action_does_not_claim_no_change(self, tmp_path):
        """Regression: when an action is emitted in the same cycle, "no config change
        this cycle" must not be printed alongside.

        Observed in practice: plan (planned at 0.50 req/s) plus 21 req/s telemetry with
        TTFT breaching for 6 consecutive windows — the terminal printed
        "Suggested action: scale_replicas 1 -> 2" on one line and then the
        "no config change this cycle" statement, which asserts this telemetry does
        not constitute grounds for a config change — self-contradictory, leaving
        operators unable to tell whether to execute the action.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 21.0, "queue_depth": 40, '
                '"p95_ttft_ms": 1500, "p95_itl_ms": 30, '
                '"gpu_utilization": 0.8, "kv_cache_utilization": 0.5, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(6)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Suggested action" in result.output
        assert "Observed load far exceeds the planning assumption" in result.output
        assert "computed on this stale baseline" in result.output
        assert "no config change this cycle" not in result.output

    def test_reconcile_duplicate_window_rows_disclosed(self, tmp_path):
        """Regression: duplicate rows in the same 5-minute window count as 1 window, with
        the merged count disclosed.

        Previously rows were counted: 3 rows from the same window filled up
        "3 consecutive windows" and directly produced a wrong adjustment
        recommendation (the log even claimed "3 consecutive windows violated").
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:0{i}:00Z", '
                '"request_rate": 15.0, "queue_depth": 3, '
                '"p95_ttft_ms": 900, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.5, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(3)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Merged 2 telemetry record(s)" in result.output
        assert "Suggested action" not in result.output
        assert "within acceptable parameters" not in result.output

    def test_reconcile_pending_violation_reports_not_healthy(self, tmp_path):
        """Regression: when the consecutive violations have not reached the 3-window confirmation threshold, "within acceptable parameters" must not be reported."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 15.0, "queue_depth": 3, '
                '"p95_ttft_ms": 900, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.5, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(2)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Violated the TTFT SLO for 2 consecutive windows" in result.output
        assert "below the 3-window confirmation threshold" in result.output
        assert "within acceptable parameters" not in result.output

    def test_reconcile_error_rate_alongside_pending_violation_not_called_healthy(
        self, tmp_path
    ):
        """Regression: Elevated error rate plus a below-threshold TTFT breach made the
        terminal summary self-contradictory.

        The old implementation unconditionally printed "Latency metrics are normal,
        but Elevated error rate", immediately followed by
        "Violated the TTFT SLO for 2 consecutive windows SLO" — two mutually exclusive
        judgments on the same screen.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T14:{i * 5:02d}:00Z", '
                '"request_rate": 15.0, "queue_depth": 3, '
                '"p95_ttft_ms": 900, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.5, '
                '"oom_count": 0, "error_rate": 0.37'
                "}"
                for i in range(2)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Elevated error rate" in result.output
        assert "Violated the TTFT SLO for 2 consecutive windows" in result.output
        # when the premise does not hold, "Latency metrics are normal" cannot be asserted
        assert "Latency metrics are normal" not in result.output
        assert "latency/capacity signals are also not fully resolved" in result.output
        assert "within acceptable parameters" not in result.output

    def test_reconcile_error_rate_disclosed_alongside_action(self, tmp_path):
        """Regression: when an action was emitted, Elevated error rate was swallowed entirely (the old implementation had a `not actions` precondition)."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T13:{i * 5:02d}:00Z", '
                '"request_rate": 12.0, "queue_depth": 3, '
                '"p95_ttft_ms": 1500, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.8, "kv_cache_utilization": 0.5, '
                '"oom_count": 0, "error_rate": 0.37'
                "}"
                for i in range(3)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Suggested action" in result.output
        # the action only addresses the triggered config signal; the 37% request failure must be disclosed alongside
        assert "Elevated error rate" in result.output
        assert "do not fix failing requests" in result.output
        assert "only address the triggered configuration/SLO signals" in result.output

    def test_reconcile_error_rate_with_kv_action_does_not_claim_latency_action(
        self, tmp_path
    ):
        """Regression: when only KV-high triggers a dtype switch in the same cycle, the CLI must not claim the action targets latency/SLO."""
        import yaml

        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        plan_file = plan_out / "deployment_plan.yaml"
        data = yaml.safe_load(plan_file.read_text())
        data["precision"] = "bf16"
        data["kv_cache_dtype"] = "auto"
        plan_file.write_text(yaml.safe_dump(data, allow_unicode=True))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T13:{i * 5:02d}:00Z", '
                '"request_rate": 1.0, "queue_depth": 0, '
                '"p95_ttft_ms": 100, "p95_itl_ms": 10, '
                '"gpu_utilization": 0.50, "kv_cache_utilization": 0.92, '
                '"oom_count": 0, "error_rate": 0.37'
                "}"
                for i in range(6)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_file),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "change_kv_cache_dtype" in result.output
        assert "Elevated error rate" in result.output
        assert "only address the triggered configuration/SLO signals" in result.output
        assert "only target latency/SLO signals" not in result.output

    def test_reconcile_kv_watermark_messages_keep_precision_near_threshold(
        self, tmp_path
    ):
        """Regression: just above / slightly below the 90% high watermark, the CLI must not display the value as 90%."""
        import yaml

        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        plan_file = plan_out / "deployment_plan.yaml"
        data = yaml.safe_load(plan_file.read_text())
        data["replicas"] = 1
        data["precision"] = "int4"
        data["kv_cache_dtype"] = "int4"
        plan_file.write_text(yaml.safe_dump(data, allow_unicode=True))

        kv_values = [0.89999999] * 4 + [0.90000001]
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T15:{i * 5:02d}:00Z", '
                '"request_rate": 1.0, "queue_depth": 0, '
                '"p95_ttft_ms": 100, "p95_itl_ms": 10, '
                '"gpu_utilization": 0.50, '
                f'"kv_cache_utilization": {kv}, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i, kv in enumerate(kv_values)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_file),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "The latest window's KV cache utilization 90.000001% has crossed the high watermark" in result.output
        assert "but the mean 89.999999%" in result.output

        unactionable = tmp_path / "telemetry_unactionable.jsonl"
        unactionable.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T16:{i * 5:02d}:00Z", '
                '"request_rate": 1.0, "queue_depth": 0, '
                '"p95_ttft_ms": 100, "p95_itl_ms": 10, '
                '"gpu_utilization": 0.50, '
                '"kv_cache_utilization": 0.90000001, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(5)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_file),
                "--telemetry",
                str(unactionable),
                "--output",
                str(tmp_path / "recon_unactionable"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "KV cache utilization is persistently high (mean 90.000001%)" in result.output
        assert "mean 90%)" not in result.output

    def test_reconcile_low_util_blocked_by_kv_keeps_precision_at_watermark(
        self, tmp_path
    ):
        """Regression: when low-load scale-down is blocked by KV, the just-breached value must not display as 90% in the CLI."""
        import yaml

        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        plan_file = plan_out / "deployment_plan.yaml"
        data = yaml.safe_load(plan_file.read_text())
        data["replicas"] = 2
        data["precision"] = "int4"
        data["kv_cache_dtype"] = "int4"
        plan_file.write_text(yaml.safe_dump(data, allow_unicode=True))

        kv_values = [0.89999999] * 5 + [0.90000001]
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T17:{i * 5:02d}:00Z", '
                '"request_rate": 1.0, "queue_depth": 0, '
                '"p95_ttft_ms": 100, "p95_itl_ms": 10, '
                '"gpu_utilization": 0.15, '
                f'"kv_cache_utilization": {kv}, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i, kv in enumerate(kv_values)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_file),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "KV cache has reached 90.000001% (mean 89.999999%)" in result.output

    def test_reconcile_cooldown_suppressed_reports_not_healthy(self, tmp_path):
        """Regression: when the same SLO-violating telemetry is suppressed by cooldown on the second run, "within acceptable parameters" must not be reported."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        recon = str(tmp_path / "recon")
        args = [
            "reconcile",
            "--plan",
            str(plan_out / "deployment_plan.yaml"),
            "--telemetry",
            str(EYAMPLES / "telemetry.jsonl"),
            "--output",
            recon,
        ]
        first = CliRunner().invoke(main, args)
        assert first.exit_code == 0, first.output
        assert "Suggested action" in first.output

        # second run: same telemetry, current window unchanged -> suppressed by cooldown
        second = CliRunner().invoke(main, args)
        assert second.exit_code == 0, second.output
        assert "cooldown" in second.output
        assert "within acceptable parameters" not in second.output

    def test_reconcile_pending_low_utilization_reports_not_healthy(self, tmp_path):
        """Regression: when low utilization has not reached the 5-window threshold, report "confirming", not "within acceptable parameters"."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T13:{i * 5:02d}:00Z", '
                '"request_rate": 0.5, "queue_depth": 0, '
                '"p95_ttft_ms": 200, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.05, "kv_cache_utilization": 0.05, '
                '"oom_count": 0, "error_rate": 0.0'
                "}"
                for i in range(4)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "GPU utilization has been low" in result.output
        assert "below the 5-window confirmation threshold" in result.output
        assert "within acceptable parameters" not in result.output

    def test_verbose_flags_raise_log_level(self, tmp_path, monkeypatch):
        """`-v`/`-vv` raise the log level to INFO/DEBUG respectively (previously
        uncovered).

        Assert on basicConfig arguments rather than the root logger level: basicConfig
        only takes effect once per process (it does not change the level when a handler
        already exists), so reading logger.level directly would misjudge.
        """
        import logging

        levels = []
        monkeypatch.setattr(logging, "basicConfig", lambda **kw: levels.append(kw["level"]))
        for flag, expected in (("-v", logging.INFO), ("-vv", logging.DEBUG)):
            result = CliRunner().invoke(
                main, [flag, *_plan_args(str(tmp_path / f"plan{flag}")), "--dry-run"]
            )
            assert result.exit_code == 0, result.output
            assert levels[-1] == expected

    def test_reconcile_future_state_window_discloses_discarded_cooldown(self, tmp_path):
        """Regression: when the state file carries a "future window", cooldown history is
        ignored and must be disclosed explicitly (not only in logs).

        Discarded cooldown history means this run may repeat the last action; if the
        artifacts cannot be distinguished from "never had an action", operators lose
        the basis for review.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        recon = tmp_path / "recon"
        recon.mkdir(parents=True, exist_ok=True)
        (recon / "reconcile_state.json").write_text(
            json.dumps({"last_action_window": 999_999_999}), encoding="utf-8"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(recon),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "later than the current observation window" in result.output
        assert "the cooldown does not apply this cycle" in result.output

    def test_reconcile_cooldown_disclosure_carries_trigger_reason(self, tmp_path):
        """Regression: end-to-end lock on "cooldown suppression + OOM" — artifacts must
        state the trigger reason.

        If orchestrator omits reason when writing the suppressed action into analysis,
        decision_log reduces to "a signal triggered one change" with no link to the
        "OOM events: N" in the summary: readers cannot tell whether OOM (which needs an
        immediate manual pool change) or an ordinary scale-down was suppressed.
        """
        from autopilot.reconciler.state import window_index

        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        base = json.loads((EYAMPLES / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()[0])
        rows = [
            dict(
                base,
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                oom_count=1,
                error_rate=0.001,
                gpu_utilization=0.5,
                kv_cache_utilization=0.4,
                p95_ttft_ms=300,
                p95_itl_ms=15,
            )
            for i in range(6)
        ]
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        recon = tmp_path / "recon"
        recon.mkdir(parents=True, exist_ok=True)
        (recon / "reconcile_state.json").write_text(
            json.dumps({"last_action_window": window_index(rows[-1]["timestamp"]) - 1}),
            encoding="utf-8",
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(recon),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "cooldown is still active" in result.output
        assert "(trigger: OOM detected" in result.output
        log = (recon / "decision_log.md").read_text(encoding="utf-8")
        assert "suppressed by cooldown" in log
        assert "Trigger: OOM detected" in log
        assert "within acceptable parameters" not in log

    def test_reconcile_discloses_latency_breach_beside_memory_action(self, tmp_path):
        """Regression: end-to-end lock on "OOM action + consecutive latency breach" — both must appear in artifacts.

        With concurrency already at the floor, OOM only degrades into a KV dtype switch/pool change, and
        the latency streak ends up in the discarded candidate's reason; if not disclosed separately,
        decision_log and the CLI show no trace of TTFT breaching 6 consecutive windows at 1600ms (threshold 800ms), reading as if the dtype switch also fixed latency.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        base = json.loads(
            (EYAMPLES / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        rows = [
            dict(
                base,
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                oom_count=2,
                error_rate=0.001,
                gpu_utilization=0.95,
                kv_cache_utilization=0.97,
                p95_ttft_ms=1600,
                p95_itl_ms=80,
            )
            for i in range(6)
        ]
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        recon = tmp_path / "recon"
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(recon),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Suggested action:" in result.output
        assert "violated the TTFT SLO for 6 consecutive windows" in result.output
        assert "does not address this latency violation" in result.output
        log = (recon / "decision_log.md").read_text(encoding="utf-8")
        assert "TTFT SLO violated for 6 consecutive window(s)" in log
        assert "does not address it" in log
        assert "within acceptable parameters" not in log

    def test_reconcile_discloses_itl_breach_when_action_targets_ttft(self, tmp_path):
        """Regression: when the action tier is chosen for TTFT only, artifacts must still call out the ITL breach in the same cycle.

        TTFT and ITL are mutually exclusive in the elif chain and the reason only mentions TTFT;
        ITL 80ms (threshold 45ms) breaching for 6 consecutive windows left no trace in the CLI or decision_log.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        base = json.loads(
            (EYAMPLES / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        rows = [
            dict(
                base,
                timestamp=f"2026-06-20T10:{i * 5:02d}:00Z",
                gpu_utilization=0.6,
                kv_cache_utilization=0.4,
                oom_count=0,
                error_rate=0.001,
                p95_ttft_ms=1600,
                p95_itl_ms=80,
                queue_depth=10 + 20 * i,
            )
            for i in range(6)
        ]
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        recon = tmp_path / "recon"
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(recon),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Suggested action: scale_replicas" in result.output
        assert "violated the ITL SLO for 6 consecutive windows" in result.output
        assert "was not sized for this SLO" in result.output
        assert "violated the TTFT SLO for 6 consecutive windows" not in result.output
        log = (recon / "decision_log.md").read_text(encoding="utf-8")
        assert "ITL SLO violated for 6 consecutive window(s)" in log
        assert "was not sized for it" in log

    def test_reconcile_cooldown_suppressed_ttft_is_not_a_guess_list(self, tmp_path):
        """Regression: on the second reconcile (within cooldown) the CLI must not turn a known cause into a guess list.

        The first run emits scale_replicas (replicas 1 -> 2); the second falls within the cooldown:
        the summary already says "suppressed suggestion... trigger: TTFT", but the next line turns it into
        "might be cooldown or error-rate gate suppression", making readers assemble it themselves and
        possibly checking a gate that does not exist; after the fix both lines agree and decision_log links the root cause to the recommendation.
        """
        plan_out = tmp_path / "plan"
        assert CliRunner().invoke(main, _plan_args(str(plan_out))).exit_code == 0
        plan_file = plan_out / "deployment_plan.yaml"
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 0.45, "queue_depth": 3, '
                '"p95_ttft_ms": 1500, "p95_itl_ms": 30, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.4, '
                '"oom_count": 0, "error_rate": 0.0'
                "}"
                for i in range(4)
            )
            + "\n"
        )
        out = tmp_path / "recon"
        args = [
            "reconcile",
            "--plan",
            str(plan_file),
            "--telemetry",
            str(telemetry),
            "--output",
            str(out),
        ]
        first = CliRunner().invoke(main, args)
        assert first.exit_code == 0, first.output
        assert "Suggested action: scale_replicas" in first.output
        second = CliRunner().invoke(main, args)
        assert second.exit_code == 0, second.output
        assert "suppressed by the previous action's cooldown" in second.output
        assert "(suppressed suggestion: scale_replicas, replicas 1 -> 2)" in second.output
        assert "error-rate gate" not in second.output
        assert "please check the cause" not in second.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "held by the post-action cooldown" in log
        assert "is the suppressed suggestion above" in log

    def test_reconcile_cooldown_dual_breach_itl_not_misattributed(self, tmp_path):
        """Regression: with dual latency breaches plus cooldown, artifacts must not describe the TTFT batch reduction as an ITL requirement.

        The planned max_num_seqs is 64; TTFT 1500ms and ITL 80ms breach simultaneously for 4
        consecutive windows with GPUs at 95% saturation. The first round emits the TTFT-driven
        adjust_max_num_seqs 64 -> 32 and enters cooldown; on the next round both TTFT and ITL are pending.
        CLI: TTFT may call it the required change, ITL must not inherit that wording (ITL saturation calls for scale-up).
        """
        plan_out = tmp_path / "plan"
        assert CliRunner().invoke(main, _plan_args(str(plan_out))).exit_code == 0
        plan_file = plan_out / "deployment_plan.yaml"
        plan_data = yaml.safe_load(plan_file.read_text(encoding="utf-8"))
        plan_data["max_num_seqs"] = 64
        plan_file.write_text(yaml.safe_dump(plan_data), encoding="utf-8")
        rows = [
            {
                "timestamp": f"2026-06-20T10:{i * 5:02d}:00Z",
                "request_rate": 0.45,
                "queue_depth": 3,
                "p95_ttft_ms": 1500,
                "p95_itl_ms": 80,
                "gpu_utilization": 0.95,
                "kv_cache_utilization": 0.4,
                "oom_count": 0,
                "error_rate": 0.0,
            }
            for i in range(4)
        ]
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        out = tmp_path / "recon"
        args = [
            "reconcile",
            "--plan",
            str(plan_file),
            "--telemetry",
            str(telemetry),
            "--output",
            str(out),
        ]
        first = CliRunner().invoke(main, args)
        assert first.exit_code == 0, first.output
        assert "Suggested action: adjust_max_num_seqs" in first.output
        second = CliRunner().invoke(main, args)
        assert second.exit_code == 0, second.output
        ttft_line = next(
            line for line in second.output.splitlines() if "Violated the TTFT SLO" in line
        )
        itl_line = next(
            line for line in second.output.splitlines() if "Violated the ITL SLO" in line
        )
        assert "the change that should have run is suppressed by the previous action's cooldown" in ttft_line
        assert "(suppressed suggestion: adjust_max_num_seqs, max_num_seqs 64 -> 32)" in ttft_line
        assert "the change that should have run is suppressed by the previous action's cooldown" not in itl_line
        assert "no executable action targeting ITL" in itl_line
        assert "not this ITL violation" in itl_line
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        ttft_chunk = log[log.index("**TTFT SLO violated") : log.index("**ITL SLO violated")]
        itl_chunk = log[log.index("**ITL SLO violated") : log.index("## Safety Notes")]
        assert "is the suppressed suggestion above" in ttft_chunk
        assert "is the suppressed suggestion above" not in itl_chunk
        assert "was generated for another signal, not for this breach" in itl_chunk
        assert "no action sized for this breach was emitted this cycle" in itl_chunk

    def test_pending_low_util_with_suppressed_scale_down_blames_cooldown(self, capsys):
        """Regression: when a low-load scale-down is suppressed by cooldown, the notice must state the exact cause instead of a guess list.

        The suppressed suggestion above already names scale_replicas, yet this line still guesses "might be
        cooldown, error-rate gate or KV projection", turning a known answer back into an open question.
        """
        summary = {
            "pending_low_util_windows": 6,
            "cooldown_blocked": True,
            "cooldown_blocked_action": {
                "action": "scale_replicas",
                "field": "replicas",
                "from_value": 2,
                "to_value": 1,
                "reason": "GPU utilization below 25% for 6 consecutive windows",
            },
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "no scale-down happened" in out
        assert "might be" not in out

    def test_pending_itl_with_ttft_suppressed_action_not_misattributed(
        self, capsys
    ):
        """Regression: when a TTFT batch reduction is suppressed by cooldown, it must not be described as the change ITL needed.

        TTFT and ITL are mutually exclusive in the elif chain; when ITL breaches in the same round, only the
        TTFT adjust_max_num_seqs candidate is generated. Previously the ITL notice copied "the change that
        should have run is suppressed (suppressed suggestion: adjust_max_num_seqs)" — describing a TTFT-only
        batch reduction as an ITL change; with GPUs saturated, ITL actually needs scale-up.
        """
        summary = {
            "pending_ttft_violations": 4,
            "pending_itl_violations": 4,
            "cooldown_blocked": True,
            "cooldown_blocked_action": {
                "action": "adjust_max_num_seqs",
                "field": "max_num_seqs",
                "from_value": 64,
                "to_value": 32,
                "reason": "TTFT SLO violated for 4 consecutive windows",
                "origin": "ttft",
            },
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        ttft_line = next(line for line in out.splitlines() if "Violated the TTFT SLO" in line)
        itl_line = next(line for line in out.splitlines() if "Violated the ITL SLO" in line)
        assert "the change that should have run is suppressed by the previous action's cooldown" in ttft_line
        assert "the change that should have run is suppressed by the previous action's cooldown" not in itl_line
        assert "no executable action targeting ITL" in itl_line
        assert "not this ITL violation" in itl_line

    def test_pending_low_util_with_suppressed_scale_up_does_not_blame_cooldown(
        self, capsys
    ):
        """Regression: when cooldown suppresses a scale-up, the low-load notice must not claim "cooldown prevented the scale-down".

        When the suppressed suggestion is scale_replicas 2 -> 3 (triggered by TTFT), the old logic compared
        only the action name and treated the cooldown as the exact reason for the missed scale-down, telling
        readers to "see the suppressed suggestion above" — actually a scale-up; now the direction is distinguished with fallback to "candidate suggestions were suppressed".
        """
        summary = {
            "pending_low_util_windows": 6,
            "cooldown_blocked": True,
            "cooldown_blocked_action": {
                "action": "scale_replicas",
                "field": "replicas",
                "from_value": 2,
                "to_value": 3,
                "reason": "TTFT SLO violated for 4 consecutive windows",
                "origin": "ttft",
            },
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "no scale-down happened" not in out
        assert "candidate suggestions were suppressed" in out
        assert "scale-down candidates" not in out

    def test_pending_low_util_deferred_for_scaling_names_the_direction(
        self, capsys
    ):
        """Regression: when a scale-up signal exists in the same round, the scale-down candidate is actively suppressed, not blocked by cooldown.

        In the real workflow, when scaling_up is true the decision_engine never adds scale-down candidates
        at all; the old output text "all candidate suggestions (including scale-down) were suppressed" is
        false. The wording now derives the true reason for the absent scale-down from the analysis flags.
        """
        summary = {
            "pending_low_util_windows": 6,
            "cooldown_blocked": True,
            "low_util_deferred_for_scaling": True,
            "cooldown_blocked_action": {
                "action": "change_gpu_pool",
                "field": "gpu_pool",
                "from_value": "h800-sxm",
                "to_value": "",
                "reason": "TTFT SLO violated for 6 consecutive windows",
                "origin": "ttft",
            },
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "a scale-up-direction signal exists this cycle" in out
        assert "no scale-down was proposed alongside it" in out
        assert "scale-down candidates" not in out

    def test_pending_low_util_with_other_suppressed_action_names_cooldown(
        self, capsys
    ):
        """Control: when a different suggestion is suppressed, it is still fine to assert that cooldown blocked the generated candidates.

        During cooldown, generated candidates are all blocked, so no guess list is needed;
        but the old text "all candidate suggestions (including scale-down)" implied a scale-down candidate
        necessarily existed, which is false for single-replica plans or rounds with a scale-up signal.
        The wording now says only "candidate suggestions were suppressed" and honestly names which one
        error-rate gate or KV projection" — the error-rate gate does not exist in the code.
        """
        summary = {
            "pending_low_util_windows": 6,
            "cooldown_blocked": True,
            "cooldown_blocked_action": {
                "action": "change_gpu_pool",
                "field": "gpu_pool",
                "from_value": "h800-sxm",
                "to_value": "",
                "reason": "OOM detected (3 events in the last 5 windows)",
            },
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "candidate suggestions were suppressed" in out
        assert "scale-down candidates" not in out
        assert "see the suppressed suggestion above" in out
        assert "might be" not in out
        assert "error-rate gate" not in out
        assert "no scale-down happened" not in out

    def test_confirmed_ttft_streak_with_suppressed_scale_up_names_cooldown(
        self, capsys
    ):
        """Regression: when a scale-up is suppressed by cooldown, the confirmed TTFT breach must be stated with its exact cause.

        Observed on the same screen: one line already says "within the cooldown of the last action...
        (suppressed suggestion: scale_replicas, replicas 1 -> 2) (trigger: TTFT SLO violated for 4
        consecutive windows)", and the next line says "no action was executed this cycle (might be cooldown
        or error-rate gate suppression): please check the cause" — first, naming a gate that does not exist
        in the code (`SafeguardEngine.is_allowed` has only cooldown and one-action-per-cycle rules; Elevated
        error rate only warns and never blocks actions), and second, turning a known answer back into a question.
        """
        summary = {
            "pending_ttft_violations": 4,
            "cooldown_blocked": True,
            "cooldown_blocked_action": {
                "action": "scale_replicas",
                "field": "replicas",
                "from_value": 1,
                "to_value": 2,
                "reason": (
                    "TTFT SLO violated for 4 consecutive windows, "
                    "scaling up to handle load"
                ),
                "origin": "ttft",
            },
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "suppressed by the previous action's cooldown" in out
        assert "(suppressed suggestion: scale_replicas, replicas 1 -> 2)" in out
        assert "re-evaluated automatically after the cooldown ends" in out
        assert "error-rate gate" not in out
        assert "please check the cause" not in out

    def test_confirmed_ttft_streak_without_cooldown_points_at_decision_log(
        self, capsys
    ):
        """Control: without a cooldown, no suppression mechanism may be invented; point at the decision_log instead."""
        summary = {"pending_ttft_violations": 4}
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "but no executable action was produced this cycle" in out
        assert "decision_log" in out
        assert "cooldown" not in out
        assert "error-rate gate" not in out

    def test_reconcile_elevated_error_rate_reports_not_healthy(self, tmp_path):
        """Regression: with normal latency but Elevated error rate, the CLI must not report "within acceptable parameters" and must advise manual investigation.

        The request rate must stay within the planning assumption (0.45 vs peak 0.5 req/s), otherwise
        "Observed load far exceeds the planning assumption" fires first, becoming another framing of "more than one problem".
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        rows = []
        for i in range(3):
            rows.append(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 0.45, "queue_depth": 3, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.5, '
                '"oom_count": 0, "error_rate": 0.4'
                "}"
            )
        telemetry.write_text("\n".join(rows) + "\n")
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "error rate" in result.output
        assert "within acceptable parameters" not in result.output

    def test_reconcile_kv_high_unactionable_reports_not_healthy(self, tmp_path):
        """Regression: when KV is high but the effective dtype already the lowest-overhead option, the CLI must not report "within acceptable parameters".

        The Recommended plan is fp8 weights + auto KV (equivalent to fp8, lowest footprint) with KV
        utilization 92% above the 0.90 alert line yet no automatic mitigation; previously this scenario
        emitted zero actions and zero flags, and the output layer misreported the active risk signal as "the deployment is within acceptable parameters".
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 15.0, "queue_depth": 3, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.92, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(3)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "KV cache utilization is persistently high" in result.output
        assert "within acceptable parameters" not in result.output

    def test_reconcile_kv_relief_does_not_offer_scale_out_when_pool_is_full(
        self, tmp_path
    ):
        """Regression: when the pool has no spare cards, the KV-high notice must not still suggest "manually evaluate scaling up".

        Observed in practice: plan replicas=1 x TP4, pool capacity 4 cards (exactly full), KV mean 93% and
        the effective dtype already the lowest-overhead option: the "pool capacity 4 cards" at the top of
        the summary contradicts "manually evaluate scaling up if needed" — a new replica needs 4 cards and none remain; the only same-day option is a larger-memory pool.
        """
        plan_out = tmp_path / "plan"
        assert CliRunner().invoke(main, _plan_args(str(plan_out))).exit_code == 0
        plan_file = plan_out / "deployment_plan.yaml"
        plan_data = yaml.safe_load(plan_file.read_text(encoding="utf-8"))
        plan_data["gpu_pool_capacity"] = 4
        plan_file.write_text(yaml.safe_dump(plan_data, sort_keys=False), encoding="utf-8")
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 15.0, "queue_depth": 3, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.92, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(3)
            )
            + "\n"
        )
        out = tmp_path / "recon"
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_file),
                "--telemetry",
                str(telemetry),
                "--output",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "KV cache utilization is persistently high" in result.output
        assert "scaling out is currently infeasible" in result.output
        assert "holds 4 of the pool's 4 cards" in result.output
        assert "manually evaluate scaling out or moving to a larger-memory GPU pool" not in result.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "scaling out is not available" in log
        assert "consider scaling out or moving" not in log

    def test_reconcile_kv_relief_offers_scale_out_when_gpus_remain(self, tmp_path):
        """Control: with a default 8-card pool where the plan only uses 4 cards, "scale up" remains a valid optional path."""
        plan_out = tmp_path / "plan"
        assert CliRunner().invoke(main, _plan_args(str(plan_out))).exit_code == 0
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 15.0, "queue_depth": 3, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.92, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(3)
            )
            + "\n"
        )
        out = tmp_path / "recon"
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "4 cards remain idle in the pool" in result.output
        assert "scaling out is currently infeasible" not in result.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "spare GPU(s)" in log
        assert "scaling out is not available" not in log

    def test_reconcile_quality_blocked_kv_does_not_claim_dtype_is_lowest(
        self, tmp_path
    ):
        """Regression: when the fp8 switch is blocked by the quality constraint, the CLI must not simultaneously claim "the effective dtype already the lowest-overhead option".

        Observed: minimum_quality_retention=0.999 -> the planner can only offer bf16 weights (2 bytes/
        token); with KV persistently at 92% reconcile printed both
        "the effective KV dtype already the lowest-overhead option, no automatic mitigation: manually
        evaluate scaling up or moving to a larger-memory GPU pool" and "the fp8 switch is blocked by the
        quality constraint". The former is false (bf16 is not the lowest footprint; relaxing it halves KV) and pushes operators toward buying cards; decision_log carries both lines too.
        """
        slo = tmp_path / "slo.yaml"
        slo.write_text(
            (EYAMPLES / "slo.yaml")
            .read_text()
            .replace(
                "minimum_quality_retention: 0.99",
                "minimum_quality_retention: 0.999",
            )
        )
        plan_out = tmp_path / "plan"
        plan_args = _plan_args(str(plan_out))
        plan_args[plan_args.index("--slo") + 1] = str(slo)
        assert CliRunner().invoke(main, plan_args).exit_code == 0
        # 0.999 rejects the fp8 quality loss -> only bf16 can be recommended (KV 2 bytes/token)
        assert "precision: bf16" in (plan_out / "deployment_plan.yaml").read_text()
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 0.14, "queue_depth": 1, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 18, '
                '"gpu_utilization": 0.70, "kv_cache_utilization": 0.92, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(5)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "blocked by the quality constraint" in result.output
        assert "already the lowest-overhead option" not in result.output
        assert "within acceptable parameters" not in result.output
        log = (tmp_path / "recon" / "decision_log.md").read_text()
        assert "blocked by the quality constraint" in log
        assert "already the lowest-overhead option" not in log

    def test_reconcile_kv_rising_into_high_band_reports_not_healthy(self, tmp_path):
        """Regression: when KV only breaches the high watermark in the latest window, the CLI must not report "within acceptable parameters" either.

        With KV 50%->92% over 9 windows (mean 70%) the mean-based rule does not trigger the dtype switch;
        previously the CLI printed "No adjustment needed: the current deployment is within acceptable parameters" while the same run's analysis summary already showed KV max at 92%.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        kv_series = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.92]
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 15.0, "queue_depth": 3, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 20, '
                f'"gpu_utilization": 0.5, "kv_cache_utilization": {kv}, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i, kv in enumerate(kv_series)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "crossed the high watermark" in result.output
        assert "No adjustment needed" not in result.output

    def test_reconcile_rising_wording_reports_consecutive_streak(self, tmp_path):
        """Regression: the CLI breach count must be labeled as the consecutive count up to the latest window, not a share of all windows.

        Across 20 windows KV is 95% in the first, 92% in the last and 50% otherwise; the error rate is 60% in
        the first, 6% in the last and 0 otherwise: both have 2 breaching windows but only 1 consecutive up
        to the latest. The old text printed "1 of 20 windows breached" and "(1 window breached)", reading as
        if only 1 of 20 windows breached, which does not match the facts.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        records = []
        for i in range(20):
            kv = 0.95 if i == 0 else (0.92 if i == 19 else 0.50)
            rate = 0.60 if i == 0 else (0.06 if i == 19 else 0.0)
            records.append(
                "{"
                f'"timestamp": "2026-06-20T{10 + i // 12}:{(i * 5) % 60:02d}:00Z", '
                '"request_rate": 1.0, "queue_depth": 0, '
                '"p95_ttft_ms": 100, "p95_itl_ms": 10, '
                f'"gpu_utilization": 0.5, "kv_cache_utilization": {kv}, '
                f'"oom_count": 0, "error_rate": {rate}'
                "}"
            )
        telemetry.write_text("\n".join(records) + "\n")
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        streak_phrase = "20 windows total, 1 consecutive above the threshold up to the latest"
        assert result.output.count(streak_phrase) == 1, result.output
        assert (
            result.output.count("20 windows total, 1 consecutive above the line up to the latest") == 1
        ), result.output
        assert "20 windows crossed" not in result.output
        assert "1 window crossed" not in result.output

    def test_low_util_suppressed_by_kv_is_not_masked(self, capsys):
        """Regression: the CLI and report unresolved-signal scopes must agree (a KV-blocked scale-down must also be disclosed).

        This signal was only added to the reconcile report; the CLI judgment and output both missed it:
        during Elevated error rate the CLI still printed "Latency metrics are normal", and with no action it
        printed "No adjustment needed: the current deployment is within acceptable parameters", while the report explicitly said "the scale-down was suppressed by KV".
        """
        summary = {
            "low_util_blocked_by_kv": {
                "latest_kv": 0.92,
                "avg_kv": 0.90,
                "projected_kv": 1.84,
                "replicas": 2,
                "windows": 6,
            },
            "error_rate_elevated": True,
            "errors": {"avg_error_rate": 0.30},
        }
        assert _has_unresolved_non_error_signal(summary) is True
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "to 1 replica(s)" in out
        assert "184%" in out
        assert "Latency metrics are normal" not in out

    def test_unresolved_signal_percentages_keep_precision_above_thresholds(self, capsys):
        """Regression: percentages in the CLI summary must not round a just-breached value into the threshold itself.

        The report layer fixed the :.0% precision issue, but the CLI still printed 5.04% as "mean 5%" and
        "The latest window's error rate 5% already exceeds the 5% healthy threshold", equally self-contradictory.
        """
        summary = {
            "error_rate_elevated": True,
            "errors": {"avg_error_rate": 0.0504},
            "error_rate_rising": {
                "latest_error_rate": 0.0504,
                "threshold": 0.05,
                "avg_error_rate": 0.045,
                "windows": 20,
                "windows_above": 1,
            },
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "Elevated error rate (mean 5.04%)" in out
        assert "Elevated error rate (mean 5.04%)" in out
        assert "20-window average is only 4.5%" in out
        assert "mean 5%)" not in out

    def test_error_average_precision_near_health_threshold(self, capsys):
        """Regression: the CLI mean notice flattened both 5.0004% and 4.99996% into the threshold "5%".

        Elevated branch: 5.0004% printed as "mean 5%", equating a just-breached value with exactly 5%.
        Rising branch: the mean 4.99996% is below the threshold yet printed as "mean only 5%",
        matching the adjacent "5% healthy threshold", making "only" groundless. Both spots now keep the necessary decimals against the threshold as reference.
        """
        elevated = {
            "error_rate_elevated": True,
            "errors": {"avg_error_rate": 0.050004},
            "pending_ttft_violations": 1,
        }
        assert _echo_unresolved_signals(elevated, has_actions=False) is True
        out = capsys.readouterr().out
        assert "Elevated error rate (mean 5.0004%)" in out
        assert "Elevated error rate (mean 5%)" not in out

        rising = {
            "error_rate_rising": {
                "latest_error_rate": 0.06,
                "threshold": 0.05,
                "avg_error_rate": 0.0499996,
                "windows": 20,
                "windows_above": 1,
            },
        }
        assert _echo_unresolved_signals(rising, has_actions=False) is True
        out = capsys.readouterr().out
        assert "20-window average is only 4.99996%" in out
        assert "20-window average is only 5%" not in out

    def test_scale_up_selected_does_not_emit_scale_down_shortfall_warning(self, tmp_path):
        """Regression: when scale-up and scale-down candidates are generated in the same round, a selected scale-up must not carry the scale-down headroom warning.

        Replicas 2, TP2, capacity headroom 21%, GPUs at 20% for 6 consecutive windows but TTFT 1500ms
        breaching: the proportional TTFT scale-up candidate (2->4) ranks before the low-load scale-down (2->1) and is
        selected, yet the old implementation wrote scale_down_capacity_shortfall into the analysis
        when generating the scale-down candidate, so the CLI and report gave "scale_replicas 2 -> 3"
        while also writing "the scale-down would push headroom below the floor / The scale-down above is justified"; the projection is now disclosed only when that action is actually selected.
        is justified". The capacity projection is now disclosed only when that scale-down action
        """
        plan_out = tmp_path / "plan"
        assert CliRunner().invoke(main, _plan_args(str(plan_out))).exit_code == 0
        plan_file = plan_out / "deployment_plan.yaml"
        plan_data = yaml.safe_load(plan_file.read_text(encoding="utf-8"))
        plan_data.update(
            replicas=2,
            tensor_parallel=2,
            estimated_capacity_headroom=0.21,
            planned_peak_rps=1.0,
            planned_avg_rps=0.5,
        )
        plan_file.write_text(yaml.safe_dump(plan_data), encoding="utf-8")
        rows = [
            {
                "timestamp": f"2026-06-20T10:{i * 5:02d}:00Z",
                "request_rate": 0.1,
                "queue_depth": 1,
                "p95_ttft_ms": 1500,
                "p95_itl_ms": 10,
                "gpu_utilization": 0.2,
                "kv_cache_utilization": 0.4,
                "oom_count": 0,
                "error_rate": 0.0,
            }
            for i in range(6)
        ]
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        out = tmp_path / "recon"
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_file),
                "--telemetry",
                str(telemetry),
                "--output",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Suggested action: scale_replicas" in result.output
        assert "replicas 2 -> 4" in result.output
        assert "push the capacity headroom below the declared minimum" not in result.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "Scale-down drops capacity headroom below the declared minimum" not in log

    def test_scale_down_capacity_shortfall_is_reported_in_summary(self, capsys):
        """Regression: when a scale-down pushes capacity headroom below the declared minimum, the terminal summary must state the projection.

        A summary that only says "GPU util is low, scale down" makes cost optimization look lossless: the
        same plan collapses headroom from 21% to -58% at the planned peak, which passed the gate at 2 replicas.
        """
        summary = {
            "scale_down_capacity_shortfall": {
                "replicas": 2,
                "target_replicas": 1,
                "planned_headroom": 0.21,
                "projected_headroom": -0.58,
                "minimum_headroom": 0.20,
            },
        }
        assert _has_unresolved_non_error_signal(summary) is True
        assert _echo_unresolved_signals(summary, has_actions=True) is True
        out = capsys.readouterr().out
        assert "push the capacity headroom below the declared minimum" in out
        assert "-58%" in out
        assert "re-run plan" in out

    def test_reconcile_flags_scale_down_below_capacity_floor(self, tmp_path):
        """Regression: end-to-end confirm that both the scale-down summary and report disclose the capacity cost (edge-of-the-line plan)."""
        plan_out = tmp_path / "plan"
        args = _plan_args(str(plan_out))
        assert CliRunner().invoke(main, args).exit_code == 0
        plan_file = plan_out / "deployment_plan.yaml"
        plan_data = yaml.safe_load(plan_file.read_text(encoding="utf-8"))
        plan_data["replicas"] = 2
        plan_data["estimated_capacity_headroom"] = 0.21
        plan_data["gpu_pool_capacity"] = 8
        plan_file.write_text(yaml.safe_dump(plan_data, sort_keys=False), encoding="utf-8")
        telemetry = tmp_path / "idle.jsonl"
        telemetry.write_text(
            "\n".join(
                json.dumps(
                    {
                        "timestamp": f"2026-01-01T00:{i * 5:02d}:00Z",
                        "request_rate": 0.3,
                        "queue_depth": 0,
                        "p95_ttft_ms": 250.0,
                        "p95_itl_ms": 12.0,
                        "gpu_utilization": 0.15,
                        "kv_cache_utilization": 0.30,
                        "oom_count": 0,
                        "error_rate": 0.0,
                    }
                )
                for i in range(6)
            )
            + "\n",
            encoding="utf-8",
        )
        out = tmp_path / "recon"
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_file),
                "--telemetry",
                str(telemetry),
                "--output",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "scale_replicas replicas 2 -> 1" in result.output
        assert "push the capacity headroom below the declared minimum" in result.output
        assert "-58%" in result.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "Scale-down drops capacity headroom below the declared minimum" in log

        # control: with ample headroom the scale-down stays as-is, without the capacity-cost notice
        plan_data["estimated_capacity_headroom"] = 0.92
        plan_file.write_text(yaml.safe_dump(plan_data, sort_keys=False), encoding="utf-8")
        out2 = tmp_path / "recon2"
        result2 = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_file),
                "--telemetry",
                str(telemetry),
                "--output",
                str(out2),
            ],
        )
        assert result2.exit_code == 0, result2.output
        assert "scale_replicas replicas 2 -> 1" in result2.output
        assert "push the capacity headroom below the declared minimum" not in result2.output

    def test_cooldown_notice_discloses_suppressed_action(self, capsys):
        """Regression: the CLI cooldown notice must agree with decision_log and name the suppressed suggestion.

        decision_log gained the "Suppressed suggestion: ..." disclosure, but the CLI notice was not
        synchronized: operators only saw "a signal requiring adjustment was detected" without knowing whether the suppressed action was a scale-up or batch reduction, and by how much.
        whether the suppressed action was a scale-up or a batch reduction, and by how much.
        """
        summary = {
            "cooldown_blocked": True,
            "cooldown_blocked_action": {
                "action": "scale_replicas",
                "field": "replicas",
                "from_value": 1,
                "to_value": 2,
            },
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "cooldown is still active" in out
        assert "scale_replicas" in out
        assert "replicas 1 -> 2" in out

    def test_cooldown_notice_discloses_trigger_reason(self, capsys):
        """Regression: the CLI cooldown notice must carry the trigger reason, consistent with decision_log's Trigger.

        OOM has no pending_* fallback disclosure; with only "a signal was suppressed", readers cannot tell whether OOM (needs an immediate manual pool change) or an ordinary scale-down (can wait) was suppressed.
        cannot tell whether OOM (needs an immediate manual pool change) or an ordinary scale-down (can wait)
        """
        summary = {
            "cooldown_blocked": True,
            "cooldown_blocked_action": {
                "action": "change_gpu_pool",
                "field": "gpu_pool",
                "from_value": "h800-sxm",
                "to_value": "",
                "reason": "OOM detected (10 events in the last 5 windows)",
            },
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "cooldown is still active" in out
        assert "(target pool requires manual selection)" in out
        assert "(trigger: OOM detected (10 events in the last 5 windows))" in out

    def test_cooldown_notice_without_action_detail(self, capsys):
        """Control: an old artifact summary without cooldown_blocked_action must not trigger a missing-key error."""
        summary = {"cooldown_blocked": True}
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "cooldown is still active" in out
        assert "suppressed suggestion" not in out

    def test_unaddressed_latency_notice_after_action(self, capsys):
        """Regression: when the action targets memory/cost, the CLI must still call out
        the unaddressed latency breach.

        Observed in practice: 6 windows of TTFT 1600ms (threshold 800ms) + ITL 80ms +
        KV 97% + 12 OOMs, and the CLI printed only change_kv_cache_dtype; without this
        notice, terminal readers would believe the latency issue is resolved once the
        dtype is switched.
        """
        summary = {
            "unaddressed_ttft_violations": {
                "windows": 6,
                "latest_ms": 1600,
                "threshold_ms": 800,
                "action": "change_kv_cache_dtype",
            }
        }
        assert _echo_unresolved_signals(summary, has_actions=True) is True
        out = capsys.readouterr().out
        assert "violated the TTFT SLO for 6 consecutive windows" in out
        assert "1600ms > threshold 800ms" in out
        assert "change_kv_cache_dtype" in out
        assert "does not address this latency violation" in out

    def test_unaddressed_latency_notice_keeps_boundary_precision(self, capsys):
        """Regression: measured 800.4ms > threshold 800ms must not print as
        "800ms > threshold 800ms".

        Breach detection uses raw floats while the terminal rounds via :.0f; within
        1ms above the threshold the reader sees a self-contradictory warning (both
        numbers identical yet calling it a breach).
        """
        summary = {
            "unaddressed_ttft_violations": {
                "windows": 3,
                "latest_ms": 800.4,
                "threshold_ms": 800,
                "action": "change_kv_cache_dtype",
            }
        }
        assert _echo_unresolved_signals(summary, has_actions=True) is True
        out = capsys.readouterr().out
        assert "800.4ms > threshold 800ms" in out
        assert "800ms > threshold 800ms" not in out

    def test_unaddressed_latency_notice_when_action_mitigates_queueing(self, capsys):
        """Regression: when an action incidentally reduces queueing but was not chosen
        for latency, wording must distinguish "not addressed" from "tier-agnostic".

        Observed in practice: KV 97%, TTFT 1600ms for 6 consecutive windows, and the
        only action is adjust_max_num_seqs 64 -> 48; calling it "targets memory pressure
        and does not address latency" is wrong (reducing batch size does reduce
        queueing), and silence is even worse (a 2x breach leaves no trace in artifacts).
        """
        summary = {
            "unaddressed_ttft_violations": {
                "windows": 6,
                "latest_ms": 1600,
                "threshold_ms": 800,
                "action": "adjust_max_num_seqs",
                "mitigating": True,
            }
        }
        assert _echo_unresolved_signals(summary, has_actions=True) is True
        out = capsys.readouterr().out
        assert "violated the TTFT SLO for 6 consecutive windows" in out
        assert "was not sized for this SLO" in out
        assert "it serves another signal and only incidentally lowers queueing" in out
        assert "re-test the metric after execution" in out
        assert "does not address this latency violation" not in out

    def test_unaddressed_latency_key_in_unresolved_key_set(self):
        """Regression: new keys must enter UNRESOLVED_SIGNAL_KEYS, otherwise the "healthy" premise check misses them."""
        from autopilot.reporter.reconcile_reporter import UNRESOLVED_SIGNAL_KEYS

        assert "unaddressed_ttft_violations" in UNRESOLVED_SIGNAL_KEYS
        assert "unaddressed_itl_violations" in UNRESOLVED_SIGNAL_KEYS

    def test_unresolved_signal_key_sets_match_reporter(self):
        """Regression: the CLI and reporter unresolved-signal key sets must come from the
        same constant.

        When each side writes its own key list, adding a new signal key and missing one
        side splits the two outputs (round 783 CLI missing the cooldown_blocked_action
        detail is exactly this class of omission). The key set is now exported by the
        reporter, and this test locks in "the imported one is the reporter-defined one".
        """
        from autopilot.reporter.reconcile_reporter import UNRESOLVED_SIGNAL_KEYS

        assert "cooldown_blocked" in UNRESOLVED_SIGNAL_KEYS
        assert "kv_high_unactionable" in UNRESOLVED_SIGNAL_KEYS
        assert "load_beyond_plan" in UNRESOLVED_SIGNAL_KEYS
        assert "kv_dtype_quality_blocked" in UNRESOLVED_SIGNAL_KEYS
        # equivalent to the reporter-side function: when any key hits, both judge True
        summary = {k: {"x": 1} for k in UNRESOLVED_SIGNAL_KEYS}
        assert _has_unresolved_non_error_signal(summary) is True

    def test_quality_blocked_kv_notice(self, capsys):
        """Regression: when the fp8 switch is blocked by the quality constraint, the CLI
        must disclose it rather than say "No adjustment needed".

        On the plan side the 0.999 constraint never recommends fp8; reconcile is
        blocked by the same constraint and ends with zero actions: the CLI previously
        printed "No adjustment needed: the current deployment is within acceptable
        parameters", misreporting the elevated-KV capacity signal as healthy.
        """
        summary = {
            "kv_dtype_quality_blocked": {
                "minimum_quality_retention": 0.999,
                "fp8_quality_retention": 0.998,
            },
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "quality constraint" in out
        assert "0.999" in out
        assert "No adjustment needed" not in out

    def test_reconcile_error_rate_does_not_mask_kv_risk(self, tmp_path):
        """Regression: during Elevated error rate the "KV high with no automatic
        mitigation" capacity risk must not be swallowed.

        The two are independent notices: previously chained with elif, the error-rate
        branch swallowed the whole KV 92% capacity risk, so operators saw only
        "investigate the error rate" and missed the imminent-OOM signal.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 15.0, "queue_depth": 3, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.92, '
                '"oom_count": 0, "error_rate": 0.4'
                "}"
                for i in range(3)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "error rate" in result.output
        assert "KV cache utilization is persistently high" in result.output
        assert "within acceptable parameters" not in result.output

    def test_reconcile_low_util_unactionable_reports_not_healthy(self, tmp_path):
        """Regression: low GPU utilization with replicas already at 1 must not report
        "within acceptable parameters".

        After the scale-down candidates were skipped by the replicas>1 guard, the old
        implementation emitted zero actions and zero flags, and the output layer
        misreported the "utilization <25% for 5 windows" cost signal as "the deployment is
        within acceptable parameters".
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 1.0, "queue_depth": 0, '
                '"p95_ttft_ms": 100, "p95_itl_ms": 10, '
                '"gpu_utilization": 0.05, "kv_cache_utilization": 0.10, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(5)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "cannot be scaled down further" in result.output
        assert "within acceptable parameters" not in result.output
        # single replica already gives the exact reason; do not append a guess list "might be cooldown/error-rate gate/KV projection"
        # the guess-style notice: the real cause is not in the guess list, which is both redundant and misleading.
        assert "please check the cause" not in result.output

    def test_reconcile_discloses_plan_over_capacity(self, tmp_path):
        """Regression: when the plan itself exceeds the GPU limit, the CLI must not report only "within acceptable parameters"."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        plan_path = plan_out / "deployment_plan.yaml"
        # manually change replicas to 3: 3 x TP4 = 12 GPUs > pool capacity 8 cards, the plan itself does not fit
        plan_path.write_text(
            plan_path.read_text().replace("\nreplicas: 1\n", "\nreplicas: 3\n")
        )
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 0.4, "queue_depth": 0, '
                '"p95_ttft_ms": 300, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.55, "kv_cache_utilization": 0.45, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(6)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_path),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "exceeds the GPU limit" in result.output
        assert "12 GPUs" in result.output
        assert "current deployment is within" not in result.output

    def test_reconcile_low_util_with_oom_does_not_advise_smaller_pool(self, tmp_path):
        """Regression: when OOM and low utilization appear in the same cycle, the recommendation direction must not contradict itself.

        OOM triggers the primary recommendation "move to a larger-memory pool" (here MAY_NUM_SEQS is
        already at the floor, so change_gpu_pool), while the low-utilization text still writes "move to a
        smaller pool to save money" — two opposite suggestions on the same screen, leaving operators unable to tell which direction to take.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 0.4, "queue_depth": 5, '
                '"p95_ttft_ms": 500, "p95_itl_ms": 30, '
                '"gpu_utilization": 0.10, "kv_cache_utilization": 0.60, '
                '"oom_count": 2, "error_rate": 0.001'
                "}"
                for i in range(6)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "memory pressure" in result.output
        assert "for cost savings, manually evaluate moving to a smaller GPU pool" not in result.output

    def test_reconcile_low_util_with_historical_oom_not_called_current_pressure(
        self, tmp_path
    ):
        """Regression: historical OOMs that only occurred in early windows must not be described as "this cycle shows memory pressure"."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T{10 + i * 5 // 60:02d}:{i * 5 % 60:02d}:00Z", '
                '"request_rate": 1.0, "queue_depth": 0, '
                '"p95_ttft_ms": 100, "p95_itl_ms": 10, '
                '"gpu_utilization": 0.05, "kv_cache_utilization": 0.10, '
                f'"oom_count": {2 if i == 2 else 0}, "error_rate": 0.001'
                "}"
                for i in range(20)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "cannot be scaled down further" in result.output
        assert "for cost savings, manually evaluate moving to a smaller GPU pool" in result.output
        assert "this cycle shows memory pressure" not in result.output
        assert "OOM events occurred earlier in this batch of windows" in result.output

    def test_reconcile_low_util_with_actionable_kv_high_does_not_advise_smaller_pool(
        self, tmp_path
    ):
        """Regression: when KV-high has already triggered a dtype switch, the low-utilization notice must not suggest a smaller GPU pool."""
        import yaml

        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        plan_file = plan_out / "deployment_plan.yaml"
        data = yaml.safe_load(plan_file.read_text())
        data["replicas"] = 1
        data["precision"] = "bf16"
        data["kv_cache_dtype"] = "auto"
        plan_file.write_text(yaml.safe_dump(data, allow_unicode=True))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 1.0, "queue_depth": 0, '
                '"p95_ttft_ms": 100, "p95_itl_ms": 10, '
                '"gpu_utilization": 0.10, "kv_cache_utilization": 0.92, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(6)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_file),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "change_kv_cache_dtype" in result.output
        assert "this cycle shows memory pressure" in result.output
        assert "for cost savings, manually evaluate moving to a smaller GPU pool" not in result.output

    def test_reconcile_low_util_with_kv_rising_does_not_advise_smaller_pool(
        self, tmp_path
    ):
        """Regression: when KV breaches in the latest window, the low-utilization notice
        must not suggest a smaller pool.

        Same root cause as the OOM scenario: kv_high_rising already warns "move to a
        larger-memory pool"; if the low-utilization branch still prints "move to a
        smaller GPU pool", the terminal shows two opposite suggestions at once.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 1.0, "queue_depth": 0, '
                '"p95_ttft_ms": 100, "p95_itl_ms": 10, '
                '"gpu_utilization": 0.10, '
                f'"kv_cache_utilization": {0.60 if i < 4 else 0.92}, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(5)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "move to a larger-memory pool" in result.output
        assert "this cycle shows memory pressure" in result.output
        assert "for cost savings, manually evaluate moving to a smaller GPU pool" not in result.output

    def test_verbose_flag_adjusts_log_level(self, tmp_path):
        """With -vv the log level is DEBUG (covers the verbose branch)."""
        result = CliRunner().invoke(main, ["-vv", *_plan_args(str(tmp_path / "p"))])
        assert result.exit_code == 0, result.output

    def test_reconcile_warns_on_default_slo_thresholds(self, tmp_path):
        """Regression: without --slo and without a plan slo_snapshot, the CLI must warn
        that built-in default thresholds are in use.

        Otherwise it silently judges "SLO violation" against an assumed 800/45ms and
        gives wrong recommendations for deployments whose real SLO is looser.
        """
        import yaml

        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        plan_file = plan_out / "deployment_plan.yaml"
        data = yaml.safe_load(plan_file.read_text())
        data.pop("slo_snapshot", None)  # simulate a plan missing its snapshot
        plan_file.write_text(yaml.safe_dump(data, allow_unicode=True))
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "\n".join(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                '"request_rate": 15.0, "queue_depth": 3, '
                '"p95_ttft_ms": 1500, "p95_itl_ms": 20, '
                '"gpu_utilization": 0.5, "kv_cache_utilization": 0.5, '
                '"oom_count": 0, "error_rate": 0.001'
                "}"
                for i in range(3)
            )
            + "\n"
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_file),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "built-in default thresholds" in result.output
        # the numbers in the message must come from the same constants in models/slo.py, not a hand-copied copy
        assert (
            f" (TTFT {DEFAULT_P95_TTFT_MS:g}ms / ITL {DEFAULT_P95_ITL_MS:g}ms)"
            in result.output
        )

    def test_plan_records_assumed_constraints_for_reconcile(self, tmp_path):
        """Regression: thresholds that slo.yaml does not declare must carry their
        provenance to reconcile via the plan artifacts.

        plan already warns at the terminal "slo.yaml does not declare P95 ITL", but in
        deployment_plan.yaml the slo_snapshot is indistinguishable from an explicit
        declaration, so reconcile can only write "source: plan snapshot
        (deployment_plan.yaml)" and judge breaches against the built-in default 45ms
        as if the user had declared it.
        """
        slo = tmp_path / "slo.yaml"
        slo.write_text(
            "objective:\n"
            "  primary: minimize_hourly_cost\n"
            "constraints:\n"
            "  p95_ttft_ms: 800\n",
            encoding="utf-8",
        )
        out = tmp_path / "plan"
        args = _plan_args(str(out))
        args[args.index("--slo") + 1] = str(slo)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        plan_text = (out / "deployment_plan.yaml").read_text(encoding="utf-8")
        assert "slo_assumed_constraints:" in plan_text
        assumed_line = plan_text.split("slo_assumed_constraints:", 1)[1].split(
            "\n", 2
        )[1]
        assert "p95_itl_ms" in assumed_line
        assert "p95_ttft_ms" not in assumed_line

        recon = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert recon.exit_code == 0, recon.output
        assert "were never declared" in recon.output
        assert "⚠️" in recon.output
        log = (tmp_path / "recon" / "decision_log.md").read_text(encoding="utf-8")
        assert "Thresholds assumed, never declared" in log
        assert f"p95 ITL {DEFAULT_P95_ITL_MS:g}ms (built-in default from the plan snapshot)" in log

    def test_complete_slo_plan_not_flagged_as_assumed(self, tmp_path):
        """Control: a slo.yaml with all six entries must not carry slo_assumed_constraints and must not false-alarm."""
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        plan_text = (out / "deployment_plan.yaml").read_text(encoding="utf-8")
        assert "slo_assumed_constraints" not in plan_text

        recon = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert recon.exit_code == 0, recon.output
        assert "never declared by anyone" not in recon.output
        log = (tmp_path / "recon" / "decision_log.md").read_text(encoding="utf-8")
        assert "Thresholds assumed, never declared" not in log

    def test_reconcile_no_default_warning_with_snapshot(self, tmp_path):
        """Control: with a plan carrying slo_snapshot, the default-threshold warning must not appear."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "built-in default thresholds" not in result.output

    def test_reconcile_echoes_applied_thresholds_and_snapshot_source(self, tmp_path):
        """Regression: the terminal summary must give both the effective threshold and
        the threshold origin.

        Without the threshold, the "SLO violation" verdicts in decision_log/summary
        cannot be reviewed; a snapshot of 800ms and an explicit --slo of 2000ms lead to
        opposite conclusions on the same telemetry.
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Thresholds: p95 TTFT ≤ 800ms / p95 ITL ≤ 45ms" in result.output
        assert "source: plan snapshot (deployment_plan.yaml)" in result.output

    def test_reconcile_echoes_explicit_slo_thresholds(self, tmp_path):
        """Regression: with an explicit --slo, the summary must show that file thresholds and a non-snapshot source."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        slo = tmp_path / "loose_slo.yaml"
        slo.write_text(
            "objective:\n"
            "  primary: minimize_hourly_cost\n"
            "  secondary: maximize_goodput\n"
            "constraints:\n"
            "  p95_ttft_ms: 2000\n"
            "  p95_itl_ms: 60\n",
            encoding="utf-8",
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--slo",
                str(slo),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Thresholds: p95 TTFT ≤ 2000ms / p95 ITL ≤ 60ms" in result.output
        assert "source: explicit --slo file" in result.output

    def _write_plan(self, tmp_path, *, slo_snapshot: str | None, itl_ms: float):
        """Write a minimal plan (optional slo_snapshot) plus 5 windows of telemetry."""
        plan = tmp_path / "plan.yaml"
        text = (
            "gpu_pool: h800-sxm\n"
            "gpu_type: H800-80GB\n"
            "backend: vllm\n"
            "replicas: 2\n"
            "tensor_parallel: 1\n"
            "pipeline_parallel: 1\n"
            "precision: bf16\n"
            "kv_cache_dtype: bf16\n"
            "max_num_seqs: 8\n"
            "max_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\n"
            "enable_chunked_prefill: false\n"
        )
        if slo_snapshot is not None:
            text += slo_snapshot
        plan.write_text(text, encoding="utf-8")
        telemetry = tmp_path / "telemetry.jsonl"
        rows = [
            "{"
            f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
            '"request_rate": 8.0, "queue_depth": 6, '
            f'"p95_ttft_ms": 300, "p95_itl_ms": {itl_ms}, '
            '"gpu_utilization": 0.6, "kv_cache_utilization": 0.5, '
            '"oom_count": 0, "error_rate": 0.0'
            "}"
            for i in range(5)
        ]
        telemetry.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return plan, telemetry

    _SNAPSHOT = (
        "slo_snapshot:\n"
        "  objective: {primary: minimize_hourly_cost, secondary: maximize_goodput}\n"
        "  constraints:\n"
        "    p95_ttft_ms: 800\n"
        "    p95_itl_ms: 30\n"
        "    p99_e2e_ms: 8000\n"
        "    minimum_quality_retention: 0.99\n"
        "    minimum_capacity_headroom: 0.20\n"
        "    maximum_gpu_count: 8\n"
    )

    def test_partial_slo_keeps_snapshot_threshold(self, tmp_path):
        """Regression: an --slo that only sets p95_ttft_ms must not reset the ITL threshold
        to the built-in default 45ms.

        The snapshot has ITL=30ms and the measured 40ms is a real violation; if a partial
        override resets ITL to the built-in default 45ms, the same telemetry is judged
        "within acceptable parameters" and the scale-up recommendation disappears.
        """
        plan, telemetry = self._write_plan(tmp_path, slo_snapshot=self._SNAPSHOT, itl_ms=40)
        slo = tmp_path / "partial_slo.yaml"
        slo.write_text(
            "objective:\n"
            "  primary: minimize_hourly_cost\n"
            "constraints:\n"
            "  p95_ttft_ms: 800\n",
            encoding="utf-8",
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan),
                "--telemetry",
                str(telemetry),
                "--slo",
                str(slo),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        # the effective threshold must be "the file TTFT + the snapshot ITL", not the built-in default 45ms
        assert "Thresholds: p95 TTFT ≤ 800ms / p95 ITL ≤ 30ms" in result.output
        assert f"ITL ≤ {DEFAULT_P95_ITL_MS:g}ms" not in result.output
        # the decision must follow: 40ms > 30ms for 5 consecutive windows, an action is required
        assert "within acceptable parameters" not in result.output

    def test_partial_slo_discloses_inherited_threshold(self, tmp_path):
        """Inherited thresholds must be labeled with their source: they cannot count as "declared by this --slo file"."""
        plan, telemetry = self._write_plan(tmp_path, slo_snapshot=self._SNAPSHOT, itl_ms=20)
        slo = tmp_path / "partial_slo.yaml"
        slo.write_text(
            "objective:\n"
            "  primary: minimize_hourly_cost\n"
            "constraints:\n"
            "  p95_ttft_ms: 900\n",
            encoding="utf-8",
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan),
                "--telemetry",
                str(telemetry),
                "--slo",
                str(slo),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "--slo file does not declare p95 ITL (inherited plan snapshot's 30ms)" in result.output
        assert "plan snapshot" in result.output and "30ms" in result.output
        log = (tmp_path / "recon" / "decision_log.md").read_text(encoding="utf-8")
        assert "Thresholds not set by `--slo`" in log
        assert "p95 ITL 30ms (plan snapshot (deployment_plan.yaml))" in log

    def test_partial_slo_without_snapshot_warns_on_assumed_threshold(self, tmp_path):
        """Without a snapshot, the remaining thresholds of a partial --slo come from built-in defaults and must be disclosed as warnings."""
        plan, telemetry = self._write_plan(tmp_path, slo_snapshot=None, itl_ms=20)
        slo = tmp_path / "partial_slo.yaml"
        slo.write_text(
            "objective:\n"
            "  primary: minimize_hourly_cost\n"
            "constraints:\n"
            "  p95_ttft_ms: 900\n",
            encoding="utf-8",
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan),
                "--telemetry",
                str(telemetry),
                "--slo",
                str(slo),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert f"p95 ITL ≤ {DEFAULT_P95_ITL_MS:g}ms" in result.output
        assert "⚠️" in result.output
        assert "built-in default, never declared" in result.output

    def test_partial_slo_without_snapshot_ignores_stale_assumed_list(self, tmp_path):
        """Regression: when the snapshot is missing/corrupted, a leftover
        slo_assumed_constraints must not impersonate a snapshot source.

        The fallback is built-in default thresholds; the old implementation still
        labeled the source snapshot_assumed from the assumed list, and the terminal and
        decision_log wrote "inherited plan snapshot 45ms" — contradicting the fact that
        the plan snapshot does not exist at all.
        """
        plan, telemetry = self._write_plan(
            tmp_path, slo_snapshot=None, itl_ms=20
        )
        plan.write_text(
            plan.read_text(encoding="utf-8")
            + "slo_assumed_constraints:\n  - p95_itl_ms\n",
            encoding="utf-8",
        )
        slo = tmp_path / "partial_slo.yaml"
        slo.write_text(
            "objective:\n"
            "  primary: minimize_hourly_cost\n"
            "constraints:\n"
            "  p95_ttft_ms: 900\n",
            encoding="utf-8",
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan),
                "--telemetry",
                str(telemetry),
                "--slo",
                str(slo),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert (
            f"p95 ITL = {DEFAULT_P95_ITL_MS:g}ms (built-in default, never declared)"
            in result.output
        )
        assert "built-in default inherited via the snapshot; slo.yaml never declared it" not in result.output
        log = (tmp_path / "recon" / "decision_log.md").read_text(encoding="utf-8")
        assert f"p95 ITL {DEFAULT_P95_ITL_MS:g}ms (built-in default)" in log
        assert "(built-in default from the plan snapshot)" not in log
        assert (
            "inherited from the plan snapshot or built-in defaults"
            in log
        )
        assert "inherited from the plan rather than" not in log

    def test_corrupt_state_file_warns_instead_of_silently_dropping_cooldown(
        self, tmp_path
    ):
        """Regression: when reconcile_state.json cannot be read, the terminal must state
        that the cooldown does not take effect this cycle.

        It was previously silently treated as "no history": after the state file was
        truncated or a field changed type, the scale-up just performed would be
        immediately repeated while the terminal and artifacts both showed "first
        adjustment".
        """
        plan, telemetry = self._write_plan(
            tmp_path, slo_snapshot=self._SNAPSHOT, itl_ms=40
        )
        out = tmp_path / "recon"
        out.mkdir()
        (out / "reconcile_state.json").write_text("{not json", encoding="utf-8")
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan),
                "--telemetry",
                str(telemetry),
                "--output",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "reconcile_state.json is unusable" in result.output
        assert "the cooldown does not apply this cycle" in result.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "Cooldown history unreadable" in log
        # control: on a first run (no state file) this warning must not appear
        fresh = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon_fresh"),
            ],
        )
        assert fresh.exit_code == 0, fresh.output
        assert "is unusable" not in fresh.output

    def test_duplicate_key_state_file_warns_duplicate_instead_of_last_wins(
        self, tmp_path
    ):
        """Regression: duplicate keys in the state file must warn explicitly; the last window must not be silently adopted."""
        plan, telemetry = self._write_plan(
            tmp_path, slo_snapshot=self._SNAPSHOT, itl_ms=40
        )
        out = tmp_path / "recon"
        out.mkdir()
        (out / "reconcile_state.json").write_text(
            '{"last_action_window": 12345, "last_action_window": 12346}',
            encoding="utf-8",
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan),
                "--telemetry",
                str(telemetry),
                "--output",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "reconcile_state.json is unusable" in result.output
        assert "the JSON contains duplicate keys" in result.output
        assert "the cooldown does not apply this cycle" in result.output


class TestCliErrors:
    """CLI input error handling."""

    def test_missing_required_option(self):
        result = CliRunner().invoke(main, ["plan"])
        assert result.exit_code != 0
        assert "Missing option" in result.output or "required" in result.output.lower()

    def test_nonexistent_input_file(self):
        result = CliRunner().invoke(
            main, ["plan", "--model", "/no/such/file.yaml"]
        )
        assert result.exit_code != 0

    def test_no_feasible_plan_reports_clean_error(self, tmp_path):
        """Verify: no feasible plan must give a clear error message, not a traceback."""
        import yaml

        cluster = yaml.safe_load((EYAMPLES / "cluster.yaml").read_text())
        # squeeze every pool down to 1GB so no precision fits the 32B model -> no feasible candidate
        for p in cluster["gpu_pools"]:
            p["memory_gb"] = 1.0
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(yaml.safe_dump(cluster))

        args = _plan_args(str(tmp_path / "plan"))
        # point --cluster at the shrunk-down cluster
        i = args.index("--cluster")
        args[i + 1] = str(cluster_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "Cannot generate any feasible deployment plan" in result.output
        # regression: "please check the constraints" alone is not enough; the elimination
        # distribution (did not fit in memory) is required, otherwise operators cannot
        # tell whether to change pools, add cards, or relax the SLO
        assert "evaluated" in result.output
        assert "did not fit in memory" in result.output
        # must not leak a traceback
        assert "Traceback" not in result.output

    def test_empty_profiles_reports_clear_error(self, tmp_path):
        """Regression: an empty profile file must error at the loading boundary, not
        silently degrade and later report "no feasible plan".

        Empty profiles do not error but make every lookup fall back to conservative
        default profiles, ultimately surfacing only as "Cannot generate any feasible
        deployment plan" — users would change pools/add cards, while the real fix is
        adding profiles.
        """
        profiles_path = tmp_path / "profiles.yaml"
        profiles_path.write_text("profiles: []\n")

        args = _plan_args(str(tmp_path / "plan"))
        i = args.index("--profiles")
        args[i + 1] = str(profiles_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "profiles must not be empty" in result.output
        assert "Traceback" not in result.output

    def test_empty_gpu_pools_reports_clear_error(self, tmp_path):
        """Regression: when cluster.yaml declares no pools at all, report "gpu_pools must
        not be empty".

        An empty list passes loading, but the candidate space is directly empty;
        previously the only output was "no feasible deployment plan can be generated",
        sending users off to relax the SLO or add memory, when the real fix is adding a
        GPU pool.
        """
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text("gpu_pools: []\n")

        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--cluster") + 1] = str(cluster_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "gpu_pools must not be empty" in result.output
        assert "Traceback" not in result.output

    def test_invalid_yaml_date_reports_file_path(self, tmp_path):
        """Regression: an invalid date scalar in YAML must report "failed to parse YAML"
        with the file path.

        Previously the ValueError raised by PyYAML during construction was not
        wrapped, and the CLI printed only "Error: month must be in 1..12", dropping the
        file path and error context.
        """
        model_path = tmp_path / "bad_model.yaml"
        model_path.write_text(
            (EYAMPLES / "model.yaml").read_text(encoding="utf-8").replace(
                "max_model_len: 32768", "max_model_len: 2024-13-45"
            ),
            encoding="utf-8",
        )

        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--model") + 1] = str(model_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "failed to parse YAML" in result.output
        assert str(model_path) in result.output
        assert "Traceback" not in result.output

    def test_empty_candidate_space_gets_actionable_hint(self, tmp_path):
        """Regression: when the precision intersection is empty and no combination is
        enumerated at all, the error must point at the input rather than the SLO.

        When the model supports bf16/fp8 but the backend only declares fp16, the
        candidate space is empty before pruning even starts and every per-item
        elimination count is 0; previously the only error was "Cannot generate any
        feasible deployment plan", giving no hint about what to change.
        """
        import yaml

        backends = yaml.safe_load((EYAMPLES / "backends.yaml").read_text())
        for spec in backends["backends"].values():
            spec["supported_precisions"] = ["fp16"]
        backends_path = tmp_path / "backends.yaml"
        backends_path.write_text(yaml.safe_dump(backends, allow_unicode=True))

        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--backends") + 1] = str(backends_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "the candidate space is empty" in result.output
        assert "supported_precisions" in result.output
        assert "Traceback" not in result.output

    def test_zero_token_traffic_reports_clear_error(self, tmp_path):
        """Regression: all-zero token traffic must report a clear localized diagnostic,
        not a bare pydantic validation error.

        The legal domain of input_tokens/output_tokens includes 0, and all-zero traffic
        can push the P99 context down to 0; the ge=1 check on kv_sizing_context_tokens
        previously crashed with "1 validation error for DeploymentPlan", leaving
        operators unable to see that the root cause is in the traffic token fields.
        """
        traffic_path = tmp_path / "traffic.jsonl"
        traffic_path.write_text(
            '{"timestamp_ms": 1735732800000, "input_tokens": 0, "output_tokens": 0}\n'
            '{"timestamp_ms": 1735732860000, "input_tokens": 0, "output_tokens": 0}\n'
        )

        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--traffic") + 1] = str(traffic_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "P99 context length is 0" in result.output
        assert "traffic.jsonl" in result.output
        assert "Traceback" not in result.output
        assert "validation error" not in result.output

    def test_no_solution_with_unknown_rps_span_points_at_traffic(self, tmp_path):
        """Regression: when "observation span is under 1 second" causes infeasibility,
        the error must point at the traffic, not at adding cards/profiles.

        When all records share one timestamp, the rate can only be assumed as
        "record count / 1 second": 50 same-instant requests read as 50 req/s, so almost
        every combination breaches the TTFT SLO and is judged infeasible. The old error
        only listed "did not fit in memory / TTFT exceeds SLO / add profiles first",
        sending operators off to add cards or switch pools, when the real fix is
        replacing the traffic with one of sufficient span — the report path already
        declares this assumption, but with no report to read when infeasible, it can
        only go into this error message.
        """
        records = "\n".join(
            '{"timestamp_ms": 1735732800000, "input_tokens": 800,'
            ' "output_tokens": 200}'
            for _ in range(50)
        )
        traffic_path = tmp_path / "traffic.jsonl"
        traffic_path.write_text(records + "\n")

        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--traffic") + 1] = str(traffic_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "Cannot generate any feasible deployment plan" in result.output
        assert "observation span is under 1 second" in result.output
        assert "record count / 1 second" in result.output
        assert "Traceback" not in result.output

    def test_unmatched_profiles_points_at_missing_calibration(self, tmp_path):
        """Regression: when no profile matches at all, the infeasibility error must state that conclusions rest on default profiles."""
        profiles_path = tmp_path / "profiles.yaml"
        profiles_path.write_text(
            "profiles:\n"
            "  - gpu_type: Ghost-GPU-0GB\n"
            "    backend: ghost-runtime\n"
            "    precision: bf16\n"
            "    tp: 4\n"
            "    maximum_prefill_tokens_per_second: 1000\n"
            "    maximum_decode_tokens_per_second: 100\n"
            "    base_ttft_ms: 1000\n"
            "    base_itl_ms: 100\n"
        )

        args = _plan_args(str(tmp_path / "plan"))
        i = args.index("--profiles")
        args[i + 1] = str(profiles_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "no available calibrated profile" in result.output
        assert "add profiles first" in result.output
        assert "Traceback" not in result.output

    def test_reconcile_invalid_plan_reports_clean_error(self, tmp_path):
        """Verify: invalid reconcile inputs must give a clear error, not a traceback."""
        bad_plan = tmp_path / "plan.yaml"
        bad_plan.write_text("gpu_pool: p\nreplicas: -5\n")
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(bad_plan),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        # the error prefix after Click wrapping
        assert "Error" in result.output or "validation" in result.output.lower()

    def test_plan_output_path_is_file_reports_clean_error(self, tmp_path):
        """Regression: --output pointing at an existing file must not crash with a FileExistsError traceback."""
        target = tmp_path / "afile"
        target.write_text("x")
        result = CliRunner().invoke(main, _plan_args(str(target)))
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        assert "not a directory" in result.output

    def test_reconcile_output_path_is_file_reports_clean_error(self, tmp_path):
        """Regression: the same clear error is required when reconcile --output points at a file."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        target = tmp_path / "afile"
        target.write_text("x")
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(target),
            ],
        )
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        assert "not a directory" in result.output

    def test_plan_unwritable_output_dir_reports_clean_error(self, tmp_path):
        """Regression: an unwritable output directory must not leak a PermissionError traceback."""
        import os
        import stat

        ro = tmp_path / "ro"
        ro.mkdir()
        ro.chmod(stat.S_IRUSR | stat.S_IXUSR)  # r-x, not writable
        try:
            if os.access(str(ro), os.W_OK):
                pytest.skip("running as root: permission bits do not take effect")
            result = CliRunner().invoke(main, _plan_args(str(ro / "out")))
            assert result.exit_code != 0
            assert "Traceback" not in result.output
            assert "Cannot create output directory" in result.output
        finally:
            ro.chmod(stat.S_IRWXU)

    def test_reconcile_unwritable_output_dir_reports_clean_error(self, tmp_path):
        """Regression: an unwritable reconcile output directory must give the same clear error."""
        import os
        import stat

        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        ro = tmp_path / "ro"
        ro.mkdir()
        ro.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            if os.access(str(ro), os.W_OK):
                pytest.skip("running as root: permission bits do not take effect")
            result = CliRunner().invoke(
                main,
                [
                    "reconcile",
                    "--plan",
                    str(plan_out / "deployment_plan.yaml"),
                    "--telemetry",
                    str(EYAMPLES / "telemetry.jsonl"),
                    "--output",
                    str(ro / "out"),
                ],
            )
            assert result.exit_code != 0
            assert "Traceback" not in result.output
            assert "Cannot create output directory" in result.output
        finally:
            ro.chmod(stat.S_IRWXU)

    def test_reconcile_state_path_is_directory_reports_clean_error(self, tmp_path):
        """Regression: reconcile_state.json externally created as a directory must not leak a traceback."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        recon = tmp_path / "recon"
        recon.mkdir()
        # use a directory as the state-file placeholder; scenario_1 telemetry triggers one action,
        # which reaches the save_last_action_window write branch.
        (recon / "reconcile_state.json").mkdir()
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(recon),
            ],
        )
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        assert "failed to write cross-cycle state file" in result.output


class TestCliReconcileOutput:
    """reconcile CLI output format."""

    def _write_inputs(self, tmp_path):
        plan = tmp_path / "plan.yaml"
        plan.write_text(
            "gpu_pool: h800-sxm\n"
            "gpu_type: H800-80GB\n"
            "backend: vllm\n"
            "replicas: 2\n"
            "tensor_parallel: 1\n"
            "pipeline_parallel: 1\n"
            "precision: bf16\n"
            "kv_cache_dtype: bf16\n"
            "max_num_seqs: 8\n"
            "max_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\n"
            "enable_chunked_prefill: false\n"
            "slo_snapshot:\n"
            "  objective: {primary: minimize_hourly_cost, secondary: maximize_goodput}\n"
            "  constraints:\n"
            "    p95_ttft_ms: 800\n"
            "    p95_itl_ms: 45\n"
            "    p99_e2e_ms: 8000\n"
            "    minimum_quality_retention: 0.99\n"
            "    minimum_capacity_headroom: 0.20\n"
            "    maximum_gpu_count: 2\n"
        )
        telemetry = tmp_path / "telemetry.jsonl"
        rows = []
        for i in range(5):
            rows.append(
                "{"
                f'"timestamp": "2026-06-20T10:{i * 5:02d}:00Z", '
                f'"request_rate": {1 + i * 3}, '
                f'"queue_depth": {5 + i * 10}, '
                '"p95_ttft_ms": 3000, "p95_itl_ms": 15, '
                '"gpu_utilization": 0.7, "kv_cache_utilization": 0.5, '
                '"oom_count": 0, "error_rate": 0.0'
                "}"
            )
        telemetry.write_text("\n".join(rows) + "\n")
        return plan, telemetry

    def test_change_gpu_pool_target_placeholder(self, tmp_path):
        """Regression: when change_gpu_pool to_value is empty, the CLI must not print "-> "."""
        plan, telemetry = self._write_inputs(tmp_path)
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "change_gpu_pool" in result.output
        assert "-> " not in result.output.replace("-> (target pool requires manual selection)", "")
        assert "(target pool requires manual selection)" in result.output

    def test_restart_required_action_is_flagged_in_summary(self, tmp_path):
        """Regression: restart-required actions must be explicitly called out as
        "restart required" in the terminal summary.

        change_gpu_pool / change_tp / change_precision are medium/high-risk actions
        with requires_restart=true. Previously the CLI printed only the risk level
        while decision_log.md carried the "Requires restart" note — the two outputs
        disagreed, and operators reading only the terminal could mistake it for an
        online hot update and execute it directly.
        """
        plan, telemetry = self._write_inputs(tmp_path)
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan),
                "--telemetry",
                str(telemetry),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "restart required" in result.output
        # the decision_log in the same output also carries the restart note; both outputs agree
        log = (tmp_path / "recon" / "decision_log.md").read_text(encoding="utf-8")
        assert "Requires restart" in log

    def test_scale_action_summary_has_no_restart_marker(self, tmp_path):
        """Control: a low-risk hot update (scale_replicas) must not show "restart required"."""
        plan_out = tmp_path / "plan"
        plan_result = CliRunner().invoke(
            main,
            [
                "plan",
                "--model", str(EYAMPLES / "model.yaml"),
                "--cluster", str(EYAMPLES / "cluster.yaml"),
                "--backends", str(EYAMPLES / "backends.yaml"),
                "--traffic", str(EYAMPLES / "traffic.jsonl"),
                "--profiles", str(EYAMPLES / "runtime_profiles.yaml"),
                "--slo", str(EYAMPLES / "slo.yaml"),
                "--output", str(plan_out),
            ],
        )
        assert plan_result.exit_code == 0, plan_result.output
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EYAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Suggested action" in result.output
        assert "restart required" not in result.output


class TestCliApplyCanary:
    """`autopilot apply --canary-steps` wiring."""

    def _write_inputs(self, tmp_path, replicas=1, to=4):
        plan = tmp_path / "deployment_plan.yaml"
        plan.write_text(
            "gpu_pool: h800-sxm\n"
            "gpu_type: H800-80GB\n"
            "backend: vllm\n"
            f"replicas: {replicas}\n"
            "tensor_parallel: 1\n"
            "pipeline_parallel: 1\n"
            "precision: bf16\n"
            "kv_cache_dtype: bf16\n"
            "max_num_seqs: 8\n"
            "max_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\n"
            "enable_chunked_prefill: false\n"
        )
        actions = tmp_path / "actions.json"
        actions.write_text(
            json.dumps(
                [
                    {
                        "action": "scale_replicas",
                        "field": "replicas",
                        "from_value": replicas,
                        "to_value": to,
                        "reason": "TTFT violations",
                        "confidence": 0.8,
                        "risk_level": "low",
                        "requires_restart": False,
                    }
                ]
            )
        )
        return plan, actions

    def test_canary_steps_writes_plan_in_stages(self, tmp_path):
        """--canary-steps 2 is wired through to the executor: the plan ends at
        the target and the log records the canary mode and final stage."""
        plan, actions = self._write_inputs(tmp_path)
        result = CliRunner().invoke(
            main,
            [
                "apply",
                "--plan", str(plan),
                "--actions", str(actions),
                "--output", str(tmp_path / "out"),
                "--canary-steps", "2",
            ],
        )
        assert result.exit_code == 0, result.output
        assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 4
        log = json.loads(
            (tmp_path / "out" / "apply_log.json").read_text(encoding="utf-8")
        )
        assert log["mode"] == "canary"
        assert log["canary_stage"] == "2/2"

    def test_canary_steps_rejected_below_one(self, tmp_path):
        """Negative: 0 stages is a user error, reported cleanly without a traceback."""
        plan, actions = self._write_inputs(tmp_path)
        result = CliRunner().invoke(
            main,
            [
                "apply",
                "--plan", str(plan),
                "--actions", str(actions),
                "--output", str(tmp_path / "out"),
                "--canary-steps", "0",
            ],
        )
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        # nothing may be written on a rejected invocation
        assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 1

    def test_default_apply_remains_single_stage(self, tmp_path):
        """Control: without the flag the historical single-write behavior and
        log format are unchanged."""
        plan, actions = self._write_inputs(tmp_path)
        result = CliRunner().invoke(
            main,
            [
                "apply",
                "--plan", str(plan),
                "--actions", str(actions),
                "--output", str(tmp_path / "out"),
            ],
        )
        assert result.exit_code == 0, result.output
        log = json.loads(
            (tmp_path / "out" / "apply_log.json").read_text(encoding="utf-8")
        )
        assert log["mode"] == "single"
        assert log["canary_steps"] == 1
        assert "canary_stage" not in log

    def test_apply_empty_actions_file_clean_error(self, tmp_path):
        plan, _ = self._write_inputs(tmp_path)
        actions = tmp_path / "empty.json"
        actions.write_text("[]", encoding="utf-8")
        result = CliRunner().invoke(
            main,
            [
                "apply",
                "--plan", str(plan),
                "--actions", str(actions),
                "--output", str(tmp_path / "out"),
            ],
        )
        assert result.exit_code != 0
        assert "no actions" in result.output
        assert "Traceback" not in result.output


class TestCliRollback:
    """`autopilot rollback` wiring."""

    def _apply_once(self, tmp_path):
        plan, actions = TestCliApplyCanary()._write_inputs(tmp_path)
        out = tmp_path / "out"
        result = CliRunner().invoke(
            main,
            [
                "apply",
                "--plan", str(plan),
                "--actions", str(actions),
                "--output", str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        return plan, out

    def test_rollback_restores_plan(self, tmp_path):
        plan, out = self._apply_once(tmp_path)
        assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 4
        result = CliRunner().invoke(main, ["rollback", "--output", str(out)])
        assert result.exit_code == 0, result.output
        assert "restored" in result.output
        assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 1

    def test_rollback_without_apply_clean_error(self, tmp_path):
        result = CliRunner().invoke(
            main, ["rollback", "--output", str(tmp_path)]
        )
        assert result.exit_code != 0
        assert "nothing was applied" in result.output
        assert "Traceback" not in result.output

    def test_double_rollback_clean_error(self, tmp_path):
        plan, out = self._apply_once(tmp_path)
        first = CliRunner().invoke(main, ["rollback", "--output", str(out)])
        assert first.exit_code == 0, first.output
        second = CliRunner().invoke(main, ["rollback", "--output", str(out)])
        assert second.exit_code != 0
        assert "already been rolled back" in second.output
        assert "Traceback" not in second.output


class TestEchoUnresolvedSignalBranches:
    """Remaining disclosure branches of `_echo_unresolved_signals`."""

    def test_kv_unactionable_without_footprint_uses_generic_remedy(self, capsys):
        """Legacy plans carry no gpu_footprint: the remedy must not reference
        specific idle-card counts it cannot know."""
        summary = {
            "kv_high_unactionable": True,
            "kv_cache_utilization": {"avg": 0.92},
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "manually evaluate scaling out or moving to a larger-memory GPU pool" in out
        assert "cards remain idle" not in out

    def test_low_util_at_scale_to_zero_floor_disclosed(self, capsys):
        summary = {
            "low_util_unactionable": True,
            "low_util_floor_replicas": 0,
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "already at the declared minimum of 0 replicas" in out

    def test_scale_down_blocked_by_kv_without_projection_disclosed(self, capsys):
        """Single replica with scale-to-zero declared: the KV guard suppressed
        scale-down and no amplification projection exists — say so instead of
        printing a fabricated percentage."""
        summary = {
            "low_util_blocked_by_kv": {
                "windows": 4,
                "latest_kv": 0.92,
                "avg_kv": 0.90,
                "projected_kv": None,
            }
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "scaling to 0 stops serving entirely" in out

    def test_pending_low_util_without_explanation_points_to_decision_log(
        self, capsys
    ):
        """Threshold reached, nothing suppressed, nothing deferred: the only
        honest statement is to check the decision log, not stay silent."""
        summary = {"pending_low_util_windows": 6}
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "no scale-down happened this cycle" in out
        assert "decision_log" in out

    def test_cli_apply_dry_run_echoes_and_writes_nothing(self, tmp_path):
        """`apply --dry-run` (single-stage) reports the staged change and
        leaves both the plan and the output directory untouched."""
        plan, actions = TestCliApplyCanary()._write_inputs(tmp_path)
        out = tmp_path / "apply_out"
        result = CliRunner().invoke(
            main,
            [
                "apply",
                "--plan", str(plan),
                "--actions", str(actions),
                "--output", str(out),
                "--dry-run",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "would set replicas: 1 -> 4" in result.output
        assert "dry-run: no files written" in result.output
        assert yaml.safe_load(plan.read_text(encoding="utf-8"))["replicas"] == 1
        assert not out.exists()
