"""CLI 入口测试（此前为 0% 覆盖）."""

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

EXAMPLES = Path(__file__).parent.parent / "examples" / "scenario_1_customer_service"
EXAMPLES_S2 = Path(__file__).parent.parent / "examples" / "scenario_2_long_generation"


def _plan_args(output: str) -> list[str]:
    return [
        "plan",
        "--model",
        str(EXAMPLES / "model.yaml"),
        "--cluster",
        str(EXAMPLES / "cluster.yaml"),
        "--backends",
        str(EXAMPLES / "backends.yaml"),
        "--traffic",
        str(EXAMPLES / "traffic.jsonl"),
        "--profiles",
        str(EXAMPLES / "runtime_profiles.yaml"),
        "--slo",
        str(EXAMPLES / "slo.yaml"),
        "--output",
        output,
    ]


class TestCli:
    """CLI 命令测试集."""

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
        assert "推荐方案" in result.output

    def test_plan_dry_run_writes_nothing(self, tmp_path):
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)) + ["--dry-run"])
        assert result.exit_code == 0, result.output
        assert not out.exists()
        assert "dry-run" in result.output

    def test_plan_dry_run_without_output_option(self):
        """回归: `--dry-run` 不落盘，就不该强制 `--output`.

        此前 dry-run 也必须给输出目录，与 README「仅打印推荐方案、不写入任何
        文件」矛盾：用户得先编一个路径，还会怀疑该路径是否被创建/覆盖。
        """
        args = _plan_args("")
        del args[args.index("--output") : args.index("--output") + 2]
        result = CliRunner().invoke(main, args + ["--dry-run"])
        assert result.exit_code == 0, result.output
        assert "推荐方案" in result.output
        assert "dry-run: 未写入任何文件" in result.output
        assert "输出目录" not in result.output

    def test_plan_without_output_option_points_at_dry_run(self):
        """对照: 真要写产物时缺 `--output` 必须给出可执行的报错，而不是 traceback."""
        args = _plan_args("")
        del args[args.index("--output") : args.index("--output") + 2]
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 2
        assert "缺少 --output" in result.output
        assert "--dry-run" in result.output
        # 报错发生在加载/计算之前，不该先算一遍再失败
        assert "推荐方案:" not in result.output

    def test_plan_warns_on_constraints_left_to_builtin_defaults(self, tmp_path):
        """回归: slo.yaml 漏写的约束会按内置默认值过滤候选，终端必须点名.

        示例 slo.yaml 六项齐全，所以此前没人发现: 一份只写 ``p95_ttft_ms`` 的 SLO
        文件会让 ITL/质量/余量/卡数四项按 45ms、0.99、20%、16 卡过滤，终端与报告
        却把这些数字呈现得像用户自己声明的目标。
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
        assert "slo.yaml 未声明" in result.output
        assert f"P95 ITL {DEFAULT_P95_ITL_MS:g}ms" in result.output
        assert "max GPU count" in result.output
        # 已声明的 TTFT 不得出现在「未声明」清单里
        warn_line = result.output.split("slo.yaml 未声明", 1)[1].split("\n", 1)[0]
        assert "P95 TTFT" not in warn_line
        report = (out / "decision_report.md").read_text(encoding="utf-8")
        assert "Assumed from built-in defaults" in report

    def test_plan_warns_when_rps_basis_is_assumed(self, tmp_path):
        """回归: 观测跨度不足 1 秒时，终端也要声明速率是假设值.

        所有记录同一时间戳时速率只能按「记录数 / 1 秒」假设：3 条同刻请求 = 3
        req/s。该假设此前只写进 decision_report.md，终端摘要只给 score 与置信度，
        读起来像「推荐配置已按实测吞吐算过」，而副本数与容量都可能因此偏大。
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
        assert "观测跨度不足 1 秒" in result.output
        assert "记录数 / 1 秒" in result.output
        assert "并非实测值" in result.output

    def test_plan_no_rps_assumption_warning_for_measured_span(self, tmp_path):
        """对照: 跨度足够（示例 trace）时不得出现速率假设提示."""
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        assert "观测跨度不足 1 秒" not in result.output

    def test_plan_reports_memory_headroom_is_not_worst_case(self, tmp_path):
        """回归: 终端要打出显存余量并说明它不是最坏情况上界.

        余量按 min(P99 输入 + P99 输出, max_model_len) 估算：示例场景 5465 token/
        序列 对 max_model_len 32768，接近窗口的请求单序列 KV 是假设值的 6 倍，几条
        并发的长上下文请求就能吃光余量并 OOM。终端此前既不打印余量也不提这层口径，
        只看到 score 与置信度会以为「余量 78% 很安全」。
        """
        result = CliRunner().invoke(main, _plan_args(str(tmp_path / "plan")))
        assert result.exit_code == 0, result.output
        assert "显存余量 77.84% 不是最坏情况上界" in result.output
        assert "按 5465 token/序列 估算" in result.output
        assert "6 倍" in result.output
        assert "OOM" in result.output

    def test_plan_worst_case_kv_ratio_just_above_one_keeps_precision(self, tmp_path):
        """回归: KV 放大倍数略大于 1 时不得印成「1.0 倍」.

        max_model_len 只比 KV 估算上下文（P99 输入 + P99 输出 = 5000）大 4% 时
        比值为 1.04，``:.1f`` 会写成「约为假设值的 1.0 倍」——告警在说余量不是
        最坏情况上界，数值却与假设相同，自相矛盾。
        """
        model_path = tmp_path / "model.yaml"
        model_path.write_text(
            (EXAMPLES / "model.yaml")
            .read_text(encoding="utf-8")
            .replace("max_model_len: 32768", "max_model_len: 5200"),
            encoding="utf-8",
        )
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(
            (EXAMPLES / "slo.yaml")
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
        assert "不是最坏情况上界" in result.output
        assert "1.04 倍" in result.output
        assert "1.0 倍" not in result.output

    def test_plan_no_worst_case_note_when_sized_at_full_window(self, tmp_path):
        """对照: 上下文已按 max_model_len 封顶时，不得再声称「不是最坏情况上界」."""
        model_text = (EXAMPLES / "model.yaml").read_text(encoding="utf-8")
        model_path = tmp_path / "model.yaml"
        model_path.write_text(
            model_text.replace("max_model_len: 32768", "max_model_len: 4096"),
            encoding="utf-8",
        )
        slo_text = (EXAMPLES / "slo.yaml").read_text(encoding="utf-8")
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
        assert "不是最坏情况上界" not in result.output

    def test_plan_excludes_fp8_on_sm80_gpu(self, tmp_path):
        """回归: backends.yaml 的「fp8 requires gpu_arch >= sm_89」必须真的生效.

        constraints 是自由文本、此前从未被解析：A100（sm_80）上照样能推荐 fp8
        权重 / fp8 KV，而 vLLM 在 sm_80 没有 fp8 kernel，方案到引擎初始化就失败。
        这里用一个 55B 模型（bf16 装不下 80GB、fp8 装得下）把 fp8 逼成唯一出路。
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
            (EXAMPLES / "model.yaml")
            .read_text(encoding="utf-8")
            .replace('parameter_count: "32B"', 'parameter_count: "55B"'),
            encoding="utf-8",
        )
        backends_path = tmp_path / "backends.yaml"
        backends_text = (EXAMPLES / "backends.yaml").read_text(encoding="utf-8")
        backends_path.write_text(
            backends_text.replace("tp_values: [1, 2, 4, 8]", "tp_values: [1]").replace(
                "pp_values: [1, 2]", "pp_values: [1]"
            ),
            encoding="utf-8",
        )
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(
            (EXAMPLES / "slo.yaml").read_text(encoding="utf-8").replace(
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
        assert "要求 fp8 但该 GPU 架构低于 sm_89" in result.output

    def test_plan_allows_fp8_on_hopper_gpu(self, tmp_path):
        """对照: 同一份 55B 模型在 H800（sm_90）上必须还能用 fp8 规划出来."""
        model_path = tmp_path / "model.yaml"
        model_path.write_text(
            (EXAMPLES / "model.yaml")
            .read_text(encoding="utf-8")
            .replace('parameter_count: "32B"', 'parameter_count: "55B"'),
            encoding="utf-8",
        )
        backends_path = tmp_path / "backends.yaml"
        backends_text = (EXAMPLES / "backends.yaml").read_text(encoding="utf-8")
        backends_path.write_text(
            backends_text.replace("tp_values: [1, 2, 4, 8]", "tp_values: [1]").replace(
                "pp_values: [1, 2]", "pp_values: [1]"
            ),
            encoding="utf-8",
        )
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(
            (EXAMPLES / "slo.yaml").read_text(encoding="utf-8").replace(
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
        """型号未收录时不得替用户判定，fp8 权重与 fp8 KV 各告警一次."""
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(
            "gpu_pools:\n"
            "  - id: mi300x\n"
            "    gpu_type: MI300X-192GB\n"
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
        warnings = [r for r in caplog.records if "没有校验 fp8" in r.getMessage()]
        assert len(warnings) == 2, [r.getMessage() for r in caplog.records]
        messages = [r.getMessage() for r in warnings]
        assert any("fp8 权重精度" in m for m in messages)
        assert any("fp8 KV cache" in m for m in messages)

    def test_plan_flags_unmeasured_pipeline_parallel(self, tmp_path):
        """回归: PP>1 时终端必须说明「置信度 1.00」只覆盖单段画像.

        runtime_profiles 的键是 (gpu, backend, precision, tp)，没有流水线维度：
        PP=2 的 TTFT / ITL 与容量余量都直接搬自 TP=4 的单段画像，不含 bubble。
        报告里有这条 ⚠️，终端只打「置信度 1.00（精确匹配校准画像）」，读起来像
        「这个拓扑被实测过」。GPU 单价置 0 是把 PP=2 推上榜首的最短路径。
        """
        cluster_text = (EXAMPLES / "cluster.yaml").read_text(encoding="utf-8")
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
        assert "PP=2 从未被实测" in result.output
        assert "置信度只覆盖单段画像" in result.output
        assert "50% 效率损失" in result.output

    def test_plan_no_pp_note_when_pipeline_is_one(self, tmp_path):
        """对照: PP=1 时不得出现「从未被实测」的流水线告警."""
        result = CliRunner().invoke(main, _plan_args(str(tmp_path / "plan")))
        assert result.exit_code == 0, result.output
        assert "从未被实测" not in result.output

    def test_plan_warns_when_gpu_price_is_zero(self, tmp_path):
        """回归: 单价填 0 时终端必须说明成本是「没有价格」而非「免费」.

        hourly_cost_per_gpu 为 0（on-prem / 尚未询价）会让 minimize_hourly_cost
        在所有候选上退化成同一个常数：排名实际只由延迟 / 吞吐 / 质量决定。实测把
        scenario_1 两个池的单价置 0 后，推荐方案从 TP=4 PP=1（score=0.840）翻成
        PP=2（0.895），终端与报告却只写「$0.00 / 小时、月 $0」。
        """
        cluster_text = (EXAMPLES / "cluster.yaml").read_text(encoding="utf-8")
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
        assert "所有 GPU 池的 hourly_cost_per_gpu 都是 0" in result.output
        assert "不是「免费」，而是「没有价格」" in result.output
        report = (tmp_path / "plan" / "decision_report.md").read_text(encoding="utf-8")
        assert "Cost is unknown, not free" in report

    def test_plan_no_price_warning_when_price_measured(self, tmp_path):
        """对照: 池有真实单价时不得出现「没有价格」的告警."""
        result = CliRunner().invoke(main, _plan_args(str(tmp_path / "plan")))
        assert result.exit_code == 0, result.output
        assert "没有价格" not in result.output
        report = (tmp_path / "plan" / "decision_report.md").read_text(encoding="utf-8")
        assert "Cost is unknown, not free" not in report

    def test_plan_warns_when_memory_gb_contradicts_gpu_type(self, tmp_path):
        """回归: memory_gb 与型号名里的显存不一致时，终端与报告都必须点名.

        显存可行性、max_num_seqs 上界、显存余量全按 memory_gb 算，而吞吐 / 延迟
        画像按 gpu_type 查表。复制一个池只改型号名（L40S-48GB 留着 H800 的
        memory_gb: 80）就能让「按 80GB 判装得下」的方案落到 48GB 卡上，启动即
        OOM，而此前产物里没有任何一处提到这两个数字互相矛盾。
        """
        cluster_text = (EXAMPLES / "cluster.yaml").read_text(encoding="utf-8")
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
        assert "h800-sxm 的 memory_gb=120 与型号名 H800-80GB 里的 80GB 不一致" in result.output
        assert "l40s-pcie 的 memory_gb=80 与型号名 L40S-48GB 里的 48GB 不一致" in result.output
        report = (tmp_path / "plan" / "decision_report.md").read_text(encoding="utf-8")
        assert "disagrees with the GPU model name" in report

    def test_plan_no_memory_warning_when_memory_matches_type(self, tmp_path):
        """对照: memory_gb 与型号名一致时不得出现「不一致」告警."""
        result = CliRunner().invoke(main, _plan_args(str(tmp_path / "plan")))
        assert result.exit_code == 0, result.output
        assert "与型号名" not in result.output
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
        """回归: 推荐方案自己必须满足「vLLM 能启动」这条硬约束.

        scenario_2 是长生成、短输入场景：chunked prefill 的启发式判据（输入 P90
        是否 > 2048）会判它不需要分块，于是推荐出 max_num_batched_tokens=6104、
        max_model_len=32768、chunked prefill 关闭的组合——vLLM 在该组合下直接拒绝
        启动，工具只好反过来劝读者自己改配置。生成端现在保证：预算装不下模型窗口
        就打开 chunked prefill，推荐方案永远是可启动的。
        """
        result = CliRunner().invoke(
            main, self._scenario_plan_args(EXAMPLES_S2, str(tmp_path / "plan"))
        )
        assert result.exit_code == 0, result.output
        plan = yaml.safe_load(
            (tmp_path / "plan" / "deployment_plan.yaml").read_text(encoding="utf-8")
        )
        model = yaml.safe_load((EXAMPLES_S2 / "model.yaml").read_text(encoding="utf-8"))
        max_model_len = model["max_model_len"]
        assert plan["max_num_batched_tokens"] < max_model_len
        assert plan["enable_chunked_prefill"] is True
        assert plan["prefill_chunk_size"] <= plan["max_num_batched_tokens"]
        report = (tmp_path / "plan" / "decision_report.md").read_text(encoding="utf-8")
        assert "Chunked Prefill: enabled" in report

    def test_plan_lifts_batch_budget_when_backend_cannot_chunk(self, tmp_path):
        """回归: 后端不支持 chunked prefill 时，单批预算必须覆盖整个模型窗口.

        TensorRT-LLM 一类后端没有分块预处理，关闭分块后一次前向要装下整条 prompt：
        预算 < max_model_len 的组合 vLLM 直接拒绝启动。此前场景二在这种后端上照样
        推荐 6104 / 32768 —— 一份起不来的配置，而且删除「请自行改配置」的告警后
        没有任何一处说明。生成端现在把预算按窗口定容（预算不参与延迟/吞吐估算，
        抬高它不改变分数与容量结论）。
        """
        backends = tmp_path / "backends_no_chunk.yaml"
        backends.write_text(
            (EXAMPLES_S2 / "backends.yaml")
            .read_text(encoding="utf-8")
            .replace("chunked_prefill: true", "chunked_prefill: false"),
            encoding="utf-8",
        )
        args = self._scenario_plan_args(EXAMPLES_S2, str(tmp_path / "plan"))
        args[args.index("--backends") + 1] = str(backends)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        plan = yaml.safe_load(
            (tmp_path / "plan" / "deployment_plan.yaml").read_text(encoding="utf-8")
        )
        model = yaml.safe_load((EXAMPLES_S2 / "model.yaml").read_text(encoding="utf-8"))
        assert plan["enable_chunked_prefill"] is False
        assert plan["max_num_batched_tokens"] >= model["max_model_len"]

    def test_relaxing_capacity_headroom_keeps_a_plan(self, tmp_path):
        """回归: 放宽 minimum_capacity_headroom 不能让方案凭空消失.

        scenario_1 流量放大 20 倍、单池 8 卡时，副本数由
        ``ceil(吞吐需求 / (1 - minimum_capacity_headroom))`` 反推：0.20 得到 8 副本
        （TP=1，P95 TTFT 770ms 达标），改成配制允许的 0.0 后只剩 7 副本，
        TTFT 涨到 864ms 超 SLO，整条组合被淘汰——工具报「无法生成任何可行部署
        方案」，而满足 SLO 的 8 副本就在同一个池里。延迟超 SLO 时应先加副本。
        """
        records = [
            line
            for line in (EXAMPLES / "traffic.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        # 换算成「同一时间跨度内 20 倍请求」，峰值 rps 随之放大 20 倍
        traffic = tmp_path / "traffic_x20.jsonl"
        traffic.write_text("\n".join(records * 20) + "\n", encoding="utf-8")

        cluster = yaml.safe_load(
            (EXAMPLES / "cluster.yaml").read_text(encoding="utf-8")
        )
        cluster["gpu_pools"] = [cluster["gpu_pools"][0]]
        cluster_path = tmp_path / "cluster_one_pool.yaml"
        cluster_path.write_text(yaml.safe_dump(cluster), encoding="utf-8")

        base_slo = yaml.safe_load((EXAMPLES / "slo.yaml").read_text(encoding="utf-8"))
        plans = {}
        for headroom in (0.20, 0.0):
            slo = json.loads(json.dumps(base_slo))
            slo["constraints"]["minimum_capacity_headroom"] = headroom
            slo["constraints"]["maximum_gpu_count"] = 8
            slo_path = tmp_path / f"slo_headroom_{headroom}.yaml"
            slo_path.write_text(yaml.safe_dump(slo), encoding="utf-8")
            output = tmp_path / f"plan_{headroom}"
            args = self._scenario_plan_args(EXAMPLES, str(output))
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

    def test_plan_warns_when_p99_context_exceeds_window(self, tmp_path):
        """回归: P99 上下文超出 max_model_len 时，终端摘要必须点名.

        候选把 KV 的上下文取 min(P99 输入 + P99 输出, max_model_len)：超出窗口的
        请求在后端会被截断或拒绝。报告里有这条 ⚠️，终端此前照样只打印 score 与
        置信度，读起来像「这个方案能服务全部流量」。
        """
        model_text = (EXAMPLES / "model.yaml").read_text(encoding="utf-8")
        model_path = tmp_path / "model.yaml"
        model_path.write_text(
            model_text.replace("max_model_len: 32768", "max_model_len: 4096"),
            encoding="utf-8",
        )
        # 放宽 TTFT，让「装不下」成为这个方案唯一的硬伤，避免因 SLO 无解而提前退出
        slo_text = (EXAMPLES / "slo.yaml").read_text(encoding="utf-8")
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
        assert "P99 输入 + P99 输出 = 5000 token" in result.output
        assert "max_model_len=4096" in result.output
        assert "只对装得下的那部分流量成立" in result.output

    def test_plan_context_boundary_warning_keeps_precision(self, tmp_path):
        """回归: 仅超出窗口 0.01 token 时，终端不得打印「4096 token 已超过 4096」."""
        model_text = (EXAMPLES / "model.yaml").read_text(encoding="utf-8")
        model_path = tmp_path / "model.yaml"
        model_path.write_text(
            model_text.replace("max_model_len: 32768", "max_model_len: 4096"),
            encoding="utf-8",
        )
        slo_text = (EXAMPLES / "slo.yaml").read_text(encoding="utf-8")
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(
            slo_text.replace("p95_ttft_ms: 800", "p95_ttft_ms: 5000"),
            encoding="utf-8",
        )
        # 100 条请求下 P99 线性插值落在第 98、99 位之间：4095 + 0.01 = 4095.01，
        # 输出恒为 1 token，合计 4096.01，刚越 4096 窗口
        traffic = tmp_path / "traffic.jsonl"
        traffic.write_text(
            "\n".join(
                json.dumps(
                    {
                        "timestamp_ms": 1735732800000 + i * 800,
                        "input_tokens": 4096 if i == 99 else 4095,
                        "output_tokens": 1,
                    }
                )
                for i in range(100)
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
        assert "P99 输入 + P99 输出 = 4096.01 token" in result.output
        assert "max_model_len=4096" in result.output
        assert "= 4096 token 已超过" not in result.output

    def test_plan_no_context_warning_when_trace_fits_window(self, tmp_path):
        """对照: 示例 trace 装得下窗口时不得出现该告警."""
        result = CliRunner().invoke(main, _plan_args(str(tmp_path / "plan")))
        assert result.exit_code == 0, result.output
        assert "max_model_len" not in result.output

    def test_plan_warns_when_declared_e2e_budget_exceeded(self, tmp_path):
        """回归: 端到端预算被超出时，终端摘要也必须点名.

        `p99_e2e_ms` 声明了却不参与候选过滤：示例场景推算 8237.12ms、声明 8000ms，
        报告里有 ⚠️，但终端摘要只给 score 与置信度，读起来像「三条 SLO 都达标」。
        """
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        assert "推算 P99 端到端 8237.12ms" in result.output
        assert "p99_e2e_ms=8000ms" in result.output
        assert "这条预算没参与筛选" in result.output

    def test_plan_e2e_warning_shows_fractional_p99_output_tokens(self, tmp_path):
        """回归: e2e 告警里「(P99 输出 N token − 1)」的门槛曾按 :.0f 取整.

        100 条请求中 99 条输出 50、最后一条输出 100 时，P99 线性插值落在第 98 与
        第 99 位之间：50 + 0.01 × 50 = 50.5；旧输出写「P99 输出 51 token − 1」，
        但 e2e 实际按 50.5 − 1 算，读者按文案复算对不上。现在显示 50.5。
        """
        slo = (EXAMPLES / "slo.yaml").read_text(encoding="utf-8")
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
        assert "(P99 输出 50.5 token − 1)" in result.output
        assert "(P99 输出 51 token − 1)" not in result.output

    def test_plan_e2e_warning_keeps_precision_when_budget_rounds_to_same_ms(
        self, tmp_path
    ):
        """回归: 预算设为 8237ms 时，终端摘要不得写「8237ms 已超过 8237ms」.

        示例场景推算 e2e=8237.12ms，旧摘要用 :.0f 印成 8237ms，配合 :g 的
        阈值 8237ms，会输出「推算 P99 端到端 8237ms 已超过 ... p99_e2e_ms=8237ms」。
        现在保留两位小数，读者能看出确实越线。报告正文的同名汇总行同步。
        """
        slo = (EXAMPLES / "slo.yaml").read_text(encoding="utf-8")
        patched = slo.replace("p99_e2e_ms: 8000", "p99_e2e_ms: 8237")
        assert patched != slo
        slo_path = tmp_path / "slo.yaml"
        slo_path.write_text(patched, encoding="utf-8")
        out = tmp_path / "plan"
        args = _plan_args(str(out))
        args[args.index("--slo") + 1] = str(slo_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "推算 P99 端到端 8237.12ms 已超过" in result.output
        assert "p99_e2e_ms=8237ms" in result.output
        report = (out / "decision_report.md").read_text(encoding="utf-8")
        assert "- Estimated P99 end-to-end latency: 8237.12ms" in report

    def test_plan_e2e_advice_names_the_gpu_limit_when_pool_is_full(self, tmp_path):
        """回归: 集群只剩 4 张卡、方案正好用满时，不许再建议「加副本」.

        报告上方的「总计 4 卡 / 池容量 4 卡」与「加副本或换更快的池」互相矛盾：
        池里没有余卡，这句话当天无法执行。必须先算额度，剩不下一个副本时直接说
        要先扩池/抬高额度。
        """
        cluster = (EXAMPLES / "cluster.yaml").read_text(encoding="utf-8")
        capped = cluster.replace("count: 8", "count: 4", 1)
        assert capped != cluster
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(capped, encoding="utf-8")
        out = tmp_path / "plan"
        args = _plan_args(str(out))
        args[args.index("--cluster") + 1] = str(cluster_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "推算 P99 端到端" in result.output
        assert "池容量只剩 0 张" in result.output
        assert "加副本或换更快的池" not in result.output

    def test_plan_e2e_advice_keeps_add_replicas_when_a_replica_fits(self, tmp_path):
        """对照: 默认 8 卡集群里方案只占 4 张，仍保留「加副本或换更快的池」."""
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        assert "加副本或换更快的池" in result.output
        assert "只剩 0 张" not in result.output

    def test_plan_no_e2e_warning_when_budget_not_declared(self, tmp_path):
        """对照: 未显式声明 p99_e2e_ms 时不得按内置默认值告警."""
        slo = (EXAMPLES / "slo.yaml").read_text(encoding="utf-8")
        # 去掉显式声明的端到端预算，其余约束保留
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
        assert "推算 P99 端到端" not in result.output

    def test_plan_no_default_constraint_warning_when_slo_complete(self, tmp_path):
        """对照: 示例 SLO 六项齐全时不得出现「内置默认」提示."""
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        assert "slo.yaml 未声明" not in result.output
        report = (out / "decision_report.md").read_text(encoding="utf-8")
        assert "Assumed from built-in defaults" not in report

    def test_plan_reports_exact_confidence(self, tmp_path):
        """回归: 终端摘要必须给出推荐方案置信度，精确匹配时说明画像来源."""
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        # 示例场景的推荐组合（H800-80GB/vllm/fp8 tp=4）有精确画像
        assert "推荐方案置信度: 1.00（精确匹配校准画像）" in result.output

    def test_plan_flags_degraded_confidence(self, tmp_path):
        """回归: 推荐方案建立在缩放/默认画像上时，终端要提示先压测验证.

        此前置信度只写进 decision_report.md，终端只显示 score：精确匹配（1.0）与
        保守默认（0.3）看起来同样权威，而后者意味着延迟/容量估算可能差数倍。
        """
        import yaml

        profiles = yaml.safe_load((EXAMPLES / "runtime_profiles.yaml").read_text())
        # 把 H800 的实测画像挪到另一张卡：H800 的查询只能走跨 GPU 缩放/保守默认
        # （只改 H800，避免与已有的 L40S 条目撞成重复匹配键）
        for profile in profiles["profiles"]:
            if profile["gpu_type"] == "H800-80GB":
                profile["gpu_type"] = "A100-80GB"
        degraded = tmp_path / "runtime_profiles.yaml"
        degraded.write_text(yaml.safe_dump(profiles, allow_unicode=True))

        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--profiles") + 1] = str(degraded)
        result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert "推荐方案置信度: " in result.output
        assert "精确匹配校准画像" not in result.output
        assert "上线前请在目标卡压测验证" in result.output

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
                str(EXAMPLES / "telemetry.jsonl"),
                "--output",
                str(recon_out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert (recon_out / "actions.json").exists()

    def test_verbose_flag_accepted(self, tmp_path):
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, ["-vv"] + _plan_args(str(out)))
        assert result.exit_code == 0, result.output

    def test_reconcile_empty_telemetry_reports_no_data(self, tmp_path):
        """回归: 空 telemetry 时不应声称「部署在可接受范围内」（零证据结论）."""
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
        assert "无可用 telemetry 数据" in result.output
        assert "可接受范围" not in result.output

    def test_reconcile_empty_telemetry_does_not_misreport_state_as_future(self, tmp_path):
        """回归: 空 telemetry 的 current_window 哨兵是 0，不能拿它与状态文件的
        合法历史窗口比较并误报「晚于当前观测窗口 / 时钟回拨」，否则无数据的一轮
        会虚假声称冷却历史被丢弃."""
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
        assert "无可用 telemetry 数据" in result.output
        assert "晚于当前观测窗口" not in result.output
        assert "冷却期不生效" not in result.output
        log = (recon / "decision_log.md").read_text(encoding="utf-8")
        assert "Cooldown history discarded" not in log

    def test_reconcile_healthy_telemetry_reports_acceptable(self, tmp_path):
        """对照: 有正常 telemetry 且无需调整时，提示部署在可接受范围内.

        请求速率必须与 plan 的规划速率同量级（这里 0.4 req/s vs 规划峰值
        0.5 req/s），否则会先触发「观测负载远超规划假设」——那是另一种情况，
        由 test_reconcile_load_beyond_plan_is_not_reported_as_acceptable 覆盖。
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
        assert "无需调整" in result.output
        assert "无可用 telemetry 数据" not in result.output

    def test_reconcile_load_beyond_plan_is_not_reported_as_acceptable(self, tmp_path):
        """回归: 观测负载远超规划假设时，CLI 也必须披露，且不得报「无需调整」.

        plan 的副本数/容量余量/延迟估算都是按 traffic.jsonl 的速率算出来的。
        scenario_2 的 telemetry 峰值 5.50 req/s、而 plan 是按 0.18 req/s 规划的
        （30 倍），报告开头已明确列出这条警告，终端却只输出
        「无需调整：当前部署在可接受范围内」——把「plan 输入过期」说成了「已经
        调好」，运维看到这句话就会直接跳过重跑 plan。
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
                str(EXAMPLES_S2 / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "观测负载远超规划假设" in result.output
        assert "相差 11 倍" in result.output
        assert "重跑 plan" in result.output
        assert "无需调整" not in result.output

    def test_reconcile_load_beyond_plan_ratio_keeps_decimal_precision(self, tmp_path):
        """回归: 2.4 倍用 ``:.0f`` 会印成「相差 2 倍」，终端与报告数值不一致."""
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
        assert "相差 2.4 倍" in result.output

    def test_reconcile_load_beyond_plan_low_rates_do_not_round_to_zero(self, tmp_path):
        """回归: 低速率 0.004/0.002 req/s 未被 ``:.2f`` 抹成「0.00 vs 0.00」."""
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
        assert "均值 0.0005 req/s" in result.output
        assert "相差 4 倍" in result.output
        assert "0.00 req/s" not in result.output
        log = (tmp_path / "recon" / "decision_log.md").read_text()
        assert "0.004 req/s" in log
        assert "0.001 req/s" in log
        assert "0.00 req/s" not in log

    def test_reconcile_plan_with_peak_but_no_avg_rps_does_not_crash(self, tmp_path):
        """回归: plan 只写了 planned_peak_rps 时，reconcile 不得崩成裸 traceback.

        `planned_avg_rps` 在 schema 里是可选的（默认 None），手写或精简过的 plan
        常常只留峰值。此前报告与终端都用 `{beyond.get('planned_avg_rps', 0):.2f}`
        格式化：`.get(..., 0)` 对「键存在但值为 None」返回 None，于是
        `TypeError: unsupported format string passed to NoneType.__format__`，
        整个 reconcile 以 traceback 收场（连 ClickException 都不是），产物也写不
        出来。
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
        assert "观测负载远超规划假设" in result.output
        # 没有均值就只报峰值，不许把 None 印成 0 或「均值 0.00 req/s」
        assert "req/s 峰值规划的" in result.output
        assert "均值" not in result.output
        log = (tmp_path / "recon" / "decision_log.md").read_text()
        assert "is out of date" in log
        assert "(avg" not in log

    def test_reconcile_rejects_plan_with_batch_budget_below_seqs(self, tmp_path):
        """回归: 单批 token 预算 < max_num_seqs 的 plan 要报错，而不是报「可接受」."""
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
        assert "可接受范围内" not in result.output

    def test_historical_oom_disclosed_without_pool_migration(self, tmp_path):
        """回归: 16 窗之前的一次 OOM 不得再建议换池，且必须披露其发生时间."""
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
        assert "最近一次在 16 个窗口前" in result.output
        assert "change_gpu_pool" not in result.output
        assert "当前部署在可接受范围内" not in result.output

    def test_latest_window_error_spike_disclosed(self, tmp_path):
        """回归: 最新窗口错误率 60%、均值 3% 时不得报「在可接受范围内」."""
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
        assert "最近窗口错误率 60%" in result.output
        assert "当前部署在可接受范围内" not in result.output

    def test_latest_window_error_spike_two_decimal_collision_keeps_precision(
        self, tmp_path
    ):
        """回归: 最新窗口错误率 5.004% 对 5% 阈值不得打印成「5% 已超过 5%」."""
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
        assert "最近窗口错误率 5.004% 已超过 5% 健康阈值" in result.output
        assert "最近窗口错误率 5% 已超过 5%" not in result.output

    def test_load_beyond_plan_with_action_does_not_claim_no_change(self, tmp_path):
        """回归: 同周期有动作时，不得同时输出「本次不改配置」.

        实测：plan（按 0.50 req/s 规划）+ 21 req/s、TTFT 连续 6 窗违反的遥测，
        终端上一行是「建议操作: scale_replicas 1 -> 2」，下一行却是
        「本次不改配置说明的是『这份 telemetry 不构成改配置的依据』」——
        自相矛盾，运维无从判断该动作是否该执行。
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
        assert "建议操作" in result.output
        assert "观测负载远超规划假设" in result.output
        assert "本次给出的动作是在这个过期基线上做的" in result.output
        assert "本次不改配置" not in result.output

    def test_reconcile_duplicate_window_rows_disclosed(self, tmp_path):
        """回归: 同一 5 分钟窗口的重复行只按 1 个窗口计数，并披露合并条数.

        此前按行计数：3 行同一窗口的违反记录会凑满「3 个连续窗口」，直接产出
        错误的调整建议（日志还声称「连续违反 3 个窗口」）。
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
        assert "合并了 2 条" in result.output
        assert "建议操作" not in result.output
        assert "可接受范围" not in result.output

    def test_reconcile_pending_violation_reports_not_healthy(self, tmp_path):
        """回归: 连续违反未达 3 窗确认阈值时，不得报「部署在可接受范围内」."""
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
        assert "已连续 2 个窗口违反 TTFT" in result.output
        assert "未达 3 窗口确认阈值" in result.output
        assert "可接受范围" not in result.output

    def test_reconcile_error_rate_alongside_pending_violation_not_called_healthy(
        self, tmp_path
    ):
        """回归: 错误率偏高 + 未达阈值的 TTFT 违反，终端摘要曾自相矛盾.

        旧实现无条件打印「延迟指标正常，但错误率偏高」，紧接着又打印
        「已连续 2 个窗口违反 TTFT SLO」——同一屏里两个判断互斥。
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
        assert "错误率偏高" in result.output
        assert "已连续 2 个窗口违反 TTFT" in result.output
        # 前提不成立时不能断言「延迟指标正常」
        assert "延迟指标正常" not in result.output
        assert "延迟/容量信号也未全部解决" in result.output
        assert "可接受范围" not in result.output

    def test_reconcile_error_rate_disclosed_alongside_action(self, tmp_path):
        """回归: 产出动作时错误率偏高曾被整条吞掉（旧实现带 `not actions` 前置条件）."""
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
        assert "建议操作" in result.output
        # 动作只针对触发的配置信号，37% 的请求失败必须同时披露
        assert "错误率偏高" in result.output
        assert "并不解决请求失败" in result.output
        assert "只针对触发的配置/SLO 信号" in result.output

    def test_reconcile_error_rate_with_kv_action_does_not_claim_latency_action(
        self, tmp_path
    ):
        """回归: 同周期只有 KV 偏高触发切 dtype 时，CLI 不得称动作针对延迟/SLO."""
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
        assert "错误率偏高" in result.output
        assert "只针对触发的配置/SLO 信号" in result.output
        assert "只针对延迟/SLO 信号" not in result.output

    def test_reconcile_kv_watermark_messages_keep_precision_near_threshold(
        self, tmp_path
    ):
        """回归: 刚越过/略低于 90% 高水位时，CLI 不得把数值显示成 90%."""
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
        assert "最近窗口 KV cache 利用率 90.000001% 已越过高水位" in result.output
        assert "但均值 89.999999%" in result.output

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
        assert "KV cache 利用率持续偏高（均值 90.000001%）" in result.output
        assert "均值 90%）" not in result.output

    def test_reconcile_low_util_blocked_by_kv_keeps_precision_at_watermark(
        self, tmp_path
    ):
        """回归: 低负载缩容被 KV 拦下时，刚越线数值不得在 CLI 显示成 90%."""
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
        assert "KV cache 已到 90.000001%（均值 89.999999%）" in result.output

    def test_reconcile_cooldown_suppressed_reports_not_healthy(self, tmp_path):
        """回归: 同一批违反 SLO 的 telemetry 第二次因冷却被压制时，不得报「可接受范围」."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        recon = str(tmp_path / "recon")
        args = [
            "reconcile",
            "--plan",
            str(plan_out / "deployment_plan.yaml"),
            "--telemetry",
            str(EXAMPLES / "telemetry.jsonl"),
            "--output",
            recon,
        ]
        first = CliRunner().invoke(main, args)
        assert first.exit_code == 0, first.output
        assert "建议操作" in first.output

        # 第二次：同一批 telemetry，当前窗口未变 → 被 cooldown 压制
        second = CliRunner().invoke(main, args)
        assert second.exit_code == 0, second.output
        assert "冷却期" in second.output
        assert "可接受范围" not in second.output

    def test_reconcile_pending_low_utilization_reports_not_healthy(self, tmp_path):
        """回归: 利用率偏低未达 5 窗阈值时提示「确认中」，不报「可接受范围」."""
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
        assert "GPU 利用率偏低" in result.output
        assert "未达 5 窗口确认阈值" in result.output
        assert "可接受范围" not in result.output

    def test_verbose_flags_raise_log_level(self, tmp_path, monkeypatch):
        """`-v`/`-vv` 分别把日志级别提到 INFO/DEBUG（此前无覆盖）.

        断言 basicConfig 的入参而非根 logger 级别：basicConfig 在同一进程内只
        生效一次（已有 handler 时不再改级别），直接读 logger.level 会误判。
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
        """回归: 状态文件为「未来窗口」时忽略冷却历史，必须显式披露（而非只留日志）.

        历史冷却被丢弃意味着本次可能重复执行上次操作；产物若与「从未有过操作」
        无法区分，运维就失去了复核依据。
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
                str(EXAMPLES / "telemetry.jsonl"),
                "--output",
                str(recon),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "晚于当前观测窗口" in result.output
        assert "本次冷却期不生效" in result.output

    def test_reconcile_cooldown_disclosure_carries_trigger_reason(self, tmp_path):
        """回归: 端到端锁定「冷却压制 + OOM」时产物必须写出触发原因.

        orchestrator 把被压制动动作写进 analysis 时若漏掉 reason，decision_log 就
        只剩「有信号触发了一次变更」，而摘要里的 "OOM events: N" 与它没有连接：
        读者分不清压的是 OOM（该立刻人工换池）还是普通缩容。
        """
        from autopilot.reconciler.state import window_index

        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        base = json.loads((EXAMPLES / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()[0])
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
        assert "冷却期内" in result.output
        assert "触发原因：OOM detected" in result.output
        log = (recon / "decision_log.md").read_text(encoding="utf-8")
        assert "suppressed by cooldown" in log
        assert "Trigger: OOM detected" in log
        assert "within acceptable parameters" not in log

    def test_reconcile_discloses_latency_breach_beside_memory_action(self, tmp_path):
        """回归: 端到端锁定「OOM 动作 + 延迟连续违反」两条都要出现在产物里.

        并发已在下限时 OOM 只会退化为切 KV dtype/换池，延迟 streak 写在被丢弃的
        候选 reason 里；若不单独披露，decision_log 与 CLI 都看不到 TTFT 已连续
        6 个窗口 1600ms（阈值 800ms），读者会以为换 dtype 顺带解决了延迟。
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        base = json.loads(
            (EXAMPLES / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()[0]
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
        assert "建议操作:" in result.output
        assert "已连续 6 个窗口违反 TTFT SLO" in result.output
        assert "并不处置这条延迟违反" in result.output
        log = (recon / "decision_log.md").read_text(encoding="utf-8")
        assert "TTFT SLO violated for 6 consecutive window(s)" in log
        assert "does not address it" in log
        assert "within acceptable parameters" not in log

    def test_reconcile_discloses_itl_breach_when_action_targets_ttft(self, tmp_path):
        """回归: 动作只为 TTFT 选档时，端到端仍要在产物里点出同时越线的 ITL.

        TTFT 与 ITL 在 elif 链里互斥，reason 只写 TTFT；实测 ITL 80ms（阈值
        45ms）连续 6 窗越线在 CLI 与 decision_log 里都没有痕迹。
        """
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        base = json.loads(
            (EXAMPLES / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()[0]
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
        assert "建议操作: scale_replicas" in result.output
        assert "已连续 6 个窗口违反 ITL SLO" in result.output
        assert "不是按这条 SLO 选的档" in result.output
        assert "已连续 6 个窗口违反 TTFT SLO" not in result.output
        log = (recon / "decision_log.md").read_text(encoding="utf-8")
        assert "ITL SLO violated for 6 consecutive window(s)" in log
        assert "was not sized for it" in log

    def test_reconcile_cooldown_suppressed_ttft_is_not_a_guess_list(self, tmp_path):
        """回归: 端到端第二次 reconcile（冷却期内）不得把已知原因写成猜测列表.

        第一次运行给出 scale_replicas（replicas 1 -> 2），第二次落在冷却期内：
        摘要上一行已写明「被压制建议…触发原因：TTFT」，下一行却把它写成「可能被
        冷却期或错误率门禁压制」，读者只能自己去拼，还可能去核对一个并不存在的
        门禁。修好后两行同口径，decision_log 也把根因与建议串起来。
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
        assert "建议操作: scale_replicas" in first.output
        second = CliRunner().invoke(main, args)
        assert second.exit_code == 0, second.output
        assert "本该执行的变更处于上次操作的冷却期内被压制" in second.output
        assert "被压制建议：scale_replicas，replicas 1 -> 2" in second.output
        assert "错误率门禁" not in second.output
        assert "请核对原因" not in second.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "held by the post-action cooldown" in log
        assert "is the suppressed suggestion above" in log

    def test_reconcile_cooldown_dual_breach_itl_not_misattributed(self, tmp_path):
        """回归: 端到端双延迟违反 + 冷却时，产物不得把 TTFT 降并发说成 ITL 所需.

        规划 max_num_seqs 调到 64，连续 4 窗 TTFT 1500ms 与 ITL 80ms 同时越线、
        GPU 95% 饱和。首轮产出 TTFT 的 adjust_max_num_seqs 64 -> 32 并进入冷却；
        次轮 TTFT 与 ITL 均为待处理。真实链路必须把被压制动作的来源带到报告与
        CLI：TTFT 可称其为所需变更，ITL 不得继承该说法（ITL 饱和时应扩容）。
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
        assert "建议操作: adjust_max_num_seqs" in first.output
        second = CliRunner().invoke(main, args)
        assert second.exit_code == 0, second.output
        ttft_line = next(
            line for line in second.output.splitlines() if "违反 TTFT SLO" in line
        )
        itl_line = next(
            line for line in second.output.splitlines() if "违反 ITL SLO" in line
        )
        assert "本该执行的变更处于上次操作的冷却期内被压制" in ttft_line
        assert "被压制建议：adjust_max_num_seqs，max_num_seqs 64 -> 32" in ttft_line
        assert "本该执行的变更处于上次操作的冷却期内被压制" not in itl_line
        assert "未产出针对 ITL 的可执行动作" in itl_line
        assert "并非 ITL 违反" in itl_line
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        ttft_chunk = log[log.index("**TTFT SLO violated") : log.index("**ITL SLO violated")]
        itl_chunk = log[log.index("**ITL SLO violated") : log.index("## Safety Notes")]
        assert "is the suppressed suggestion above" in ttft_chunk
        assert "is the suppressed suggestion above" not in itl_chunk
        assert "was generated for another signal, not for this breach" in itl_chunk
        assert "no action sized for this breach was emitted this cycle" in itl_chunk

    def test_pending_low_util_with_suppressed_scale_down_blames_cooldown(self, capsys):
        """回归: 低负载缩容被冷却压制时，提示要写确切原因而不是猜测列表.

        上一条被压制建议已经写明是 scale_replicas，这一条却继续猜「可能被冷却期、
        错误率门禁或 KV 投影约束拦下」，等于把已知答案退回成待排查项。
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
        assert "处于冷却期未缩容" in out
        assert "可能被" not in out

    def test_pending_itl_with_ttft_suppressed_action_not_misattributed(
        self, capsys
    ):
        """回归: TTFT 降并发被冷却压制时，不得把它写成 ITL 违反本该执行的变更.

        TTFT 与 ITL 在 elif 链里互斥，同一轮 ITL 连续违反时只会生成 TTFT 的
        adjust_max_num_seqs 候选。此前 ITL 提示照搬「本该执行的变更处于冷却期被
        压制（被压制建议：adjust_max_num_seqs）」——把只针对 TTFT 的降并发说成
        ITL 需要的变更；GPU 饱和时 ITL 实际需要扩容。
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
        ttft_line = next(line for line in out.splitlines() if "违反 TTFT SLO" in line)
        itl_line = next(line for line in out.splitlines() if "违反 ITL SLO" in line)
        assert "本该执行的变更处于上次操作的冷却期内被压制" in ttft_line
        assert "本该执行的变更处于上次操作的冷却期内被压制" not in itl_line
        assert "未产出针对 ITL 的可执行动作" in itl_line
        assert "并非 ITL 违反" in itl_line

    def test_pending_low_util_with_suppressed_scale_up_does_not_blame_cooldown(
        self, capsys
    ):
        """回归: 冷却压制的若是扩容，低负载提示不得说「冷却期导致未缩容」.

        被压制建议为 scale_replicas 2 -> 3（由 TTFT 触发）时，旧逻辑只比对
        action 名称就把冷却期当成未缩容的确切原因，并让读者「见上一条被压制
        建议」——上一条实际是扩容。现须区分方向并回退到「候选均被压制」口径。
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
        assert "处于冷却期未缩容" not in out
        assert "候选建议被压制" in out
        assert "含缩容" not in out

    def test_pending_low_util_deferred_for_scaling_names_the_direction(
        self, capsys
    ):
        """回归: 同轮存在扩容方向信号时，缩容候选是主动抑制而非冷却拦下.

        实际工作流中 scaling_up 为真时 decision_engine 根本不会加入缩容候选，
        输出层旧文案「所有候选建议（含缩容）都被压制」是假话。现据分析标记
        说明缩容未同时提出的真实原因。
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
        assert "本轮存在扩容方向信号" in out
        assert "未同时提出缩容" in out
        assert "含缩容" not in out

    def test_pending_low_util_with_other_suppressed_action_names_cooldown(
        self, capsys
    ):
        """对照: 被压制的是别的建议时，仍可断言冷却期拦下了已生成的候选.

        冷却期内已生成的候选都会被拦下，所以这里不再需要猜测列表；
        但旧文案「所有候选建议（含缩容）」暗示缩容候选必然存在，对单副本或
        同轮有扩容方向信号的场景并不成立，现只说「候选建议被压制」，并如实
        说明被压制的是哪一条（见上一条被压制建议），不能含混成「可能被冷却期、
        错误率门禁或 KV 投影约束拦下」——错误率门禁在代码里不存在。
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
        assert "候选建议被压制" in out
        assert "含缩容" not in out
        assert "见上一条被压制建议" in out
        assert "可能被" not in out
        assert "错误率门禁" not in out
        assert "处于冷却期未缩容" not in out

    def test_confirmed_ttft_streak_with_suppressed_scale_up_names_cooldown(
        self, capsys
    ):
        """回归: 冷却期压制扩容时，已确认的 TTFT 违反要写确切原因.

        实测同一屏上，上一行已经写「处于上次操作的冷却期内…（被压制建议：
        scale_replicas，replicas 1 -> 2）（触发原因：TTFT SLO violated for 4
        consecutive windows）」，下一行却写「但本次未执行任何操作（可能被冷却期
        或错误率门禁压制）：请核对原因」：一是点名了代码里根本不存在的门禁
        （`SafeguardEngine.is_allowed` 只有冷却与单次单操作两条规则，错误率偏高
        只做提示、从不拦动作），二是把已知答案退回成待排查项。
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
        assert "本该执行的变更处于上次操作的冷却期内被压制" in out
        assert "被压制建议：scale_replicas，replicas 1 -> 2" in out
        assert "冷却期结束后会自动重新评估" in out
        assert "错误率门禁" not in out
        assert "请核对原因" not in out

    def test_confirmed_ttft_streak_without_cooldown_points_at_decision_log(
        self, capsys
    ):
        """对照: 没有冷却期时不臆造压制机制，改为指向 decision_log."""
        summary = {"pending_ttft_violations": 4}
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "但本次未产出可执行动作" in out
        assert "decision_log" in out
        assert "冷却期" not in out
        assert "错误率门禁" not in out

    def test_reconcile_elevated_error_rate_reports_not_healthy(self, tmp_path):
        """回归: 延迟正常但错误率偏高时不得报「可接受范围」，应提示人工排查.

        请求速率须留在规划假设内（0.45 vs 峰值 0.5 req/s），否则会先命中「观测
        负载远超规划假设」，那就变成「问题不止一个」的另一种口径。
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
        assert "错误率" in result.output
        assert "可接受范围" not in result.output

    def test_reconcile_kv_high_unactionable_reports_not_healthy(self, tmp_path):
        """回归: KV 偏高但生效 dtype 已是最低占用时不得报「可接受范围」.

        推荐方案为 fp8 权重 + auto KV（等效 fp8，最低占用），KV 利用率 92%
        高于 0.90 告警线却无自动缓解手段；此前该场景零操作零标记，输出层
        会把活跃风险信号误报为「部署在可接受范围内」。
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
        assert "KV cache 利用率持续偏高" in result.output
        assert "可接受范围" not in result.output

    def test_reconcile_kv_relief_does_not_offer_scale_out_when_pool_is_full(
        self, tmp_path
    ):
        """回归: 池里没有余卡时，KV 高压建议不能还写「人工评估扩容」.

        实测 plan 为 replicas=1 × TP4、池容量 4 卡（正好占满），KV 均值 93% 且
        生效 dtype 已是最低占用：摘要上方的「池容量 4 卡」与「必要时人工评估扩容」
        互相矛盾——再开一个副本要 4 张卡，池里一张都没有，当天能做的只有换更大
        显存的池。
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
        assert "KV cache 利用率持续偏高" in result.output
        assert "扩容当前不可行" in result.output
        assert "占满池内 4 张卡中的 4 张" in result.output
        assert "人工评估扩容或更换" not in result.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "scaling out is not available" in log
        assert "consider scaling out or moving" not in log

    def test_reconcile_kv_relief_offers_scale_out_when_gpus_remain(self, tmp_path):
        """对照: 默认 8 卡池里方案只占 4 张，仍可提「扩容」这条可选路径."""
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
        assert "池里还空着 4 张卡" in result.output
        assert "扩容当前不可行" not in result.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "spare GPU(s)" in log
        assert "scaling out is not available" not in log

    def test_reconcile_quality_blocked_kv_does_not_claim_dtype_is_lowest(
        self, tmp_path
    ):
        """回归: 切 fp8 被质量约束拦下时，不得同时声称「生效 dtype 已是最低占用」.

        实测 minimum_quality_retention=0.999 → planner 只能给 bf16 权重（2 字节/
        token）；KV 持续 92% 时 reconcile 一边印
        「生效的 KV dtype 已是最低占用，无自动可执行的缓解手段：请人工评估扩容或
        更换更大显存的 GPU 池」，紧接着又印「切 fp8 被质量约束拦下」。前一句是假
        话（bf16 并非最低占用，放宽这一条约束就能减半 KV），还会把运维直接推向
        买卡；decision_log 同样两条并列。
        """
        slo = tmp_path / "slo.yaml"
        slo.write_text(
            (EXAMPLES / "slo.yaml")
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
        # 0.999 拒绝 fp8 的质量损失 → 只能推荐 bf16（KV 2 字节/token）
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
        assert "质量约束拦下" in result.output
        assert "已是最低占用" not in result.output
        assert "可接受范围" not in result.output
        log = (tmp_path / "recon" / "decision_log.md").read_text()
        assert "blocked by the quality constraint" in log
        assert "already the lowest-overhead option" not in log

    def test_reconcile_kv_rising_into_high_band_reports_not_healthy(self, tmp_path):
        """回归: KV 只在最近窗口越过高水位时，CLI 也不得报「可接受范围」.

        9 个窗口 KV 50%→92%（均值 70%）时均值口径不触发 dtype 切换，此前 CLI
        直接输出「无需调整：当前部署在可接受范围内」，而同一次运行的分析摘要里
        KV max 已经是 92%。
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
        assert "已越过高水位" in result.output
        assert "无需调整" not in result.output

    def test_reconcile_rising_wording_reports_consecutive_streak(self, tmp_path):
        """回归: CLI 的越线计数必须标明是截至最新窗口的连续数，不是总窗占比.

        20 窗里 KV 首窗 95%、末窗 92%、其余 50%，错误率首窗 60%、末窗 6%、
        其余 0：两者都各有 2 个越线窗口，但截至最新只连续 1 窗。旧文案分别打印
        「20 个窗口中 1 个越线」与「（1 个窗口越线）」，读起来像 20 窗中只有
        1 窗越线，与事实不符。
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
        streak_phrase = "共 20 个窗口，截至最新已连续 1 个窗口越线"
        assert result.output.count(streak_phrase) == 2, result.output
        assert "20 个窗口中 1 个越线" not in result.output
        assert "（1 个窗口越线）" not in result.output

    def test_low_util_suppressed_by_kv_is_not_masked(self, capsys):
        """回归: CLI 与报告的未解决信号口径必须一致（缩容被 KV 压制也要披露）.

        该信号此前只加进了 reconcile 报告，CLI 的判定与输出都漏了它：错误率偏高
        时 CLI 会照旧输出「延迟指标正常」，无动作时更会打印「无需调整：当前部署
        在可接受范围内」，而报告里明明写着「缩容被 KV 抑制」。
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
        assert "缩到 1 个副本" in out
        assert "184%" in out
        assert "延迟指标正常" not in out

    def test_unresolved_signal_percentages_keep_precision_above_thresholds(self, capsys):
        """回归: CLI 摘要里的百分比不能把刚越线的值舍入成阈值本身.

        报告层已修复 :.0% 的精度问题，但 CLI 仍把 5.04% 印成「均值 5%」与
        「最近窗口错误率 5% 已超过 5% 健康阈值」，同样自相矛盾。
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
        assert "错误率偏高（均值 5.04%）" in out
        assert "最近窗口错误率 5.04% 已超过 5% 健康阈值" in out
        assert "20 个窗口均值仅 4.5%" in out
        assert "均值 5%）" not in out

    def test_error_average_precision_near_health_threshold(self, capsys):
        """回归: CLI 均值提示 5.0004% 与 4.99996% 均被压成阈值「5%」.

        偏高分支：5.0004% 印成「均值 5%」，等于把刚越线的值说成正好在 5%
        阈值上。rising 分支：均值 4.99996% 低于阈值，却印成「均值仅 5%」，
        与紧邻的「5% 健康阈值」持平，显得「仅」字毫无依据。两处现均以阈值
        为参考保留必要小数位。
        """
        elevated = {
            "error_rate_elevated": True,
            "errors": {"avg_error_rate": 0.050004},
            "pending_ttft_violations": 1,
        }
        assert _echo_unresolved_signals(elevated, has_actions=False) is True
        out = capsys.readouterr().out
        assert "错误率偏高（均值 5.0004%）" in out
        assert "错误率偏高（均值 5%）" not in out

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
        assert "20 个窗口均值仅 4.99996%" in out
        assert "20 个窗口均值仅 5%" not in out

    def test_scale_up_selected_does_not_emit_scale_down_shortfall_warning(self, tmp_path):
        """回归: 同轮生成扩容与缩容候选时，选中扩容不得附带缩容余量警告.

        副本 2、TP2、容量余量 21%，连续 6 窗 GPU 20% 但 TTFT 1500ms 越线：
        TTFT 扩容候选（2→3）排在低负载缩容候选（2→1）之前并被选中，旧实现却
        在生成缩容候选时就把 scale_down_capacity_shortfall 写入分析，导致 CLI
        和报告一边给出「scale_replicas 2 -> 3」，一边写「缩容会把余量压到下限
        以下 / The scale-down above is justified」。现仅在该缩容动作真正被选中时
        才披露其容量投影。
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
        assert "建议操作: scale_replicas" in result.output
        assert "replicas 2 -> 3" in result.output
        assert "缩容会把容量余量压到声明下限以下" not in result.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "Scale-down drops capacity headroom below the declared minimum" not in log

    def test_scale_down_capacity_shortfall_is_reported_in_summary(self, capsys):
        """回归: 缩容把容量余量压到下限以下时，终端摘要必须写明投影.

        摘要只说「GPU 偏低，缩容」时，读者会把成本优化当成无损操作：同一份 plan
        在规划峰值下的容量余量已从 21% 塌到 -58%，以 2 个副本规划时它是过门槛的。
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
        assert "容量余量压到声明下限以下" in out
        assert "-58%" in out
        assert "重跑 plan" in out

    def test_reconcile_flags_scale_down_below_capacity_floor(self, tmp_path):
        """回归: 端到端确认缩容摘要与报告都披露容量代价（贴线 plan）."""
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
        assert "容量余量压到声明下限以下" in result.output
        assert "-58%" in result.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "Scale-down drops capacity headroom below the declared minimum" in log

        # 对照：余量充足时缩容照旧、但不带容量代价提示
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
        assert "容量余量压到声明下限以下" not in result2.output

    def test_cooldown_notice_discloses_suppressed_action(self, capsys):
        """回归: CLI 冷却提示须与 decision_log 一致，写明被压制的建议.

        decision_log 已补「Suppressed suggestion: ...」披露，但 CLI 的中文
        提示漏了同步：运维在终端只看到「检测到需调整的信号」，不知道被压的是
        扩容还是降并发、幅度多少。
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
        assert "冷却期内" in out
        assert "scale_replicas" in out
        assert "replicas 1 -> 2" in out

    def test_cooldown_notice_discloses_trigger_reason(self, capsys):
        """回归: CLI 冷却提示须带上触发原因，与 decision_log 的 Trigger 同口径.

        OOM 没有 pending_* 兜底披露，只说「有信号被压制」时终端读者看不出压的
        是 OOM（该立刻人工换池）还是普通缩容（可以等）。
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
        assert "冷却期内" in out
        assert "需人工指定目标池" in out
        assert "触发原因：OOM detected (10 events in the last 5 windows)" in out

    def test_cooldown_notice_without_action_detail(self, capsys):
        """对照: 旧产物摘要缺 cooldown_blocked_action 时提示不缺省报错."""
        summary = {"cooldown_blocked": True}
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "冷却期内" in out
        assert "被压制建议" not in out

    def test_unaddressed_latency_notice_after_action(self, capsys):
        """回归: 动作针对显存/成本时，CLI 仍须点出未处置的延迟违反.

        实测 6 个窗口 TTFT 1600ms（阈值 800ms）+ ITL 80ms + KV 97% + OOM 12 次时，
        CLI 只打印 change_kv_cache_dtype；若不补这条提示，终端读者会认为换 dtype
        之后延迟问题就解决了。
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
        assert "已连续 6 个窗口违反 TTFT SLO" in out
        assert "1600ms > 阈值 800ms" in out
        assert "change_kv_cache_dtype" in out
        assert "并不处置这条延迟违反" in out

    def test_unaddressed_latency_notice_keeps_boundary_precision(self, capsys):
        """回归: 实测 800.4ms > 阈值 800ms 时不得印成「800ms > 阈值 800ms」.

        越线判定用原始浮点，终端却用 :.0f 取整，恰好在阈值上方 1ms 内时
        读者看到的是一句自相矛盾的告警（两数相同却称越线）。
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
        assert "800.4ms > 阈值 800ms" in out
        assert "800ms > 阈值 800ms" not in out

    def test_unaddressed_latency_notice_when_action_mitigates_queueing(self, capsys):
        """回归: 动作顺带降排队但不是按延迟选的档时，措辞要区分"不处置"与"档位无关".

        实测 KV 97%、TTFT 连续 6 窗 1600ms 时动作只有 adjust_max_num_seqs
        64 -> 48；说它"针对显存压力，并不处置延迟"是错的（降批量确实降排队），
        说沉默更错（2 倍越线在产物里没有痕迹）。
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
        assert "已连续 6 个窗口违反 TTFT SLO" in out
        assert "不是按这条 SLO 选的档" in out
        assert "服务的是另一路信号" in out
        assert "执行后需复测该指标" in out
        assert "并不处置这条延迟违反" not in out

    def test_unaddressed_latency_key_in_unresolved_key_set(self):
        """回归: 新键必须进 UNRESOLVED_SIGNAL_KEYS，否则「健康」前提判断漏掉它."""
        from autopilot.reporter.reconcile_reporter import UNRESOLVED_SIGNAL_KEYS

        assert "unaddressed_ttft_violations" in UNRESOLVED_SIGNAL_KEYS
        assert "unaddressed_itl_violations" in UNRESOLVED_SIGNAL_KEYS

    def test_unresolved_signal_key_sets_match_reporter(self):
        """回归: CLI 与 reporter 的未解决信号键集须来自同一常量.

        两处各写一份键清单时，新增信号键漏改一处就会口径分裂（783 轮 CLI 漏
        cooldown_blocked_action 详情即同类遗漏）。现键集由 reporter 导出，
        这里锁定「import 的就是 reporter 定义的那份」。
        """
        from autopilot.reporter.reconcile_reporter import UNRESOLVED_SIGNAL_KEYS

        assert "cooldown_blocked" in UNRESOLVED_SIGNAL_KEYS
        assert "kv_high_unactionable" in UNRESOLVED_SIGNAL_KEYS
        assert "load_beyond_plan" in UNRESOLVED_SIGNAL_KEYS
        assert "kv_dtype_quality_blocked" in UNRESOLVED_SIGNAL_KEYS
        # 与 reporter 侧函数等价：任一键命中时两者同判 True
        summary = {k: {"x": 1} for k in UNRESOLVED_SIGNAL_KEYS}
        assert _has_unresolved_non_error_signal(summary) is True

    def test_quality_blocked_kv_notice(self, capsys):
        """回归: 切 fp8 被质量约束拦下时，CLI 须披露而非说「无需调整」.

        plan 侧 0.999 约束下永远不推荐 fp8 方案，reconcile 被同一约束拦下切换后
        零操作：CLI 此前照打「无需调整：当前部署在可接受范围内」，KV 偏高的容量
        信号被误报为健康。
        """
        summary = {
            "kv_dtype_quality_blocked": {
                "minimum_quality_retention": 0.999,
                "fp8_quality_retention": 0.998,
            },
        }
        assert _echo_unresolved_signals(summary, has_actions=False) is True
        out = capsys.readouterr().out
        assert "质量约束" in out
        assert "0.999" in out
        assert "无需调整" not in out

    def test_reconcile_error_rate_does_not_mask_kv_risk(self, tmp_path):
        """回归: 错误率偏高时不得吞掉「KV 偏高且无自动缓解手段」的容量风险.

        两者是独立提示：此前用 elif 串联，错误率那条会把 KV 92% 的容量风险整条
        吞掉，运维只看到「排查错误率」，而忽略马上要 OOM 的信号。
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
        assert "错误率" in result.output
        assert "KV cache 利用率持续偏高" in result.output
        assert "可接受范围" not in result.output

    def test_reconcile_low_util_unactionable_reports_not_healthy(self, tmp_path):
        """回归: GPU 低利用但副本数已为 1 时不得报「可接受范围」.

        缩容候选被 replicas>1 守卫跳过后，此前零操作零标记，输出层会把
        「利用率 <25% 持续 5 窗」的成本信号误报为「部署在可接受范围内」。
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
        assert "无法进一步缩容" in result.output
        assert "可接受范围" not in result.output
        # 单副本已给出确切原因，不应再补一条「可能被冷却期/错误率门禁/KV 拦下」
        # 的猜测式提示：真实原因并不在猜测列表里，重复且误导排查方向。
        assert "请核对原因" not in result.output

    def test_reconcile_discloses_plan_over_capacity(self, tmp_path):
        """回归: plan 自身超出 GPU 上限时，CLI 不得只报「在可接受范围内」."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        plan_path = plan_out / "deployment_plan.yaml"
        # 手工把副本数改到 3：3 × TP4 = 12 卡 > 池容量 8 卡，plan 自身已放不下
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
        assert "超出 GPU 上限" in result.output
        assert "12 卡" in result.output
        assert "当前部署在可接受范围内" not in result.output

    def test_reconcile_low_util_with_oom_does_not_advise_smaller_pool(self, tmp_path):
        """回归: OOM 与低利用同周期出现时，建议方向不得自相矛盾.

        OOM 触发的主建议是「换更大显存的池」（此处 MAX_NUM_SEQS 已在下限，走
        change_gpu_pool），而低利用文案照旧写「换更小的池省钱」——同一屏两条
        方向相反的换池建议，运维无法判断该往哪个方向换。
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
        assert "显存压力" in result.output
        assert "如需节省成本请人工评估更换更小的 GPU 池" not in result.output

    def test_reconcile_low_util_with_historical_oom_not_called_current_pressure(
        self, tmp_path
    ):
        """回归: 仅在开头窗口出现过的历史 OOM 不得被说成「本周期存在显存压力」."""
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
        assert "无法进一步缩容" in result.output
        assert "如需节省成本请人工评估更换更小的 GPU 池" in result.output
        assert "本周期存在显存压力" not in result.output
        assert "本批窗口内曾发生 OOM" in result.output

    def test_reconcile_low_util_with_actionable_kv_high_does_not_advise_smaller_pool(
        self, tmp_path
    ):
        """回归: KV 偏高已触发切 dtype 时，低利用提示不得建议换更小 GPU 池."""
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
        assert "本周期存在显存压力" in result.output
        assert "如需节省成本请人工评估更换更小的 GPU 池" not in result.output

    def test_reconcile_low_util_with_kv_rising_does_not_advise_smaller_pool(
        self, tmp_path
    ):
        """回归: 最近窗口 KV 越线时，低利用提示不得建议换更小的池.

        与 OOM 场景同源：kv_high_rising 已提示「换更大显存的池」，若低利用分支
        仍打印「换更小 GPU 池」，终端同一屏出现方向相反的两条建议。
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
        assert "换更大显存的池" in result.output
        assert "本周期存在显存压力" in result.output
        assert "如需节省成本请人工评估更换更小的 GPU 池" not in result.output

    def test_verbose_flag_adjusts_log_level(self, tmp_path):
        """-vv 时日志级别为 DEBUG（覆盖 verbose 分支）."""
        result = CliRunner().invoke(main, ["-vv", *_plan_args(str(tmp_path / "p"))])
        assert result.exit_code == 0, result.output

    def test_reconcile_warns_on_default_slo_thresholds(self, tmp_path):
        """回归: 无 --slo 且 plan 无 slo_snapshot 时须告警使用了内置默认阈值.

        否则会悄悄用假设的 800/45ms 判定「SLO 违反」，对真实 SLO 更宽松的
        部署给出错误建议。
        """
        import yaml

        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        plan_file = plan_out / "deployment_plan.yaml"
        data = yaml.safe_load(plan_file.read_text())
        data.pop("slo_snapshot", None)  # 模拟缺失快照的 plan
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
        assert "内置默认阈值" in result.output
        # 文案里的数值必须来自 models/slo.py 的同一常量，不能另抄一份
        assert (
            f"（TTFT {DEFAULT_P95_TTFT_MS:g}ms / ITL {DEFAULT_P95_ITL_MS:g}ms）"
            in result.output
        )

    def test_plan_records_assumed_constraints_for_reconcile(self, tmp_path):
        """回归: slo.yaml 未声明的阈值要随 plan 产物把出处带给 reconcile.

        plan 终端已经告警「slo.yaml 未声明 P95 ITL」，但 deployment_plan.yaml 的
        slo_snapshot 与显式声明毫无区别，reconcile 只能写「来源：plan 快照」，
        把内置默认 45ms 当成用户声明的目标去判定违反。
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
                str(EXAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert recon.exit_code == 0, recon.output
        assert "从未被声明过" in recon.output
        assert "⚠️" in recon.output
        log = (tmp_path / "recon" / "decision_log.md").read_text(encoding="utf-8")
        assert "Thresholds assumed, never declared" in log
        assert f"p95 ITL {DEFAULT_P95_ITL_MS:g}ms (built-in default from the plan snapshot)" in log

    def test_complete_slo_plan_not_flagged_as_assumed(self, tmp_path):
        """对照: 六项齐全的 slo.yaml 不该写 slo_assumed_constraints，也不误报."""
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
                str(EXAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert recon.exit_code == 0, recon.output
        assert "从未被声明过" not in recon.output
        log = (tmp_path / "recon" / "decision_log.md").read_text(encoding="utf-8")
        assert "Thresholds assumed, never declared" not in log

    def test_reconcile_no_default_warning_with_snapshot(self, tmp_path):
        """对照: plan 自带 slo_snapshot 时不得出现默认阈值告警."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EXAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "内置默认阈值" not in result.output

    def test_reconcile_echoes_applied_thresholds_and_snapshot_source(self, tmp_path):
        """回归: 终端摘要必须同时给出「生效阈值」和「阈值来源」.

        decision_log/摘要里的「违反 SLO」判定若不带阈值，运维无法复核；快照
        800ms 与显式 --slo 2000ms 对同一份 telemetry 会得出相反结论。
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
                str(EXAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "阈值: p95 TTFT ≤ 800ms / p95 ITL ≤ 45ms" in result.output
        assert "来源：plan 快照" in result.output

    def test_reconcile_echoes_explicit_slo_thresholds(self, tmp_path):
        """回归: 显式 --slo 时摘要须显示该文件的阈值与非快照来源."""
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
                str(EXAMPLES / "telemetry.jsonl"),
                "--slo",
                str(slo),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "阈值: p95 TTFT ≤ 2000ms / p95 ITL ≤ 60ms" in result.output
        assert "来源：显式 --slo 文件" in result.output

    def _write_plan(self, tmp_path, *, slo_snapshot: str | None, itl_ms: float):
        """写一份最小 plan（可选 slo_snapshot）+ 5 个窗口的 telemetry."""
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
        """回归: 只写 p95_ttft_ms 的 --slo 不得把 ITL 阈值退回内置默认 45ms.

        快照里 ITL=30ms，实测 40ms 属于真实违反；若局部覆盖把 ITL 重置成内置
        默认 45ms，同一条 telemetry 会被判成「在可接受范围内」，扩容建议直接消失。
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
        # 生效阈值必须是「文件里的 TTFT + 快照的 ITL」，不是内置默认 45ms
        assert "阈值: p95 TTFT ≤ 800ms / p95 ITL ≤ 30ms" in result.output
        assert f"ITL ≤ {DEFAULT_P95_ITL_MS:g}ms" not in result.output
        # 决策也要跟着变：40ms > 30ms 连续 5 个窗口，必须给出扩容动作
        assert "可接受范围内" not in result.output

    def test_partial_slo_discloses_inherited_threshold(self, tmp_path):
        """继承来的阈值必须标明来源：不能算作「本次 --slo 文件声明」."""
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
        assert "--slo 文件未写出 p95 ITL" in result.output
        assert "plan 快照" in result.output and "30ms" in result.output
        log = (tmp_path / "recon" / "decision_log.md").read_text(encoding="utf-8")
        assert "Thresholds not set by `--slo`" in log
        assert "p95 ITL 30ms (plan snapshot (deployment_plan.yaml))" in log

    def test_partial_slo_without_snapshot_warns_on_assumed_threshold(self, tmp_path):
        """无快照时局部 --slo 的其余阈值来自内置默认，必须按告警披露."""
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
        assert "内置默认值，从未声明" in result.output

    def test_partial_slo_without_snapshot_ignores_stale_assumed_list(self, tmp_path):
        """回归: 快照缺失/损坏时残留的 slo_assumed_constraints 不得冒充快照来源.

        此时回退的是内置默认阈值；旧实现仍按 assumed 列表把来源标成
        snapshot_assumed，终端与 decision_log 都写「沿用 plan 快照的 45ms」，
        与 plan 快照根本不存在的事实矛盾。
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
            f"p95 ITL = {DEFAULT_P95_ITL_MS:g}ms（内置默认值，从未声明）"
            in result.output
        )
        assert "快照沿用的内置默认值" not in result.output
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
        """回归: reconcile_state.json 读不出来时，终端必须说明冷却期本轮不生效.

        曾被静默当作「没有历史」：状态文件被截断/字段被改类型后，上一次刚做的
        扩容会被立刻重复执行，而终端与产物都显示成「首次调整」。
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
        assert "reconcile_state.json 无法使用" in result.output
        assert "冷却期不生效" in result.output
        log = (out / "decision_log.md").read_text(encoding="utf-8")
        assert "Cooldown history unreadable" in log
        # 对照: 首次运行（没有状态文件）不得出现该告警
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
        assert "无法使用" not in fresh.output

    def test_duplicate_key_state_file_warns_duplicate_instead_of_last_wins(
        self, tmp_path
    ):
        """回归: 状态文件重复键须明确告警，不得静默采用最后一个窗口."""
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
        assert "reconcile_state.json 无法使用" in result.output
        assert "JSON 中存在重复键" in result.output
        assert "冷却期不生效" in result.output


class TestCliErrors:
    """CLI 输入错误处理."""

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
        """验证: 无可行方案时给出清晰错误信息，而非 traceback."""
        import yaml

        cluster = yaml.safe_load((EXAMPLES / "cluster.yaml").read_text())
        # 把每个池显存压到 1GB，任何精度都装不下 32B 模型 → 无可行候选
        for p in cluster["gpu_pools"]:
            p["memory_gb"] = 1.0
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(yaml.safe_dump(cluster))

        args = _plan_args(str(tmp_path / "plan"))
        # 替换 --cluster 指向缩小后的集群
        i = args.index("--cluster")
        args[i + 1] = str(cluster_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "无法生成任何可行部署方案" in result.output
        # 回归: 不能只说「请检查约束条件」，须给出淘汰分布（显存放不下）,否则
        # 运维无从判断该换池、加卡还是放宽 SLO
        assert "共评估" in result.output
        assert "显存放不下" in result.output
        # 不应泄漏 traceback
        assert "Traceback" not in result.output

    def test_empty_profiles_reports_clear_error(self, tmp_path):
        """回归: 空画像文件在加载边界就报错，而不是静默降级后报「无可行方案」.

        空 profiles 不会报错却让每次查询都回退到保守默认画像，最终只表现为
        「无法生成任何可行部署方案」——用户会去换池/加卡，而该做的是补画像。
        """
        profiles_path = tmp_path / "profiles.yaml"
        profiles_path.write_text("profiles: []\n")

        args = _plan_args(str(tmp_path / "plan"))
        i = args.index("--profiles")
        args[i + 1] = str(profiles_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "profiles 不能为空" in result.output
        assert "Traceback" not in result.output

    def test_empty_gpu_pools_reports_clear_error(self, tmp_path):
        """回归: cluster.yaml 里一个池都没声明时，报「gpu_pools 不能为空」.

        空列表能通过加载，但候选空间直接为空，此前只会报「无法生成任何可行部署
        方案」，用户会去放宽 SLO 或加显存，而该做的是补一个 GPU 池。
        """
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text("gpu_pools: []\n")

        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--cluster") + 1] = str(cluster_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "gpu_pools 不能为空" in result.output
        assert "Traceback" not in result.output

    def test_invalid_yaml_date_reports_file_path(self, tmp_path):
        """回归: YAML 中的非法日期标量应报「解析 YAML 失败」并带文件路径.

        此前 PyYAML 构造阶段抛出的 ValueError 未被包装，CLI 只输出
        「Error: month must be in 1..12」，丢掉了文件路径与错误上下文。
        """
        model_path = tmp_path / "bad_model.yaml"
        model_path.write_text(
            (EXAMPLES / "model.yaml").read_text(encoding="utf-8").replace(
                "max_model_len: 32768", "max_model_len: 2024-13-45"
            ),
            encoding="utf-8",
        )

        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--model") + 1] = str(model_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "解析 YAML 失败" in result.output
        assert str(model_path) in result.output
        assert "Traceback" not in result.output

    def test_empty_candidate_space_gets_actionable_hint(self, tmp_path):
        """回归: 精度无交集导致一个组合都没枚举到时，报错要指向输入而非 SLO.

        模型支持 bf16/fp8 而后端只声明 fp16 时，候选空间在进入剪枝前就是空的，
        逐项淘汰计数全为 0；此前报错只有「无法生成任何可行部署方案」，看不出
        该改哪里。
        """
        import yaml

        backends = yaml.safe_load((EXAMPLES / "backends.yaml").read_text())
        for spec in backends["backends"].values():
            spec["supported_precisions"] = ["fp16"]
        backends_path = tmp_path / "backends.yaml"
        backends_path.write_text(yaml.safe_dump(backends, allow_unicode=True))

        args = _plan_args(str(tmp_path / "plan"))
        args[args.index("--backends") + 1] = str(backends_path)
        result = CliRunner().invoke(main, args)
        assert result.exit_code != 0
        assert "候选空间为空" in result.output
        assert "supported_precisions" in result.output
        assert "Traceback" not in result.output

    def test_zero_token_traffic_reports_clear_error(self, tmp_path):
        """回归: 流量 token 全为零时报清晰中文诊断，而非裸 pydantic 校验错误.

        input_tokens/output_tokens 的合法域含 0，全零流量能把 P99 上下文压到 0，
        kv_sizing_context_tokens 的 ge=1 校验此前会以「1 validation error for
        DeploymentPlan」崩溃，运维看不出根因在 traffic 的 token 字段。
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
        assert "P99 上下文长度为 0" in result.output
        assert "traffic.jsonl" in result.output
        assert "Traceback" not in result.output
        assert "validation error" not in result.output

    def test_no_solution_with_unknown_rps_span_points_at_traffic(self, tmp_path):
        """回归: 观测跨度不足 1 秒导致无解时，报错要指向 traffic 而非加卡/补画像.

        所有记录同一时间戳时，速率只能按「记录数 / 1 秒」假设：50 条同刻请求会被
        读成 50 req/s，于是几乎所有组合都「TTFT 超 SLO」而判无解。此时照旧只报
        「显存放不下 / TTFT 超 SLO / 请先补齐画像」，运维会去加卡或换池，而真正
        该做的是换一份跨度足够的 traffic——报告路径已声明该假设，无解时却没有
        报告可读，只能写进这条报错。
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
        assert "无法生成任何可行部署方案" in result.output
        assert "观测跨度不足 1 秒" in result.output
        assert "记录数 / 1 秒" in result.output
        assert "Traceback" not in result.output

    def test_unmatched_profiles_points_at_missing_calibration(self, tmp_path):
        """回归: 画像一条都匹配不上时，无解报错要指出结论建立在默认画像上."""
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
        assert "没有任何可用校准画像" in result.output
        assert "请先补齐画像" in result.output
        assert "Traceback" not in result.output

    def test_reconcile_invalid_plan_reports_clean_error(self, tmp_path):
        """验证: reconcile 输入非法时给出清晰错误，而非 traceback."""
        bad_plan = tmp_path / "plan.yaml"
        bad_plan.write_text("gpu_pool: p\nreplicas: -5\n")
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(bad_plan),
                "--telemetry",
                str(EXAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        # Click 包装后的错误前缀
        assert "Error" in result.output or "validation" in result.output.lower()

    def test_plan_output_path_is_file_reports_clean_error(self, tmp_path):
        """回归: --output 指向已存在的文件时不应以 FileExistsError traceback 崩溃."""
        target = tmp_path / "afile"
        target.write_text("x")
        result = CliRunner().invoke(main, _plan_args(str(target)))
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        assert "不是目录" in result.output

    def test_reconcile_output_path_is_file_reports_clean_error(self, tmp_path):
        """回归: reconcile 的 --output 指向文件时同样给出清晰错误."""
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
                str(EXAMPLES / "telemetry.jsonl"),
                "--output",
                str(target),
            ],
        )
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        assert "不是目录" in result.output

    def test_plan_unwritable_output_dir_reports_clean_error(self, tmp_path):
        """回归: 输出目录不可写时不应泄漏 PermissionError traceback."""
        import os
        import stat

        ro = tmp_path / "ro"
        ro.mkdir()
        ro.chmod(stat.S_IRUSR | stat.S_IXUSR)  # r-x，不可写
        try:
            if os.access(str(ro), os.W_OK):
                pytest.skip("当前以 root 运行，权限位不生效")
            result = CliRunner().invoke(main, _plan_args(str(ro / "out")))
            assert result.exit_code != 0
            assert "Traceback" not in result.output
            assert "无法创建输出目录" in result.output
        finally:
            ro.chmod(stat.S_IRWXU)

    def test_reconcile_unwritable_output_dir_reports_clean_error(self, tmp_path):
        """回归: reconcile 输出目录不可写时同样给出清晰错误."""
        import os
        import stat

        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        ro = tmp_path / "ro"
        ro.mkdir()
        ro.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            if os.access(str(ro), os.W_OK):
                pytest.skip("当前以 root 运行，权限位不生效")
            result = CliRunner().invoke(
                main,
                [
                    "reconcile",
                    "--plan",
                    str(plan_out / "deployment_plan.yaml"),
                    "--telemetry",
                    str(EXAMPLES / "telemetry.jsonl"),
                    "--output",
                    str(ro / "out"),
                ],
            )
            assert result.exit_code != 0
            assert "Traceback" not in result.output
            assert "无法创建输出目录" in result.output
        finally:
            ro.chmod(stat.S_IRWXU)

    def test_reconcile_state_path_is_directory_reports_clean_error(self, tmp_path):
        """回归: reconcile_state.json 被外部创建为目录时不应泄漏 traceback."""
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        recon = tmp_path / "recon"
        recon.mkdir()
        # 用目录占位状态文件；scenario_1 的 telemetry 会触发一次操作，
        # 从而走到 save_last_action_window 的写入分支。
        (recon / "reconcile_state.json").mkdir()
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EXAMPLES / "telemetry.jsonl"),
                "--output",
                str(recon),
            ],
        )
        assert result.exit_code != 0
        assert "Traceback" not in result.output
        assert "写入跨周期状态文件失败" in result.output


class TestCliReconcileOutput:
    """reconcile CLI 输出格式."""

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
        """回归: change_gpu_pool 的 to_value 为空时，CLI 不应打印成 "-> "."""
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
        assert "-> " not in result.output.replace("-> (需人工指定目标池)", "")
        assert "需人工指定目标池" in result.output

    def test_restart_required_action_is_flagged_in_summary(self, tmp_path):
        """回归: 需重启的操作必须在终端摘要里点明「需重启」.

        change_gpu_pool / change_tp / change_precision 等中高风险操作
        requires_restart=true。此前 CLI 只打印 risk 等级，decision_log.md 里却有
        「Requires restart」提示——两处口径不一致，只看终端的运维容易误当在线
        热更新直接执行。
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
        assert "需重启" in result.output
        # 同一份输出里 decision_log 也带重启提示，两处一致
        log = (tmp_path / "recon" / "decision_log.md").read_text(encoding="utf-8")
        assert "Requires restart" in log

    def test_scale_action_summary_has_no_restart_marker(self, tmp_path):
        """对照: 低风险热更新（scale_replicas）不应出现「需重启」."""
        plan_out = tmp_path / "plan"
        plan_result = CliRunner().invoke(
            main,
            [
                "plan",
                "--model", str(EXAMPLES / "model.yaml"),
                "--cluster", str(EXAMPLES / "cluster.yaml"),
                "--backends", str(EXAMPLES / "backends.yaml"),
                "--traffic", str(EXAMPLES / "traffic.jsonl"),
                "--profiles", str(EXAMPLES / "runtime_profiles.yaml"),
                "--slo", str(EXAMPLES / "slo.yaml"),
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
                str(EXAMPLES / "telemetry.jsonl"),
                "--output",
                str(tmp_path / "recon"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "建议操作" in result.output
        assert "需重启" not in result.output
