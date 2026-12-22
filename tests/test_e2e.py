"""端到端集成测试."""

import json
from pathlib import Path

import pytest
import yaml

from autopilot.orchestrator import plan_workflow, reconcile_workflow

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"


@pytest.fixture
def output_dir(tmp_path):
    """使用 pytest 临时目录作为输出，不污染项目目录."""
    return tmp_path


class TestEndToEndScenario1:
    """场景一: 高 Prefix 复用客服 Chat."""

    SCENARIO = EXAMPLES_DIR / "scenario_1_customer_service"

    def test_plan_generates_output(self, output_dir):
        """验证: plan 生成完整输出."""
        output = output_dir / "scenario_1"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )
        # 验证文件存在
        assert (output / "deployment_plan.yaml").exists()
        assert (output / "alternatives.json").exists()
        assert (output / "decision_report.md").exists()

        # 验证 plan 内容
        with open(output / "deployment_plan.yaml") as f:
            plan = yaml.safe_load(f)
        assert plan["enable_prefix_cache"] is True  # 高 prefix 复用
        assert plan["tensor_parallel"] >= 2  # 需要多卡

        # 验证 alternatives：background.md §4.3 要求「输出至少两个备选方案」
        with open(output / "alternatives.json") as f:
            alts = json.load(f)
        assert len(alts) >= 2, "应至少给出两个备选方案供比较权衡"

        # 验证 report 包含关键章节
        report = (output / "decision_report.md").read_text()
        for section in [
            "Workload",
            "Resource",
            "Recommended",
            "Score",
            "Memory",
            "Capacity",
            "Cost",
            "Rationale",
            "Alternative",
            "Confidence",
            "Assumption",
            "Verification",
        ]:
            assert section.lower() in report.lower(), f"报告缺少章节: {section}"

    def test_zero_span_traffic_flags_assumed_rps(self, output_dir):
        """回归: 同时间戳 trace 的 RPS 是假设值，报告必须声明而不是当实测.

        只有同刻记录（常见于按秒/窗口粒度导出的 trace）时，观测跨度为 0，
        avg_rps 退化为「记录数 / 1 秒」。若报告直接写 "Average RPS: 5.00"，
        运维会按这个虚构吞吐判断容量。
        """
        traffic = output_dir / "same_ts.jsonl"
        traffic.write_text(
            "\n".join(
                json.dumps(
                    {
                        "timestamp_ms": 1719100802000,
                        "input_tokens": 500,
                        "output_tokens": 50,
                    }
                )
                for _ in range(5)
            )
            + "\n",
            encoding="utf-8",
        )
        output = output_dir / "zero_span"
        result = plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(traffic),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )
        assert result.workload_summary["rps_span_unknown"] is True
        report = (output / "decision_report.md").read_text()
        assert "RPS basis is assumed, not measured" in report

    def test_degraded_profile_warnings_are_aggregated(self, output_dir, caplog):
        """回归: 画像覆盖不全时只打一条汇总告警，而不是逐组合刷屏.

        示例场景的 runtime_profiles.yaml 只覆盖部分 (gpu, backend, precision, tp)
        组合，此前每缺一个组合就打一行 WARNING，首跑就有十余行同一件事，用户反而
        看不出该补哪几条画像。
        """
        import logging

        with caplog.at_level(logging.WARNING):
            plan_workflow(
                model_path=str(self.SCENARIO / "model.yaml"),
                cluster_path=str(self.SCENARIO / "cluster.yaml"),
                backends_path=str(self.SCENARIO / "backends.yaml"),
                traffic_path=str(self.SCENARIO / "traffic.jsonl"),
                profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
                slo_path=str(self.SCENARIO / "slo.yaml"),
                output_dir=str(output_dir / "scenario_1"),
                write_output=False,
            )

        aggregated = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.WARNING and "profile 覆盖不足" in r.getMessage()
        ]
        assert len(aggregated) == 1, f"应只汇总一条，实际: {aggregated}"
        # 汇总要能指导补画像：给出缺口规模与具体示例
        assert "个 (gpu_type, backend, precision, tp) 组合" in aggregated[0]
        assert "runtime_profiles.yaml" in aggregated[0]
        # 逐组合明细不应再以 WARNING 形式出现
        per_combo = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING
            and (
                "使用保守默认值: " in r.getMessage()
                or "降级为跨 GPU 缩放: " in r.getMessage()
            )
        ]
        assert per_combo == []

    def test_reconcile_detects_slo_violation(self, output_dir):
        """验证: reconcile 检测到 SLO 违反并建议扩容."""
        output = output_dir / "scenario_1"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )

        result = reconcile_workflow(
            plan_path=str(output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(output),
        )

        # Telemetry 有 SLO 违反，应产生操作
        assert len(result.actions) > 0
        assert (output / "actions.json").exists()
        assert (output / "decision_log.md").exists()

    def test_reconcile_output_files_match_documented_set(self, output_dir):
        """验证: 输出目录的实际产物集合与 README「Reconcile 输出」清单一致.

        README 此前只列了 actions.json / decision_log.md，漏掉了运行期写入的
        reconcile_state.json，用户重跑同一份 telemetry 时突然看到「冷却期压制」
        会以为结果不稳定。这里把「有操作 → 3 个文件」「无操作 → 2 个文件」的
        事实固定下来，避免文档与行为再次漂移。
        """
        plan_output = output_dir / "scenario_1" / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )

        # 有操作：冷却状态文件随之写入；metrics.txt 为 Prometheus 指标导出
        recon_output = output_dir / "scenario_1" / "reconcile_with_actions"
        result = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(recon_output),
        )
        assert len(result.actions) > 0
        assert {p.name for p in recon_output.iterdir()} == {
            "actions.json",
            "decision_log.md",
            "metrics.txt",
            "reconcile_state.json",
        }

        # 无操作（空 telemetry）：不写冷却状态文件
        empty_telemetry = output_dir / "empty.jsonl"
        empty_telemetry.write_text("", encoding="utf-8")
        noop_output = output_dir / "scenario_1" / "reconcile_no_actions"
        noop = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(empty_telemetry),
            output_dir=str(noop_output),
        )
        assert noop.actions == []
        assert {p.name for p in noop_output.iterdir()} == {
            "actions.json",
            "decision_log.md",
            "metrics.txt",
        }

    def test_reconcile_cooldown_across_cycles(self, output_dir):
        """验证: 跨周期 cooldown 生效 — 连续两次 reconcile，第二次被冷却阻断."""
        plan_output = output_dir / "scenario_1" / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )

        recon_output = output_dir / "scenario_1" / "reconcile_cooldown"
        # 第一次：产生操作并记录状态
        first = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(recon_output),
        )
        assert len(first.actions) > 0
        assert (recon_output / "reconcile_state.json").exists()

        # 第二次：同一批 telemetry（当前窗口未变），应被 cooldown 阻断
        second = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(recon_output),
        )
        assert second.actions == []

    def test_reconcile_future_state_window_treated_as_corrupt(self, output_dir):
        """验证: 状态文件被外部篡改出「未来窗口」时优雅降级，而非永久冷却.

        last_action_window 不可能大于当前窗口（窗口序号随时间单调递增）。
        若照单全收，(current - last) 恒为负会让冷却永不结束，「后续周期重试」
        成为虚假承诺。
        """
        plan_output = output_dir / "scenario_1" / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )

        recon_output = output_dir / "scenario_1" / "reconcile_future_window"
        state_path = recon_output / "reconcile_state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        # 预置一个「未来窗口」状态（远超任何真实窗口序号）
        state_path.write_text(
            json.dumps({"last_action_window": 999_999_999}), encoding="utf-8"
        )

        result = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(recon_output),
        )
        # 未来窗口被忽略：不再被冷却阻断，正常产出操作
        assert len(result.actions) > 0
        # 回归: 丢弃冷却历史等于放弃防震荡保护，必须写进产物而非只留 WARNING 日志
        assert result.analysis_summary["state_ignored_reason"] == "future_window"
        assert result.analysis_summary["state_last_action_window"] == 999_999_999
        log = (recon_output / "decision_log.md").read_text(encoding="utf-8")
        assert "Cooldown history discarded" in log

    def test_reconcile_discloses_unreadable_cooldown_state(self, output_dir):
        """回归: 状态文件存在却读不出窗口时，丢弃冷却历史必须写进产物.

        与 future_window 同一口径：只在日志里留 WARNING（默认不显示）会让产物
        看起来像「从未有过操作」，运维会把重复的 scale 当成首次调整。
        """
        plan_output = output_dir / "scenario_1" / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )

        recon_output = output_dir / "scenario_1" / "reconcile_corrupt_state"
        state_path = recon_output / "reconcile_state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        # 字段被外部改成字符串：读不出窗口，但文件本身还在
        state_path.write_text(
            json.dumps({"last_action_window": "abc"}), encoding="utf-8"
        )

        result = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(recon_output),
        )
        assert len(result.actions) > 0
        assert result.analysis_summary["state_ignored_reason"] == "invalid_window"
        log = (recon_output / "decision_log.md").read_text(encoding="utf-8")
        assert "Cooldown history unreadable" in log
        assert "does NOT apply this cycle" in log

    def test_reconcile_uses_plan_slo_snapshot(self, output_dir):
        """验证: reconcile 从 plan 的 slo_snapshot 复用同源阈值."""
        plan_output = output_dir / "scenario_1" / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )
        # plan 输出应包含 slo_snapshot
        with open(plan_output / "deployment_plan.yaml") as f:
            data = yaml.safe_load(f)
        assert "slo_snapshot" in data
        assert data["slo_snapshot"]["constraints"]["p95_ttft_ms"] == 800

    def test_reconcile_explicit_slo_overrides_snapshot(self, output_dir):
        """验证: 显式 --slo 优先于 plan 快照（文档承诺的阈值优先级）.

        README/closed-loop-control 承诺「显式文件 > plan 快照 > 默认」。用一个
        极宽松的显式 SLO（阈值远高于 telemetry）应抑制快照下会触发的扩容，
        从而证明显式文件确实覆盖了快照阈值。
        """
        plan_output = output_dir / "scenario_1" / "plan_ovr"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )
        telemetry = str(self.SCENARIO / "telemetry.jsonl")

        # 快照阈值下：telemetry 存在 SLO 违反 → 产生操作
        baseline = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=telemetry,
            output_dir=str(output_dir / "scenario_1" / "recon_snap"),
        )
        assert len(baseline.actions) > 0

        # 显式极宽松 SLO：覆盖快照 → 无操作
        loose = output_dir / "scenario_1" / "loose_slo.yaml"
        loose.parent.mkdir(parents=True, exist_ok=True)
        loose.write_text(
            "objective: {primary: minimize_hourly_cost}\n"
            "constraints: {p95_ttft_ms: 100000, p95_itl_ms: 100000}\n"
        )
        overridden = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=telemetry,
            output_dir=str(output_dir / "scenario_1" / "recon_ovr"),
            slo_path=str(loose),
        )
        assert overridden.actions == []

    def test_reconcile_corrupt_snapshot_falls_back_gracefully(self, output_dir):
        """验证: plan 中 slo_snapshot 损坏时回退到内置默认，而非崩溃.

        回归: 外部编辑/旧版本产生的 deployment_plan.yaml 可能带非法快照，
        reconcile 应记录告警并退化为默认阈值，不能以 traceback 失败。
        """
        plan_output = output_dir / "scenario_1" / "plan_corrupt"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )
        # 注入非法快照（objective.primary 取值非法）
        plan_file = plan_output / "deployment_plan.yaml"
        data = yaml.safe_load(plan_file.read_text())
        data["slo_snapshot"] = {
            "objective": {"primary": "NONSENSE"},
            "constraints": {"p95_ttft_ms": -5},
        }
        plan_file.write_text(yaml.safe_dump(data, allow_unicode=True))

        # 不应崩溃；退化为内置默认阈值后仍可产出结果
        result = reconcile_workflow(
            plan_path=str(plan_file),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(output_dir / "scenario_1" / "recon_corrupt"),
        )
        assert result is not None
        # 快照损坏等价于无快照：必须标记阈值来源为 default，供输出层告警
        assert result.analysis_summary.get("slo_source") == "default"

    def test_reconcile_marks_snapshot_source(self, output_dir):
        """对照: plan 快照有效时阈值来源应标记为 snapshot（不触发默认告警）."""
        plan_output = output_dir / "scenario_1" / "plan_src"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )
        result = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(output_dir / "scenario_1" / "recon_src"),
        )
        assert result.analysis_summary.get("slo_source") == "snapshot"

    def test_dry_run_needs_no_output_dir(self):
        """回归: dry-run 不落盘，就不该强制要求输出目录.

        此前 ``--output`` 是 required：想先看一眼推荐方案也必须编一个输出目录，
        与「仅打印推荐方案、不写入任何文件」的文档承诺矛盾，也让人以为该路径会被
        创建。现在 dry-run 下完全不需要它。
        """
        result = plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            write_output=False,
        )
        assert result.recommended.replicas >= 1

    def test_bursty_trace_reports_peak_concurrency(self, tmp_path):
        """回归: 突发 trace 的延迟/SLO 判定必须按峰值并发，而不只写平均并发.

        此前估算只用平均并发的 TTFT：一份平均 8 并发、峰值 66 并发的 trace 会被
        推荐 TP=4×2 副本，报告按平均并发算出 174ms、判定「在 SLO 内」，而峰值时
        每副本 33 > 批量上限 16，要排 3 轮、批内负载系数 1.6，实际约 835ms——超了
        800ms 的 SLO。容量余量一直按 peak_rps 算，延迟也必须同源。
        """
        base_ms = 1_780_000_000_000
        rows = [
            {
                "timestamp_ms": base_ms + i * 250,
                "input_tokens": 1000,
                "output_tokens": 190,
                "priority": "interactive",
            }
            for i in range(400)
        ]
        # 把跨度拉到 ~15 分钟：同样的请求量，平均速率被摊薄，峰值仍集中在前 100 秒
        rows.append(
            {
                "timestamp_ms": base_ms + 900_000,
                "input_tokens": 1000,
                "output_tokens": 190,
                "priority": "interactive",
            }
        )
        traffic_path = tmp_path / "burst_traffic.jsonl"
        traffic_path.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

        result = plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(traffic_path),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            write_output=False,
        )

        summary = result.workload_summary
        assert summary["peak_concurrency"] > summary["estimated_concurrency"] * 2
        # 推荐方案在峰值并发下的每副本并发必须装得进一个批次：装不下就会在峰值
        # 排更多轮，而这正是修复前把 ~835ms 报成 174ms 的原因
        plan = result.recommended
        assert summary["peak_concurrency"] / plan.replicas <= plan.max_num_seqs
        assert plan.estimated_p95_ttft_ms <= 800.0

    def test_write_output_without_output_dir_raises(self):
        """对照: 要写产物却没有输出目录时，给出清晰错误而不是 TypeError."""
        with pytest.raises(ValueError, match="必须提供 output_dir"):
            plan_workflow(
                model_path=str(self.SCENARIO / "model.yaml"),
                cluster_path=str(self.SCENARIO / "cluster.yaml"),
                backends_path=str(self.SCENARIO / "backends.yaml"),
                traffic_path=str(self.SCENARIO / "traffic.jsonl"),
                profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
                slo_path=str(self.SCENARIO / "slo.yaml"),
                write_output=True,
            )


class TestEndToEndScenario2:
    """场景二: 长文本生成."""

    SCENARIO = EXAMPLES_DIR / "scenario_2_long_generation"

    def test_plan_disables_prefix_cache(self, output_dir):
        """验证: 低 prefix 复用时关闭 prefix cache."""
        output = output_dir / "scenario_2"
        result = plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )
        assert result.recommended.enable_prefix_cache is False

    def test_reconcile_stable(self, output_dir):
        """验证: 稳定运行时不产生操作."""
        output = output_dir / "scenario_2"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )
        result = reconcile_workflow(
            plan_path=str(output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(output),
        )
        assert len(result.actions) == 0


class TestEndToEndScenario3:
    """场景三: 成本敏感混合流量."""

    SCENARIO = EXAMPLES_DIR / "scenario_3_mixed_traffic"

    def test_plan_cost_sensitive(self, output_dir):
        """验证: 成本敏感场景产出方案."""
        output = output_dir / "scenario_3"
        result = plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )
        # 应有备选方案可供比较（至少两个，见 background.md §4.3）
        assert len(result.alternatives) >= 2
        # 成本估算应有值
        assert result.recommended.estimated_hourly_cost > 0


class TestGoldenOutputs:
    """已入库的 outputs/ 黄金样例必须与当前代码生成结果一致.

    回归: outputs/ 目录已提交到仓库，但此前没有任何自动化检查保证它们与
    代码同步——代码改动（评分/显存/决策逻辑）可能让黄金样例静默漂移而 CI
    依然全绿。这里在临时目录重新生成 3 个场景，逐文件比对入库快照。
    reconcile 阶段会读写 reconcile_state.json 实现跨周期冷却，故生成前不预置
    该文件（全新目录天然满足），与人工 diff 流程一致。
    """

    SCENARIOS = {
        "scenario_1": "scenario_1_customer_service",
        "scenario_2": "scenario_2_long_generation",
        "scenario_3": "scenario_3_mixed_traffic",
    }

    @pytest.mark.parametrize("out_name", list(SCENARIOS))
    def test_committed_outputs_match_fresh_generation(self, out_name, tmp_path):
        import filecmp

        scenario = EXAMPLES_DIR / self.SCENARIOS[out_name]
        golden = Path(__file__).parent.parent / "outputs" / out_name

        gen = tmp_path / out_name
        plan_workflow(
            model_path=str(scenario / "model.yaml"),
            cluster_path=str(scenario / "cluster.yaml"),
            backends_path=str(scenario / "backends.yaml"),
            traffic_path=str(scenario / "traffic.jsonl"),
            profiles_path=str(scenario / "runtime_profiles.yaml"),
            slo_path=str(scenario / "slo.yaml"),
            output_dir=str(gen / "plan"),
        )
        reconcile_workflow(
            plan_path=str(gen / "plan" / "deployment_plan.yaml"),
            telemetry_path=str(scenario / "telemetry.jsonl"),
            output_dir=str(gen / "reconcile"),
        )

        # 逐文件比对（以入库快照为基准，确保每个提交产物都被覆盖）。
        # 跳过本地临时/系统文件（.DS_Store、reconcile_state.json）——它们被
        # gitignore，不会出现在 CI 的干净检出里，若当作基准会让本机测试假失败。
        ignored_names = {".DS_Store", "reconcile_state.json"}
        for golden_file in sorted(golden.rglob("*")):
            if not golden_file.is_file() or golden_file.name in ignored_names:
                continue
            rel = golden_file.relative_to(golden)
            gen_file = gen / rel
            assert gen_file.exists(), f"{out_name} 缺少生成文件: {rel}"
            assert filecmp.cmp(golden_file, gen_file, shallow=False), (
                f"{out_name}/{rel} 与入库快照不一致（黄金样例漂移）"
            )


class TestDuplicateTelemetryWindows:
    """同一窗口的重复 telemetry 行：只保留最新一条并如实披露."""

    SCENARIO = EXAMPLES_DIR / "scenario_1_customer_service"

    def test_duplicate_rows_merged_and_disclosed(self, tmp_path):
        """回归: 3 行落在同一窗口时只算 1 个窗口，输出需披露合并条数.

        此前按行计数，一次观测即可凑满「3 个连续窗口」并给出错误的调整建议，
        日志还会声称「连续违反 3 个窗口」。
        """
        plan_out = tmp_path / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_out),
        )

        record = {
            "request_rate": 10.0,
            "queue_depth": 0,
            "p95_ttft_ms": 900,
            "p95_itl_ms": 20,
            "gpu_utilization": 0.5,
            "kv_cache_utilization": 0.5,
            "oom_count": 0,
            "error_rate": 0.0,
        }
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "".join(
                json.dumps({"timestamp": stamp, **record}) + "\n"
                for stamp in [
                    "2026-06-20T10:00:00Z",
                    "2026-06-20T10:01:00Z",
                    "2026-06-20T10:02:00Z",
                ]
            ),
            encoding="utf-8",
        )

        recon_out = tmp_path / "recon"
        result = reconcile_workflow(
            plan_path=str(plan_out / "deployment_plan.yaml"),
            telemetry_path=str(telemetry),
            output_dir=str(recon_out),
        )
        assert result.actions == []
        assert result.analysis_summary["duplicate_windows_merged"] == 2
        log = (recon_out / "decision_log.md").read_text(encoding="utf-8")
        assert "Duplicate telemetry merged" in log


class TestErrorRateAlongsideAction:
    """错误率异常与动作并存：动作不能掩盖未解决的失败信号."""

    SCENARIO = EXAMPLES_DIR / "scenario_1_customer_service"

    def test_flagged_even_when_action_produced(self, tmp_path):
        """回归: 旧实现只在「无动作」时标记 error_rate_elevated.

        连续 3 窗 TTFT 违反会产出降并发建议，同一批 telemetry 里 37% 请求失败
        因此完全不出现于 decision_log.md 与终端摘要（只有一行原始数字）。
        """
        plan_out = tmp_path / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_out),
        )
        record = {
            "request_rate": 12.0,
            "queue_depth": 3,
            "p95_ttft_ms": 1500,
            "p95_itl_ms": 20,
            "gpu_utilization": 0.8,
            "kv_cache_utilization": 0.5,
            "oom_count": 0,
            "error_rate": 0.37,
        }
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "".join(
                json.dumps({"timestamp": stamp, **record}) + "\n"
                for stamp in [
                    "2026-06-20T13:00:00Z",
                    "2026-06-20T13:05:00Z",
                    "2026-06-20T13:10:00Z",
                ]
            ),
            encoding="utf-8",
        )

        recon_out = tmp_path / "recon"
        result = reconcile_workflow(
            plan_path=str(plan_out / "deployment_plan.yaml"),
            telemetry_path=str(telemetry),
            output_dir=str(recon_out),
        )
        assert result.actions, "3 个连续窗口违反 TTFT 应产出动作"
        assert result.analysis_summary["error_rate_elevated"] is True
        log = (recon_out / "decision_log.md").read_text(encoding="utf-8")
        assert "## Unresolved Signals" in log
        assert "Elevated error rate (37%)." in log


class TestMemoryDetailsReportsPP:
    """验证: 报告中的单卡权重显存计入 PP（pp>1 时不应按 pp=1 高估）."""

    def test_weight_per_gpu_accounts_for_pp(self, tmp_path):
        import yaml

        from autopilot.estimator.memory import MemoryEstimator
        from autopilot.loader import load_model_spec

        scenario = EXAMPLES_DIR / "scenario_1_customer_service"
        # 缩小单卡显存(C=16GB, 仅 H800)以迫使推荐方案选 pp=2
        cluster = yaml.safe_load((scenario / "cluster.yaml").read_text())
        cluster["gpu_pools"] = [
            p for p in cluster["gpu_pools"] if "H800" in p["gpu_type"]
        ]
        for p in cluster["gpu_pools"]:
            p["memory_gb"] = 16.0
            p["count"] = 16
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(yaml.safe_dump(cluster))

        result = plan_workflow(
            model_path=str(scenario / "model.yaml"),
            cluster_path=str(cluster_path),
            backends_path=str(scenario / "backends.yaml"),
            traffic_path=str(scenario / "traffic.jsonl"),
            profiles_path=str(scenario / "runtime_profiles.yaml"),
            slo_path=str(scenario / "slo.yaml"),
            output_dir=str(tmp_path / "out"),
        )
        rec = result.recommended
        assert rec.pipeline_parallel == 2  # 该配置下应选 pp=2

        estimator = MemoryEstimator(load_model_spec(scenario / "model.yaml"))
        expected = estimator.model_weight_memory(
            precision=rec.precision,
            tp=rec.tensor_parallel,
            pp=rec.pipeline_parallel,
        )
        reported = result.memory_details["model_weight_per_gpu_gb"]
        assert abs(reported - expected) < 1e-6


class TestOutputSchema:
    """输出产物格式验证（对应 docs/plan.md §10.5）.

    黄金样例已入库，需保证其 schema 与背景文档承诺一致：deployment_plan.yaml
    必备字段、alternatives.json 的权衡/评分信息、actions.json 的必要字段。
    """

    GOLDEN = Path(__file__).parent.parent / "outputs" / "scenario_1"

    def test_deployment_plan_schema(self):
        """验证 deployment_plan.yaml 至少包含 background.md 要求的字段."""
        plan = yaml.safe_load((self.GOLDEN / "plan" / "deployment_plan.yaml").read_text())
        for field in [
            "gpu_pool",
            "replicas",
            "tensor_parallel",
            "pipeline_parallel",
            "precision",
            "kv_cache_dtype",
            "max_num_seqs",
            "enable_prefix_cache",
        ]:
            assert field in plan, f"缺少必需字段: {field}"

    def test_alternatives_has_tradeoff(self):
        """验证备选方案包含权衡/评分说明，且至少两个."""
        alts = json.loads((self.GOLDEN / "plan" / "alternatives.json").read_text())
        assert len(alts) >= 2
        for alt in alts:
            assert "tradeoff" in alt or "score" in alt

    def test_reconcile_action_schema(self):
        """验证 actions.json 每条包含必要字段."""
        actions = json.loads(
            (self.GOLDEN / "reconcile" / "actions.json").read_text()
        )
        for action in actions:
            assert "action" in action
            assert "reason" in action
            assert "confidence" in action
            if action.get("requires_restart"):
                assert "risk_level" in action
