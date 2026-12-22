"""Reporter 单元测试（覆盖 plan/reconcile 报告的各分支）."""
import re

from autopilot.models import (
    BackendsConfig,
    DeploymentPlan,
    ModelSpec,
    PlanResult,
    SloConfig,
    SloConstraints,
    SloObjective,
    WorkloadSummary,
)
from autopilot.models.slo import DEFAULT_P95_ITL_MS, DEFAULT_P95_TTFT_MS
from autopilot.models.telemetry import ReconcileAction, ReconcileResult
from autopilot.reporter.plan_reporter import (
    _describe_tradeoff,
    confidence_level,
    generate_plan_report,
)
from autopilot.reporter.reconcile_reporter import generate_reconcile_report


def _plan(**kw) -> DeploymentPlan:
    defaults = dict(
        gpu_pool="h800",
        gpu_type="H800-80GB",
        backend="vllm",
        replicas=2,
        tensor_parallel=4,
        pipeline_parallel=1,
        precision="bf16",
        kv_cache_dtype="auto",
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
        prefill_chunk_size=2048,
        estimated_hourly_cost=14.0,
        estimated_capacity_headroom=0.5,
        estimated_p95_ttft_ms=300.0,
        estimated_p95_itl_ms=15.0,
        confidence=0.9,
    )
    defaults.update(kw)
    return DeploymentPlan(**defaults)


def _workload() -> WorkloadSummary:
    return WorkloadSummary(
        input_tokens_p50=2000,
        input_tokens_p90=3000,
        input_tokens_p99=5000,
        output_tokens_p50=300,
        output_tokens_p90=500,
        output_tokens_p99=800,
        avg_rps=10.0,
        peak_rps=15.0,
        burst_ratio=1.5,
        prefix_reuse_rate=0.7,
        total_requests=500,
        requests_with_prefix=400,
        estimated_concurrency=6.0,
        is_prefill_heavy=True,
        is_latency_sensitive=True,
        has_time_pattern=False,
    )


def _slo() -> SloConfig:
    return SloConfig(
        objective=SloObjective(primary="minimize_hourly_cost"),
        constraints=SloConstraints(p95_ttft_ms=800, p95_itl_ms=45),
    )


def _model() -> ModelSpec:
    return ModelSpec(
        name="qwen3-32b",
        parameter_count="32B",
        num_layers=64,
        hidden_size=5120,
        num_attention_heads=40,
        num_kv_heads=8,
        supported_precisions=["bf16", "fp8"],
        max_model_len=32768,
    )


def _backends() -> BackendsConfig:
    return BackendsConfig.from_dict(
        {
            "backends": {
                "vllm": {
                    "version": ">=0.6.0",
                    "supported_precisions": ["bf16"],
                    "tp_values": [1],
                    "pp_values": [1],
                }
            }
        }
    )


class TestPlanReporter:
    """Plan 报告生成."""

    def _render(self, plan: DeploymentPlan, alts=None, workload=None, slo=None) -> str:
        result = PlanResult(
            recommended=plan,
            alternatives=alts or [],
            memory_details={
                "model_weight_per_gpu_gb": 14.9,
                "kv_cache_per_token_bytes": 65536,
            },
        )
        return generate_plan_report(
            result, workload or _workload(), slo or _slo(), _model(), _backends()
        )

    def test_peak_concurrency_disclosed_when_trace_is_bursty(self):
        """回归: 突发流量下必须同时写出平均/峰值并发，说明 SLO 按哪个算.

        延迟估算按峰值并发（SLO 覆盖峰值时刻的请求），容量余量也按 peak_rps；
        只写「Estimated concurrency: 6.0」会让读者以为 SLO 判定的分母就是这个
        平均值，看不出突发时并发高出一个量级。
        """
        report = self._render(
            _plan(), workload=_workload().model_copy(update={"peak_concurrency": 60.0})
        )
        assert "- Peak concurrency: 60.0 at peak RPS" in report
        assert "sized on this, not on the average-load figure above" in report

    def test_no_peak_concurrency_line_for_smooth_traffic(self):
        """对照: 峰值与平均并发一致时不重复输出同一行."""
        report = self._render(
            _plan(), workload=_workload().model_copy(update={"peak_concurrency": 6.0})
        )
        assert "Peak concurrency" not in report

    def test_pp_plan_discloses_unmeasured_pipeline(self):
        """回归: PP>1 的延迟/吞吐来自 TP 画像，必须声明流水线 bubble 未建模.

        profile 的键是 (gpu, backend, precision, tp)，没有 pp 维度。实测一个只能走
        PP=2 的 70B 模型，报告给出 P95 TTFT 433ms、容量余量 55.54% 和
        "High confidence (1.00): Profile data available for this configuration"，
        读者会以为 PP=2 拓扑也被校准过，而这两项其实只是单段画像的直接搬用。
        """
        report = self._render(_plan(pipeline_parallel=2))
        assert "⚠️ **PP=2 was never measured**" in report
        assert "carry no pipeline dimension" in report
        assert "efficiency loss" in report
        assert "the capacity headroom is an upper bound" in report
        assert "PP=2 pipeline behaviour is not separately calibrated" in report

    def test_fractional_constraint_and_pipeline_loss_keep_precision(self):
        """回归: plan 报告的百分比不能截断用户声明的约束与流水线损耗.

        minimum_capacity_headroom=0.125 在摘要与 Required minimum 两处曾被
        :.0% 印成 12%，PP=8 的 87.5% 流水线效率损失也被印成 88%；现统一
        走 format_percent（最多两位小数、去掉尾随 0）。
        """
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=800,
                p95_itl_ms=45,
                p99_e2e_ms=30000,
                minimum_quality_retention=0.99,
                minimum_capacity_headroom=0.125,
                maximum_gpu_count=16,
            ),
        )
        report = self._render(_plan(pipeline_parallel=8), slo=slo)
        assert "- Min capacity headroom: 12.5%" in report
        assert "- Required minimum: 12.5%" in report
        assert "87.5% efficiency loss" in report
        assert "Required minimum: 12%" not in report

    def test_pp1_plan_has_no_pipeline_note(self):
        """对照: PP=1 时画像本就描述该拓扑，不应多出告警行."""
        report = self._render(_plan())
        assert "was never measured" not in report
        assert "not separately calibrated" not in report
        assert any(
            line.endswith("Profile data available for this configuration")
            for line in report.splitlines()
        )

    def test_required_sections_present(self):
        report = self._render(_plan())
        for section in [
            "# Deployment Decision Report",
            "## Workload Summary",
            "## Recommended Configuration",
            "## Scoring Breakdown",
            "## Memory Estimation",
            "## Capacity & Headroom",
            "## Cost Estimation",
            "## Estimated Latency",
            "## Confidence Assessment",
        ]:
            assert section in report

    def test_memory_headroom_line_shown(self):
        report = self._render(_plan(estimated_memory_headroom=0.42))
        assert "Estimated memory headroom: 42.00%" in report

    def test_gpu_pool_capacity_shown(self):
        """验证: 报告给出池可用卡数——reconcile 扩容的物理上限，必须可见."""
        report = self._render(_plan(gpu_pool_capacity=8))
        assert "- GPU Pool Capacity: 8 GPUs" in report

    def test_gpu_pool_capacity_absent_for_legacy_plan(self):
        """验证: 旧 plan（无该字段）不凭空写出池容量."""
        assert "GPU Pool Capacity" not in self._render(_plan())

    def test_concurrency_line_states_serving_time_assumption(self):
        """验证: 并发数字旁必须写明它是假设值，而不是实测.

        并发由「单 token 服务时间」推算，再经「并发 × 1.5」决定 max_num_seqs；
        只给数字会让运维把它当成实测并发，并据此信任批量上限。
        """
        report = self._render(_plan())
        assert "Estimated concurrency: 6.0" in report
        assert "assumed 20ms decode + 0.5ms prefill per token" in report
        assert "see Unverified Assumptions" in report

    def test_unverified_assumptions_disclose_per_token_serving_time(self):
        """验证: 假设清单覆盖服务时间假设，并说明它对批量上限的影响方向."""
        report = self._render(_plan())
        section = report.split("## Unverified Assumptions")[1].split("\n## ")[0]
        assert "Per-token serving time is assumed to be 20ms/token for decode" in section
        assert "0.5ms/token for prefill" in section
        assert "max num seqs" in section

    def test_oversized_context_is_disclosed(self):
        """回归: P99 上下文超过 max_model_len 时曾静默截断.

        候选生成器把 KV cache 的上下文取 min(P99 input + P99 output,
        max_model_len)，超出窗口的部分被静默截掉：这些请求在后端根本跑不完一轮
        （被截断或拒绝），但报告里既没有告警也没有「只对装得下的流量成立」的限定，
        运维会把这份容量/延迟当成全量流量的结论。
        """
        short_ctx = _model().model_copy(update={"max_model_len": 4096})
        result = PlanResult(recommended=_plan(), alternatives=[], memory_details={})
        report = generate_plan_report(
            result, _workload(), _slo(), short_ctx, _backends()
        )
        assert "exceeds the model context window" in report
        # _workload(): P99 input 5000 + P99 output 800 = 5800 > 4096
        assert "P99 input + P99 output = 5800 tokens > max_model_len = 4096" in report

    def test_oversized_context_boundary_keeps_precision(self):
        """回归: 上下文只超出窗口 0.01 token 时，告警不得写成两个相等的数.

        百分位线性插值会产生小数（如 P99 输入 4095.01 + 输出 1 = 4096.01），
        旧报告用 :.0f 印成「4096 tokens > max_model_len = 4096」，看起来并未越界。
        """
        ctx_model = _model().model_copy(update={"max_model_len": 4096})
        workload = _workload().model_copy(
            update={"input_tokens_p99": 4095.01, "output_tokens_p99": 1.0}
        )
        result = PlanResult(recommended=_plan(), alternatives=[], memory_details={})
        report = generate_plan_report(
            result, workload, _slo(), ctx_model, _backends()
        )
        assert "P99 input + P99 output = 4096.01 tokens > max_model_len = 4096" in report
        assert "P99 input + P99 output = 4096 tokens > max_model_len = 4096" not in report

    def test_normal_context_has_no_oversize_warning(self):
        """对照: 装得下的流量不得出现该告警，避免噪声."""
        report = self._render(_plan())
        assert "exceeds the model context window" not in report

    def test_kv_sizing_context_disclosed_with_long_context_risk(self):
        """回归: 峰值显存只按 P99 上下文估算，报告却当成最坏情况.

        KV cache 取 min(P99 input + P99 output, max_model_len)（此处 5800 而非
        32768），但模型可以接受 32k 的请求。此前报告只给「每 token 多少字节」和
        「峰值显存 X GB、显存余量 Y%」，读者会把后者当成最坏情况的上界——实际
        几条长上下文请求就能把余量吃光。必须写出估算口径与风险方向。
        """
        report = self._render(_plan(kv_sizing_context_tokens=5800))
        assert "KV cache sizing context: 5800 tokens per sequence" in report
        assert "max_model_len=32768" in report
        assert "Memory headroom is not a worst-case bound" in report
        assert "~5.65× the KV of the assumed sequence" in report

    def test_kv_ratio_just_above_one_keeps_precision(self):
        """回归: KV 放大倍数略大于 1 时不得印成「~1.0×」.

        32768/31500 ≈ 1.04：``:.1f`` 会写成「~1.0× the KV of the assumed
        sequence」——告警在说余量不是最坏情况上界，数值却与假设相同。
        """
        report = self._render(_plan(kv_sizing_context_tokens=31500))
        assert "~1.04× the KV of the assumed sequence" in report
        assert "~1.0× the KV of the assumed sequence" not in report

    def test_kv_sizing_context_at_window_has_no_risk_warning(self):
        """对照: 上下文已按 max_model_len 预留时不得再报长请求风险."""
        report = self._render(_plan(kv_sizing_context_tokens=32768))
        assert "KV cache sizing context: 32768 tokens per sequence" in report
        assert "not a worst-case bound" not in report

    def test_kv_sizing_context_absent_for_legacy_plan(self):
        """验证: 旧 plan（无该字段）不凭空写出上下文口径."""
        assert "KV cache sizing context" not in self._render(_plan())

    def test_unverified_assumptions_disclose_kv_sizing_context(self):
        """验证: 假设清单说明峰值显存/显存余量只对观测负载成立."""
        report = self._render(_plan(kv_sizing_context_tokens=5800))
        section = report.split("## Unverified Assumptions")[1].split("\n## ")[0]
        assert "KV cache is sized on the trace's P99 context" in section
        assert "not worst-case guarantees" in section

    def test_end_to_end_latency_is_estimated_not_just_ttft_itl(self):
        """回归: p99_e2e_ms 声明了却从不被检查，报告里也没有任何一行提及.

        此前报告只写 P95 TTFT 与 P95 ITL，读者会以为 SLO 的三条都被对照过；
        实测 scenario_3（输出 P99 2977 token）TTFT 277ms + ITL 16ms × 2976
        ≈ 47.9s，远超声明的 30s，报告却只字未提。现在按「TTFT + ITL × (P99
        输出 token - 1)」给出端到端估计值：_plan() 300ms + 15ms × 799 = 12285ms。
        """
        report = self._render(_plan())
        assert "Estimated P99 end-to-end latency: 12285ms" in report
        # 默认 p99_e2e_ms（10000ms）不是任何人的预算，不得据此报警
        assert "exceeds the declared P99 budget" not in report

    def test_end_to_end_formula_is_reproducible_with_fractional_operands(self):
        """回归: 公式操作数必须能复现结果，不得先舍入再展示.

        ITL 16.3038ms、TTFT 158.388ms 时旧实现按 :.0f 展示「158 + 16 × 3942」，
        结果却是用未舍入值算的 64429ms——读者复算得 63230，差 1199ms。这个仓库
        的信条是「不写阈值就无法复核」，公式必须可复算：操作数与结果都保留所需
        小数（结果最多两位，复算误差不超过 0.005ms）。
        """
        plan = _plan(
            estimated_p95_ttft_ms=158.388, estimated_p95_itl_ms=16.3038
        )
        report = self._render(plan)
        line = next(
            entry for entry in report.splitlines()
            if "Estimated P99 end-to-end latency" in entry
        )
        m = re.search(
            r"latency: ([\d.]+)ms \(.* = ([\d.]+) \+ ([\d.]+) × (\d+)\)", line
        )
        assert m, line
        shown_result, ttft, itl, tokens = m.groups()
        recomputed = float(ttft) + float(itl) * float(tokens)
        assert abs(recomputed - float(shown_result)) < 0.005, (line, recomputed)

    def test_end_to_end_formula_keeps_precision_beyond_six_significant_digits(self):
        """回归: 公式操作数按 :g 默认 6 位有效数字与两位小数 token 会失真.

        158.3884 + 16.30384 × 799.333 若被印成「158.388 + 16.3038 × 799.33」，
        读者复算与展示结果相差约 0.09ms，超过报告承诺的 0.005ms 复算容差。
        操作数现统一保留 15 位有效数字；对照值恰为整数时仍不补 `.0`。
        """
        workload = _workload().model_copy(update={"output_tokens_p99": 800.333})
        plan = _plan(estimated_p95_ttft_ms=158.3884, estimated_p95_itl_ms=16.30384)
        report = self._render(plan, workload=workload)
        line = next(
            entry for entry in report.splitlines()
            if "Estimated P99 end-to-end latency" in entry
        )
        assert "158.3884 + 16.30384 × 799.333)" in line
        m = re.search(
            r"latency: ([\d.]+)ms \(.* = ([\d.]+) \+ ([\d.]+) × ([\d.]+)\)", line
        )
        assert m, line
        shown_result, ttft, itl, tokens = m.groups()
        recomputed = float(ttft) + float(itl) * float(tokens)
        assert abs(recomputed - float(shown_result)) < 0.005, (line, recomputed)

    def test_p95_latency_line_keeps_boundary_precision_against_slo(self):
        """回归: 估算值通过 SLO 过滤后，报告行取整不得让它看起来越线.

        estimated_p95_ttft=799.6ms、SLO=799.7ms 能通过严格比较，旧报告用 :.0f
        印成「800ms (SLO: 799.7ms)」——数字明显超过上限却被写成通过；ITL 同理
        （44.96ms 印成 45ms 对 45.0ms 上限）。两行现与公式和越线告警同用
        format_number，能看出来 799.6 < 799.7、44.96 < 45。
        """
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=799.7, p95_itl_ms=45.0),
        )
        plan = _plan(estimated_p95_ttft_ms=799.6, estimated_p95_itl_ms=44.96)
        report = self._render(plan, slo=slo)
        assert "P95 TTFT: 799.6ms (SLO: 799.7ms)" in report
        assert "P95 ITL: 44.96ms (SLO: 45.0ms)" in report
        assert "P95 TTFT: 800ms" not in report
        assert "P95 ITL: 45ms" not in report

    def test_declared_end_to_end_budget_violation_flagged(self):
        """回归: 显式声明的 p99_e2e_ms 被方案超出时必须告警，而不是沉默."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=800, p95_itl_ms=45, p99_e2e_ms=8000),
        )
        report = self._render(_plan(), slo=slo)
        assert "exceeds the declared P99 budget" in report
        assert "12285ms > p99_e2e_ms = 8000.0ms" in report
        assert "only enforces P95 TTFT and P95 ITL" in report

    def test_declared_end_to_end_budget_violation_keeps_precision(self):
        """回归: 越过 P99 预算的估算值不得被 :.0f 舍入回阈值本身.

        e2e=12285.3995ms、预算 12285.2ms 时旧告警写「12285ms > p99_e2e_ms =
        12285.2ms」——读者看到的数字明明小于预算却被告知超额。现在越线行用
        format_number 保留小数，能看出 12285.4 > 12285.2；整数值 12285 仍保
        持简洁（既有 8000.0ms 对照不受影响）。
        """
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=800, p95_itl_ms=45, p99_e2e_ms=12285.2
            ),
        )
        report = self._render(_plan(estimated_p95_itl_ms=15.0005), slo=slo)
        assert "12285.4ms > p99_e2e_ms = 12285.2ms" in report
        assert "12285ms > p99_e2e_ms" not in report

    def test_declared_end_to_end_budget_beats_rounding_to_budget(self):
        """回归: 刚越线且两位小数会舍入成预算的估算值仍须看出越线.

        10.004 + 10.0 × 799 = 8000.004ms，对 8000ms 预算明确越线；旧实现只按
        两位小数打印估算值（8000ms），与预算 8000.0ms 并排成了
        「8000ms > p99_e2e_ms = 8000.0ms」。
        """
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=800, p95_itl_ms=45, p99_e2e_ms=8000),
        )
        report = self._render(
            _plan(estimated_p95_ttft_ms=10.004, estimated_p95_itl_ms=10.0), slo=slo
        )
        assert "exceeds the declared P99 budget" in report
        assert "8000.004ms > p99_e2e_ms = 8000.0ms" in report
        assert "8000ms > p99_e2e_ms" not in report

    def test_declared_end_to_end_budget_float_error_boundary_not_flagged(self):
        """回归: 估算 P99 端到端延迟落在预算浮点误差带内时不得告警.

        300 + 15.000000000000002 × 799 = 12285.000000000002，报告按
        format_number 打印为 12285ms；旧实现严格 ``>`` 会对预算 12285 输出
        「12285ms > p99_e2e_ms = 12285.0ms」自相矛盾的超额告警。明确越线
        （ITL=15.0001 → 12285.0799ms）仍须告警。
        """
        budget = 12285.0
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=800, p95_itl_ms=45, p99_e2e_ms=budget
            ),
        )
        edge_report = self._render(
            _plan(estimated_p95_itl_ms=15.000000000000002), slo=slo
        )
        assert "exceeds the declared P99 budget" not in edge_report
        assert "Estimated P99 end-to-end latency: 12285ms" in edge_report
        ctrl_report = self._render(
            _plan(estimated_p95_itl_ms=15.0001), slo=slo
        )
        assert "exceeds the declared P99 budget" in ctrl_report
        assert "12285.08ms > p99_e2e_ms = 12285.0ms" in ctrl_report

    def test_p99_warning_drops_add_replicas_when_pool_is_full(self):
        """回归: 方案吃满池容量时，不能还建议「加副本」.

        推荐方案 replicas=2 × TP4 = 8 张卡，而池容量正是 8：同一份报告上面写着
        `Total GPUs: 8`、`GPU Pool Capacity: 8 GPUs`，下面却建议「add replicas
        / a faster pool」——池里一张余卡都没有，照做只能先去扩池。这类建议必须
        先算额度，剩不下一个副本就直说要先抬额度。
        """
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=800, p95_itl_ms=45, p99_e2e_ms=8000),
        )
        report = self._render(_plan(gpu_pool_capacity=8), slo=slo)
        assert "exceeds the declared P99 budget" in report
        assert "only 0 remain under the GPU pool's capacity" in report
        assert "Either add replicas" not in report

    def test_p99_warning_drops_add_replicas_when_gpu_budget_is_full(self):
        """回归: 吃满 maximum_gpu_count（池更大也没用）时同样不许说「加副本」."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=800,
                p95_itl_ms=45,
                p99_e2e_ms=8000,
                maximum_gpu_count=8,
            ),
        )
        report = self._render(_plan(), slo=slo)
        assert "only 0 remain under maximum_gpu_count" in report
        assert "Either add replicas" not in report

    def test_p99_warning_keeps_add_replicas_when_a_replica_fits(self):
        """对照: 还剩得下一个副本时保留「加副本或换更快的池」，不得误报额度用尽."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=800, p95_itl_ms=45, p99_e2e_ms=8000),
        )
        report = self._render(_plan(gpu_pool_capacity=12), slo=slo)
        assert "Either add replicas / a faster pool" in report
        assert "remain under" not in report

    def test_declared_end_to_end_budget_met_has_no_warning(self):
        """对照: 声明的预算够宽时只给估计值，不得刷出警告."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=800, p95_itl_ms=45, p99_e2e_ms=20000
            ),
        )
        report = self._render(_plan(), slo=slo)
        assert "Estimated P99 end-to-end latency: 12285ms" in report
        assert "exceeds the declared P99 budget" not in report
        assert "P95 ITL × (P99 output tokens - 1)" in report

    def test_fractional_token_percentiles_keep_precision(self):
        """回归: token 百分位是线性插值小数，摘要与公式操作数曾各自取整.

        P99 输出 3943.1 在 Workload Summary 里印成 3943，公式却写 3942.1 + 1；
        读者按顶部数字复算会差 0.1 token（长输出时 ITL 乘积放大约 1.6ms）。
        现所有百分位、E2E 公式操作数与未验证假设说明统一用 format_number。
        """
        workload = _workload()
        workload.input_tokens_p50 = 2000.25
        workload.input_tokens_p90 = 3000.5
        workload.input_tokens_p99 = 5000.75
        workload.output_tokens_p50 = 300.5
        workload.output_tokens_p90 = 500.25
        workload.output_tokens_p99 = 800.5
        report = self._render(_plan(), workload=workload)
        assert "Input tokens: P50=2000.25, P90=3000.5, P99=5000.75" in report
        assert "Output tokens: P50=300.5, P90=500.25, P99=800.5" in report
        assert "× 799.5)" in report
        assert "(800.5 tokens)" in report
        assert "× 800)" not in report
        # 对照：整数值仍简写为整数，不强行补 .0
        assert "P50=2000.0" not in report

    def test_format_number_never_prints_negative_zero(self):
        """回归: format_number(-0.0 / -0.001) 曾输出 ``-0``，format_percent
        随之输出 ``-0%``；舍入到两位后就是 0，不应展示成负零."""
        from autopilot.formatting import format_number, format_percent

        assert format_number(-0.0) == "0"
        assert format_number(-0.001) == "0"
        assert format_percent(-0.0) == "0%"
        assert format_percent(-0.00001) == "0%"
        # 负控: 真正保留两位后非零的负数仍带负号
        assert format_number(-0.006) == "-0.01"
        assert format_percent(-0.05) == "-5%"
        assert format_number(0.004) == "0"

    def test_format_reference_disambiguates_threshold_collision(self):
        """回归: 仅两位小数仍会与阈值撞显示时，按需增加小数位区分."""
        from autopilot.formatting import format_number, format_percent

        assert format_percent(0.05004, reference=0.05) == "5.004%"
        assert format_number(8000.004, reference=8000.0) == "8000.004"
        # 负控: 已有精度足够区分时保持一致，不强行加长
        assert format_percent(0.6, reference=0.05) == "60%"
        assert format_number(12285.3995, reference=12285.2) == "12285.4"
        # 值恰等于参照值时立即返回，不陷入补精度循环
        assert format_percent(0.05, reference=0.05) == "5%"
        assert format_number(8000.0, reference=8000.0) == "8000"

    def test_unverified_assumptions_disclose_end_to_end_is_derived(self):
        """验证: 假设清单写明端到端是推算值，且 p99_e2e_ms 不参与候选过滤."""
        report = self._render(_plan())
        section = report.split("## Unverified Assumptions")[1].split("\n## ")[0]
        assert "End-to-end latency is derived, not measured" in section
        assert "p99_e2e_ms in slo.yaml is never used to reject candidates" in section

    def test_assumed_constraints_disclosed_when_slo_omits_fields(self):
        """回归: slo.yaml 漏写的约束取了内置默认值，报告必须点名而不是伪装成声明值.

        ``_slo()`` 只声明 TTFT/ITL，其余四项走内置默认。报告若一律写
        ``SLO: ... max GPU count 16``，读者会当成自己写的目标：真实 SLO 更宽松时
        方案被过度预留，更严格时推荐方案不达标而报告仍在自夸「已满足」。
        """
        report = self._render(_plan())
        assumed_lines = [
            line
            for line in report.splitlines()
            if "Assumed from built-in defaults" in line
        ]
        assert len(assumed_lines) == 1
        assumed = assumed_lines[0]
        assert "P95 TTFT" not in assumed and "P95 ITL" not in assumed
        assert "min quality retention 0.99" in assumed
        assert "min capacity headroom 20%" in assumed
        assert "max GPU count 16" in assumed
        section = report.split("## Unverified Assumptions")[1].split("\n## ")[0]
        assert "over-provisioned" in section
        assert "can violate it" in section

    def test_fully_declared_slo_has_no_assumed_constraints_line(self):
        """对照: 六项约束都写在 slo.yaml 里时不产生「内置默认」提示."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=800,
                p95_itl_ms=45,
                p99_e2e_ms=30000,
                minimum_quality_retention=0.99,
                minimum_capacity_headroom=0.20,
                maximum_gpu_count=16,
            ),
        )
        report = self._render(_plan(), slo=slo)
        assert "Assumed from built-in defaults" not in report
        assert "fall back to built-in defaults" not in report

    def test_unverified_assumptions_disclose_backend_version_floor(self):
        """回归: backends.yaml 的 version 只是声明，AutoPilot 从不校验实际版本.

        此前该字段只有输入、没有任何产物痕迹：运维写 version: ">=0.6.0" 后，
        report 里一个字都没有，会以为版本已被检查（而 prefix cache / chunked
        prefill 的能力正建立在版本之上）。现在按方案实际用到的后端逐个披露。
        """
        report = self._render(_plan())
        section = report.split("## Unverified Assumptions")[1].split("\n## ")[0]
        assert "vllm >=0.6.0" in section
        assert "declared, not verified" in section

    def test_backend_version_floor_omitted_when_not_declared(self):
        """对照: 未声明版本时不凭空编造一条「>=0.1.0」的假设."""
        backends = BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": ["bf16"],
                        "tp_values": [1],
                        "pp_values": [1],
                    }
                }
            }
        )
        result = PlanResult(recommended=_plan(), alternatives=[], memory_details={})
        report = generate_plan_report(
            result, _workload(), _slo(), _model(), backends
        )
        section = report.split("## Unverified Assumptions")[1].split("\n## ")[0]
        assert "Backend version floors" not in section

    def test_no_alternatives_explained(self):
        """回归: 只有推荐方案时旧报告只渲染一张表头，读者无法区分
        「其余候选都被硬约束淘汰」与「报告生成出错/数据缺失」。
        """
        report = self._render(_plan())
        assert "| # | GPU Pool" not in report
        assert "除推荐方案外没有其他可行方案" in report

    def test_alternatives_table_rendered_when_present(self):
        """对照: 有备选时仍输出表格，且不出现「没有其他可行方案」的说明."""
        report = self._render(
            _plan(), alts=[_plan(gpu_pool="l40s", estimated_hourly_cost=12.0)]
        )
        assert "| 1 | l40s" in report
        assert "除推荐方案外没有其他可行方案" not in report

    def test_prefix_coverage_shown(self):
        """回归: 报告须同时给出 prefix 覆盖率，否则「复用率 50% 却关闭
        Prefix Cache」会让读者困惑（真正瓶颈是覆盖率）。
        """
        workload = WorkloadSummary(
            input_tokens_p50=1000,
            input_tokens_p90=2000,
            input_tokens_p99=3000,
            output_tokens_p50=200,
            output_tokens_p90=400,
            output_tokens_p99=600,
            avg_rps=1.0,
            peak_rps=2.0,
            burst_ratio=2.0,
            prefix_reuse_rate=0.5,
            total_requests=1000,
            requests_with_prefix=93,
            estimated_concurrency=2.0,
            is_prefill_heavy=False,
            is_latency_sensitive=True,
            has_time_pattern=False,
        )
        report = self._render(_plan(), workload=workload)
        assert "Prefix coverage: 9.30%" in report

    def test_prefill_chunk_size_shown_when_chunked(self):
        report = self._render(_plan(enable_chunked_prefill=True))
        assert "Prefill Chunk Size: 2048" in report

    def test_prefill_chunk_size_hidden_when_not_chunked(self):
        report = self._render(_plan(enable_chunked_prefill=False))
        assert "Prefill Chunk Size" not in report

    def test_rps_span_unknown_disclosed(self):
        """回归: 观测跨度为 0 时报告必须声明 RPS 是假设值而非实测.

        workload 只有同时间戳记录（或单条记录）时，avg_rps 退化为「记录数 / 1 秒」。
        报告此前直接写 "Average RPS: 10.00"，读者会把它当实测吞吐，按此采购时会
        高估容量；真实跨度更长时甚至会被「无可行方案」误导。
        """
        workload = _workload().model_copy(update={"rps_span_unknown": True})
        report = self._render(_plan(), workload=workload)
        assert "**RPS basis is assumed, not measured**" in report
        # 必须给出可执行的补救动作，而不只是承认不确定
        assert "re-export the trace with real per-request timestamps" in report

    def test_plan_report_low_rate_time_pattern_valley_not_rounded_to_zero(self):
        """回归: 低速率时间模式下非零谷值 1/300 RPS 不得印成 valley=0.00 RPS."""
        workload = _workload().model_copy(
            update={
                "avg_rps": 0.005,
                "peak_rps": 0.01,
                "has_time_pattern": True,
                "peak_window_rps": 3 / 300.0,
                "valley_window_rps": 1 / 300.0,
            }
        )
        report = self._render(_plan(), workload=workload)
        assert "Time pattern: yes (peak=0.01 RPS, valley=0.00333333 RPS)" in report
        assert "valley=0.00 RPS" not in report

    def test_plan_report_low_measured_rps_not_rounded_to_zero(self):
        """回归: 低速率实测 trace 不得把均值/峰值印成 0.00 RPS."""
        workload = _workload().model_copy(
            update={"avg_rps": 0.003, "peak_rps": 0.004}
        )
        report = self._render(_plan(), workload=workload)
        assert "- Average RPS: 0.003, Peak RPS: 0.004" in report
        assert "0.00, Peak RPS: 0.00" not in report
        # 对照: 正常速率仍保留两位小数格式
        assert "Average RPS: 10.00, Peak RPS: 15.00" in self._render(
            _plan(), workload=_workload()
        )

    def test_reconcile_report_low_request_rate_not_rounded_to_zero(self):
        """回归: reconcile 观测请求率 0.003/0.004 不得印成 avg=0.00, max=0.00."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 4,
                "request_rate": {"avg": 0.003, "max": 0.004},
            },
        )
        report = generate_reconcile_report(result)
        assert "- Request rate: avg=0.003, max=0.004" in report
        assert "avg=0.00, max=0.00" not in report

    def test_rps_basis_note_absent_when_span_measured(self):
        """对照: 有正跨度的正常 trace 不得出现该声明（否则告警失去意义）."""
        report = self._render(_plan(), workload=_workload())
        assert "RPS basis is assumed" not in report

    def test_confidence_high(self):
        assert "High confidence" in self._render(_plan(confidence=0.9))

    def test_confidence_medium(self):
        assert "Medium confidence" in self._render(_plan(confidence=0.6))

    def test_interpolated_confidence_includes_latency_caveat(self):
        """回归: 同卡插值的置信度正好是 0.7，此前 `< 0.7` 把它排除在
        Unverified Assumptions 的「插值/跨卡/默认画像延迟估算可能有偏差」
        声明之外，与 Confidence 一节的「Profile interpolated」自相矛盾。"""
        caveat = "Latency estimates are based on interpolated"
        for confidence in (0.7, 0.75, 0.6):
            section = self._render(_plan(confidence=confidence)).split(
                "## Unverified Assumptions"
            )[1].split("\n## ")[0]
            assert caveat in section, confidence
        # 负控: 精确匹配画像（>= 0.8）不应出现该声明
        exact_section = self._render(_plan(confidence=1.0)).split(
            "## Unverified Assumptions"
        )[1].split("\n## ")[0]
        assert caveat not in exact_section
        boundary_section = self._render(_plan(confidence=0.8)).split(
            "## Unverified Assumptions"
        )[1].split("\n## ")[0]
        assert caveat not in boundary_section

    def test_confidence_scaled_names_cross_gpu_provenance(self):
        """回归: 0.5（跨 GPU 缩放）不能说成「本卡插值」.

        0.7 = 同 GPU 不同 TP 插值/缩放；0.5 = 拿别的 GPU 的实测值 ×0.8 惩罚。
        此前两者共用「interpolated from similar configurations」，读者会误以为
        数字来自同款 GPU 的实测插值，从而低估跨卡外推的风险。
        """
        scaled = self._render(_plan(confidence=0.5))
        assert "scaled from a different GPU type" in scaled
        assert "this GPU's measured profiles" not in scaled

        interpolated = self._render(_plan(confidence=0.7))
        assert "this GPU's measured profiles" in interpolated
        assert "different GPU type" not in interpolated

    def test_confidence_low(self):
        assert "Low confidence" in self._render(_plan(confidence=0.3))

    def test_fp8_and_prefix_cache_verification_lines(self):
        report = self._render(_plan(precision="fp8", enable_prefix_cache=True))
        assert "quality evaluation" in report
        assert "prefix cache hit rate" in report

    def test_alternatives_table(self):
        alt = _plan(replicas=1, estimated_hourly_cost=7.0)
        report = self._render(_plan(replicas=2), alts=[alt])
        assert "| 1 |" in report
        assert "lower cost" in report

    def test_alternatives_table_distinguishes_kv_dtype(self):
        """回归: 两个备选仅 kv_cache_dtype 不同（fp8 vs auto）时，表格须能区分，
        否则两行渲染完全一致，用户无法分辨差异。
        """
        fp8 = _plan(kv_cache_dtype="fp8")
        auto = _plan(kv_cache_dtype="auto")
        report = self._render(_plan(), alts=[fp8, auto])
        assert "KV Dtype" in report
        assert "| fp8 |" in report
        assert "| auto(→bf16) |" in report

    def test_alternatives_auto_kv_resolved_to_weight_precision(self):
        """回归: 备选行 KV dtype 为 auto 时须标注按权重精度解析后的实际 dtype，
        否则运维无法从备选表看出实际显存占用口径。
        """
        report = self._render(_plan(), alts=[_plan()])
        assert "auto(→bf16)" in report

    def test_alternatives_explicit_kv_dtype_not_annotated(self):
        """显式 dtype（如 fp8）不追加解析标注。"""
        report = self._render(_plan(), alts=[_plan(kv_cache_dtype="fp8")])
        assert "| fp8 |" in report
        assert "auto(" not in report

    def test_alternatives_auto_kv_int4_precision(self):
        """int4 权重下 auto 解析为 int4 KV（0.5 字节/元素），标注须跟随。"""
        report = self._render(_plan(), alts=[_plan(precision="int4")])
        assert "auto(→int4)" in report

    def test_describe_tradeoff_variants(self):
        rec = _plan(
            replicas=2, estimated_p95_ttft_ms=300.0, estimated_p95_itl_ms=30.0
        )
        higher = _plan(
            replicas=2,
            estimated_hourly_cost=28.0,
            estimated_p95_ttft_ms=400.0,
            estimated_p95_itl_ms=45.0,
        )
        assert _describe_tradeoff(rec, higher) == "higher cost, higher latency"
        same = _plan(replicas=2, estimated_p95_itl_ms=30.0)
        assert _describe_tradeoff(rec, same) == "similar profile"

    def test_describe_tradeoff_ttft_only_differs_is_not_latency_claim(self):
        """回归: 只有 TTFT 有差异、ITL 相同时不得概括成 higher/lower latency.

        「latency」这个词让读者以为端到端解码也更快/更慢，而证据只有首 token
        一项。ITL 持平时必须只写 higher/lower TTFT。
        """
        rec = _plan(replicas=2, estimated_p95_ttft_ms=300.0, estimated_p95_itl_ms=20.0)
        higher_ttft = _plan(
            replicas=2,
            estimated_hourly_cost=28.0,
            estimated_p95_ttft_ms=400.0,
            estimated_p95_itl_ms=20.0,
        )
        assert (
            _describe_tradeoff(rec, higher_ttft) == "higher cost, higher TTFT"
        )

    def test_describe_tradeoff_less_headroom(self):
        """回归: 备选 headroom 更低且成本/延迟持平时不得误写 similar profile。"""
        rec = _plan(replicas=2, estimated_capacity_headroom=0.4)
        worse = _plan(replicas=2, estimated_capacity_headroom=0.2)
        assert _describe_tradeoff(rec, worse) == "less headroom"

    def test_describe_tradeoff_mixed_latency_directions(self):
        """回归: TTFT 更低但 ITL 更高时不得一笔带过写成 lower latency.

        备选 batch 上限更大的典型形态就是「TTFT 更低（排队波次更少）但 ITL 更高
        （单批更大）」：旧实现只比较 TTFT，备选表会写 lower latency，与备选逐
        token 更慢的事实相反——读者按这句话选型会直接损害解码 SLO。
        """
        rec = _plan(
            replicas=2, estimated_p95_ttft_ms=400.0, estimated_p95_itl_ms=15.0
        )
        mixed = _plan(
            replicas=2,
            estimated_p95_ttft_ms=300.0,
            estimated_p95_itl_ms=45.0,
        )
        assert _describe_tradeoff(rec, mixed) == "lower TTFT, higher ITL"
        assert _describe_tradeoff(mixed, rec) == "higher TTFT, lower ITL"

    def test_describe_tradeoff_itl_only_direction(self):
        """对照: TTFT 相同、ITL 单独更差时也要写 higher ITL，而非沉默。"""
        rec = _plan(replicas=2, estimated_p95_itl_ms=15.0)
        worse_itl = _plan(replicas=2, estimated_p95_itl_ms=45.0)
        assert _describe_tradeoff(rec, worse_itl) == "higher ITL"

    def test_describe_tradeoff_same_direction_latency(self):
        """对照: TTFT 与 ITL 同向时仍用概括词 lower/higher latency。"""
        rec = _plan(
            replicas=2, estimated_p95_ttft_ms=400.0, estimated_p95_itl_ms=30.0
        )
        better = _plan(
            replicas=2, estimated_p95_ttft_ms=300.0, estimated_p95_itl_ms=15.0
        )
        assert _describe_tradeoff(rec, better) == "lower latency"


class TestReconcileReporter:
    """Reconcile 报告生成."""

    def test_current_deployment_shows_pp_and_pool_capacity(self):
        """回归: Current Deployment 必须给出 PP 与池容量，否则无法核算总卡数/扩容上限.

        总卡数 = replicas × TP × PP，而 scale_replicas 的上限取「GPU 预算 / 池容量」
        较小者。此前只列 Replicas 与 TP：读者算不出当前占用，也无法判断扩容建议在
        池里是否放得下。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={"status": "analyzed", "windows": 3},
            current_plan={
                "gpu_pool": "pool-a",
                "backend": "vllm",
                "replicas": 2,
                "tensor_parallel": 2,
                "pipeline_parallel": 2,
                "precision": "bf16",
                "max_num_seqs": 32,
                "gpu_pool_capacity": 8,
            },
        )
        report = generate_reconcile_report(result)
        assert "- PP: 2" in report
        assert "- GPU Pool Capacity: 8 GPUs" in report

    def test_current_deployment_omits_capacity_for_legacy_plan(self):
        """对照: 旧产物没有 gpu_pool_capacity 时不得凭空写出容量行."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={"status": "analyzed", "windows": 3},
            current_plan={"replicas": 1, "tensor_parallel": 1, "pipeline_parallel": 1},
        )
        report = generate_reconcile_report(result)
        assert "GPU Pool Capacity" not in report
        assert "- PP: 1" in report

    def test_no_data(self):
        """回归: 无 telemetry 数据时不应声称「在可接受范围内」（零证据结论）."""
        result = ReconcileResult(actions=[], analysis_summary={"status": "no_data"})
        report = generate_reconcile_report(result)
        assert "No telemetry data available" in report
        assert "Insufficient data" in report
        assert "within acceptable parameters" not in report

    def test_no_action_healthy_analysis(self):
        """对照: 有正常分析且无操作时才提示部署在可接受范围内."""
        result = ReconcileResult(
            actions=[], analysis_summary={"status": "analyzed", "windows": 5}
        )
        report = generate_reconcile_report(result)
        assert "No action needed" in report
        assert "Insufficient data" not in report

    def test_load_beyond_plan_suppresses_healthy_verdict(self):
        """回归: 观测负载远超规划假设时，报告不得同时给出「在可接受范围内」.

        plan 的副本数/容量余量/延迟估算全部来自 traffic.jsonl 的速率。此前
        scenario_2 的报告第一段就写着「telemetry 峰值 5.50 req/s，而 plan 是按
        0.18 req/s 规划的（30 倍）」，末尾却照旧输出
        「No action needed. Current deployment is within acceptable parameters.」
        ——把「输入过期」说成了「已经调好」。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 4,
                "load_beyond_plan": {
                    "observed_peak_rps": 5.5,
                    "planned_peak_rps": 0.18,
                    "planned_avg_rps": 0.08,
                    "ratio": 30.0,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "Plan input is out of date (30× the planned peak)" in report
        assert "re-run `plan` with traffic that matches the observed rate" in report
        assert "**No action needed.**" not in report
        assert "within acceptable parameters" not in report

    def test_pending_low_util_deferred_for_scaling_states_reason(self):
        """回归: 同轮有扩容信号时，报告应说明缩容未提出而非含糊称未缩容."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 6,
                "pending_low_util_windows": 6,
                "low_util_deferred_for_scaling": True,
            },
        )
        report = generate_reconcile_report(result)
        assert "a scale-up direction signal was raised alongside it" in report
        assert "not a statement that the deployment is healthy" in report

    def test_load_beyond_plan_ratio_keeps_decimal_precision(self):
        """回归: ratio 2.4 用 ``:.0f`` 会被印成「2× more」，与紧邻的
        1.20 req/s / 0.50 req/s 对不上，也抹掉了刚越过 2 倍的量级信息。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 4,
                "load_beyond_plan": {
                    "observed_peak_rps": 1.2,
                    "planned_peak_rps": 0.5,
                    "planned_avg_rps": 0.2,
                    "ratio": 2.4,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "2.4× more" in report
        assert "out of date (2.4× the planned peak)" in report

    def test_load_beyond_plan_low_rates_do_not_round_to_zero(self):
        """回归: 低速率下 0.004/0.002 用 ``:.2f`` 并排印成 0.00 vs 0.00 却称 2 倍."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 4,
                "load_beyond_plan": {
                    "observed_peak_rps": 0.004,
                    "planned_peak_rps": 0.002,
                    "planned_avg_rps": 0.001,
                    "ratio": 2.0,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "telemetry peaks at 0.004 req/s" in report
        assert "sized for 0.002 req/s peak, avg 0.001 req/s" in report
        assert "out of date (2× the planned peak)" in report
        assert "Telemetry peaks at 0.004 req/s" in report
        assert "0.00 req/s" not in report

    def test_historical_oom_not_reported_as_healthy(self):
        """回归: OOM 只发生在旧窗口时，报告须说明时间且不得称「在可接受范围内」."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 20,
                "errors": {
                    "total_oom": 2,
                    "windows_since_last_oom": 16,
                    "avg_error_rate": 0.001,
                },
                "oom_historical": {
                    "total_events": 2,
                    "windows_since_last_oom": 16,
                    "recent_window_count": 5,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "OOM events occurred earlier in this window set" in report
        assert "most recently 16 windows ago" in report
        assert "none in the last 5 windows" in report
        assert "**No action needed.**" not in report
        assert "within acceptable parameters" not in report

    def test_latest_window_error_spike_suppresses_healthy_verdict(self):
        """回归: 最新窗口错误率越线、均值未越线时，报告不得称「在可接受范围内」."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 20,
                "error_rate_rising": {
                    "latest_error_rate": 0.6,
                    "avg_error_rate": 0.03,
                    "threshold": 0.05,
                    "windows": 20,
                    "windows_above": 1,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "Error rate spiked in the latest window (60%" in report
        assert "20-window average stays at 3%" in report
        assert "**No action needed.**" not in report
        assert "within acceptable parameters" not in report

    def test_latest_error_spike_just_above_threshold_keeps_precision(self):
        """回归: 5.04% 不能四舍五入成「5%, above the 5% threshold」.

        观测错误率略高于 5% 阈值时，旧输出用 ``:.0%`` 把最新值与阈值都压成
        ``5%``，同一句里「5% 高于 5% 阈值」自相矛盾；均值也可能被压成阈值本身。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 20,
                "error_rate_rising": {
                    "latest_error_rate": 0.0504,
                    "avg_error_rate": 0.045,
                    "threshold": 0.05,
                    "windows": 20,
                    "windows_above": 1,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "(5.04%, above the 5% health threshold)" in report
        assert "20-window average stays at 4.5%" in report
        assert "5%, above the 5%" not in report

    def test_latest_error_spike_two_decimal_collision_keeps_precision(self):
        """回归: 错误率 5.004% 对 5% 阈值曾被两位小数压成「5% 超过 5%」."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 20,
                "error_rate_rising": {
                    "latest_error_rate": 0.05004,
                    "avg_error_rate": 0.01,
                    "threshold": 0.05,
                    "windows": 20,
                    "windows_above": 1,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "(5.004%, above the 5% health threshold)" in report
        assert "(5%, above the 5% health threshold)" not in report

    def test_elevated_error_average_above_threshold_keeps_precision(self):
        """回归: 均值 5.0004% 略高于 5% 阈值时，不得印成「Elevated (5%)」.

        阈值比较已容忍浮点误差，但报告仍用默认两位小数展示均值：5.0004% 被
        舍入成 5%。文案一边把 5% 标成偏高，一边它正好等于 5% 健康阈值，读者
        无法判断究竟越线还是持平。现以阈值为参考按需保留精度。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 20,
                "error_rate_elevated": True,
                "errors": {"avg_error_rate": 0.050004},
            },
        )
        report = generate_reconcile_report(result)
        assert "**Elevated error rate (5.0004%).**" in report
        assert "Elevated error rate (5%)." not in report

    def test_latest_error_spike_average_below_threshold_keeps_precision(self):
        """回归: 均值 4.99996% 低于 5% 阈值时，不得印成「stays at 5%」.

        rising 文案用「均值仅」强调均值尚未越线；若均值 4.99996% 被舍入为 5%，
        同一句就出现「stays at 5%」与「5% health threshold」的持平矛盾，误导为
        均值已越线。现以阈值为参考显示 4.99996%。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 20,
                "error_rate_rising": {
                    "latest_error_rate": 0.06,
                    "avg_error_rate": 0.0499996,
                    "threshold": 0.05,
                    "windows": 20,
                    "windows_above": 1,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "20-window average stays at 4.99996%" in report
        assert "20-window average stays at 5%" not in report

    def test_remaining_report_percentages_keep_precision(self):
        """回归: 报告其余比例展示也曾用 :.0% / :.1% 截断小数.

        GPU/KV 原始指标、Elevated error rate（5.04% 曾印成 5.0%）、KV 无手段
        与上升（90.04% 曾印成 90%）、缩容被 KV 压制、容量余量塌陷都可能把
        刚越线的数值舍入成阈值本身；现统一走 format_percent。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 20,
                "gpu_utilization": {"avg": 0.2504, "max": 0.3004},
                "kv_cache_utilization": {"avg": 0.9004, "max": 0.986},
                "error_rate_elevated": True,
                "errors": {"avg_error_rate": 0.0504},
                "kv_high_unactionable": True,
                "kv_high_rising": {
                    "latest_kv": 0.9004,
                    "avg_kv": 0.8404,
                    "windows": 20,
                    "windows_above_high": 1,
                },
                "low_util_blocked_by_kv": {
                    "latest_kv": 0.9004,
                    "avg_kv": 0.9312,
                    "replicas": 2,
                    "projected_kv": 0.5004,
                    "windows": 6,
                },
                "scale_down_capacity_shortfall": {
                    "planned_headroom": 0.2004,
                    "replicas": 2,
                    "target_replicas": 1,
                    "projected_headroom": 0.2004,
                    "minimum_headroom": 0.2004,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "- GPU utilization: avg=25.04%, max=30.04%" in report
        assert "- KV cache utilization: avg=90.04%, max=98.6%" in report
        assert "Elevated error rate (5.04%)." in report
        assert "Elevated error rate (5.0%)" not in report
        assert "KV cache utilization high (90.04%)" in report
        assert "latest window (90.04%) but not yet on average (84.04%" in report
        assert "KV cache is at 90.04% (avg 93.12%)" in report
        assert "roughly 50.04% of the KV budget" in report
        assert "with 20.04% headroom at 2 replica(s)" in report
        assert "would leave 20.04% (minimum 20.04%)" in report

    def test_load_beyond_plan_with_action_does_not_deny_change(self):
        """回归: 同周期已有动作时，报告不得再说「没有任何配置变更是合理的」.

        实测：scenario_1 plan（按 0.50 req/s 规划）+ 峰值 21 req/s 且 TTFT 连续
        违反 6 窗，报告一边列着 `adjust_max_num_seqs 64 -> 38`，一边在 Unresolved
        Signals 里写「No configuration change is justified by this telemetry」——
        同屏自相矛盾。动作本身确实救不了「plan 输入过期」，但措辞必须改成
        「动作建立在过期基线上，不构成重新选型」。
        """
        result = ReconcileResult(
            actions=[
                ReconcileAction(
                    action="adjust_max_num_seqs",
                    field="max_num_seqs",
                    from_value="64",
                    to_value="38",
                    reason="OOM detected (18 events)",
                    confidence=0.95,
                    risk_level="low",
                )
            ],
            analysis_summary={
                "status": "analyzed",
                "windows": 6,
                "load_beyond_plan": {
                    "observed_peak_rps": 21.0,
                    "planned_peak_rps": 0.5,
                    "planned_avg_rps": 0.14,
                    "ratio": 42.0,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "Plan input is out of date (42× the planned peak)" in report
        assert "Any action listed above is computed on top of this stale baseline" in report
        assert "No configuration change is justified" not in report
        assert "within acceptable parameters" not in report

    def test_load_beyond_plan_does_not_duplicate_other_notes(self):
        """对照: 负载超规划与错误率偏高是两件事，须逐条输出而非互相替代."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 4,
                "load_beyond_plan": {
                    "observed_peak_rps": 5.5,
                    "planned_peak_rps": 0.18,
                    "planned_avg_rps": 0.08,
                    "ratio": 30.0,
                },
                "error_rate_elevated": True,
                "errors": {"avg_error_rate": 0.30},
            },
        )
        report = generate_reconcile_report(result)
        assert "Plan input is out of date" in report
        assert "Elevated error rate (30%)." in report
        # 错误率提示里「延迟与 SLO 正常」的前提已被 plan 过期推翻
        assert "Latency and SLO metrics are within bounds" not in report

    def test_applied_thresholds_and_source_reported(self):
        """回归: 报告须写明生效阈值与来源，否则「违反 SLO」判定无法复核."""
        for src, label in (
            ("explicit", "explicit --slo file"),
            ("snapshot", "plan snapshot (deployment_plan.yaml)"),
            ("default", "built-in default"),
        ):
            result = ReconcileResult(
                actions=[],
                analysis_summary={
                    "status": "analyzed",
                    "windows": 3,
                    "slo_source": src,
                    "slo_thresholds": {"p95_ttft_ms": 2000.0, "p95_itl_ms": 60.0},
                },
            )
            report = generate_reconcile_report(result)
            assert "p95 TTFT ≤ 2000ms, p95 ITL ≤ 60ms" in report
            assert f"source: {label}" in report

    def test_threshold_line_absent_without_recorded_thresholds(self):
        """对照: 未记录阈值（旧产物/手工构造）时不得凭空编造阈值行."""
        result = ReconcileResult(
            actions=[], analysis_summary={"status": "analyzed", "windows": 3}
        )
        report = generate_reconcile_report(result)
        assert "SLO thresholds applied" not in report

    def test_default_slo_source_disclosed(self):
        """回归: 阈值来自内置默认时须显式声明（不能悄悄用假设的 800/45ms 判定）."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 3,
                "slo_source": "default",
            },
        )
        report = generate_reconcile_report(result)
        assert "SLO thresholds unknown" in report
        # 文案数值必须来自 models/slo.py 的同一常量（曾经这里是手抄的 800/45）
        assert (
            f"(TTFT {DEFAULT_P95_TTFT_MS:g}ms / ITL {DEFAULT_P95_ITL_MS:g}ms)" in report
        )

    def test_snapshot_slo_source_not_warned(self):
        """对照: 阈值来自 plan 快照/显式文件时不产生默认阈值告警."""
        for src in ("snapshot", "explicit"):
            result = ReconcileResult(
                actions=[],
                analysis_summary={
                    "status": "analyzed",
                    "windows": 3,
                    "slo_source": src,
                },
            )
            report = generate_reconcile_report(result)
            assert "SLO thresholds unknown" not in report

    def test_partial_explicit_slo_discloses_inherited_threshold(self):
        """回归: --slo 未写出的阈值须标明来源（快照/内置默认），而非算作文件声明.

        否则「来源：显式 --slo 文件」会把从快照继承来的 ITL 阈值说成用户声明值，
        运维无法判断某个数字该不该照办。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 3,
                "slo_source": "explicit",
                "slo_thresholds": {"p95_ttft_ms": 1500.0, "p95_itl_ms": 30.0},
                "slo_threshold_sources": {
                    "p95_ttft_ms": "explicit",
                    "p95_itl_ms": "snapshot",
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "Thresholds not set by `--slo`" in report
        assert "p95 ITL 30ms (plan snapshot (deployment_plan.yaml))" in report
        # 已声明的 TTFT 不应出现在「未写出」清单里
        assert "p95 TTFT 1500ms" not in report

    def test_assumed_snapshot_threshold_flagged_as_never_declared(self):
        """回归: 快照里的阈值本身只是内置默认时，必须写明「从未被声明」.

        plan 阶段已告警「slo.yaml 未声明 P95 ITL」，但 reconcile 若只写
        「source: plan snapshot」，45ms 看起来就是用户声明的目标，据此判定的
        ITL 违反与扩容建议都可能是错的。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 3,
                "slo_source": "snapshot",
                "slo_thresholds": {
                    "p95_ttft_ms": 800.0,
                    "p95_itl_ms": DEFAULT_P95_ITL_MS,
                },
                "slo_threshold_sources": {
                    "p95_ttft_ms": "snapshot",
                    "p95_itl_ms": "snapshot_assumed",
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "Thresholds assumed, never declared" in report
        assert (
            f"p95 ITL {DEFAULT_P95_ITL_MS:g}ms (built-in default from the plan snapshot)"
            in report
        )
        # 快照里由 slo.yaml 真正声明过的 TTFT 不得被点名
        assert "p95 TTFT 800ms (built-in default" not in report
        # 仍有快照，不该退化成「完全没有 SLO 信息」的告警
        assert "SLO thresholds unknown" not in report

    def test_partial_explicit_over_assumed_snapshot_warns(self):
        """回归: --slo 缺项继承到的又是内置默认时，提示不能弱化成「想覆盖就写」.

        这份 plan 的 ITL 快照值从未被任何人声明过；只写「未由 --slo 设置」会让
        运维以为把它抄进 --slo 就对了，而真正要做的是补全 slo.yaml 重跑 plan。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 3,
                "slo_source": "explicit",
                "slo_thresholds": {
                    "p95_ttft_ms": 900.0,
                    "p95_itl_ms": DEFAULT_P95_ITL_MS,
                },
                "slo_threshold_sources": {
                    "p95_ttft_ms": "explicit",
                    "p95_itl_ms": "snapshot_assumed",
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "⚠️ **Thresholds not set by `--slo`**" in report
        assert "never declared by anyone" in report
        assert "ℹ️ Thresholds not set by `--slo`" not in report

    def test_partial_explicit_over_declared_snapshot_not_escalated_by_other_assumed_field(
        self,
    ):
        """回归: 非延迟约束的 snapshot_assumed 不得把继承自快照的声明阈值误升级成告警.

        plan 的 slo.yaml 明确写了 TTFT/ITL，只是没写 maximum_gpu_count 等字段，
        快照里这些字段记为 snapshot_assumed。reconcile 只用 --slo 覆盖 TTFT 时，
        继承的 ITL 来源是 snapshot（用户确实声明过），但旧实现遍历全部字段看到
        maximum_gpu_count=snapshot_assumed 就升级成「内置默认从未声明，请补全
        slo.yaml 重跑 plan」的 ⚠️ 告警，与同一轮终端给出的普通 ℹ️ 提示矛盾。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 3,
                "slo_source": "explicit",
                "slo_thresholds": {"p95_ttft_ms": 900.0, "p95_itl_ms": 30.0},
                "slo_threshold_sources": {
                    "p95_ttft_ms": "explicit",
                    "p95_itl_ms": "snapshot",
                    "maximum_gpu_count": "snapshot_assumed",
                    "minimum_capacity_headroom": "snapshot_assumed",
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "ℹ️ Thresholds not set by `--slo`" in report
        assert "⚠️ **Thresholds not set by `--slo`**" not in report
        assert "never declared by anyone" not in report
        assert "p95 ITL 30ms (plan snapshot (deployment_plan.yaml))" in report
        # 对照: 继承列表里真的有 snapshot_assumed 时仍必须升级告警
        assumed_result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 3,
                "slo_source": "explicit",
                "slo_thresholds": {
                    "p95_ttft_ms": 900.0,
                    "p95_itl_ms": DEFAULT_P95_ITL_MS,
                },
                "slo_threshold_sources": {
                    "p95_ttft_ms": "explicit",
                    "p95_itl_ms": "snapshot_assumed",
                },
            },
        )
        assumed_report = generate_reconcile_report(assumed_result)
        assert "⚠️ **Thresholds not set by `--slo`**" in assumed_report
        assert "never declared by anyone" in assumed_report

    def test_inherited_threshold_from_default_flagged(self):
        """无快照时继承值是「无人声明」的内置默认，必须照样写明来源."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 3,
                "slo_source": "explicit",
                "slo_thresholds": {
                    "p95_ttft_ms": 1500.0,
                    "p95_itl_ms": DEFAULT_P95_ITL_MS,
                },
                "slo_threshold_sources": {
                    "p95_ttft_ms": "explicit",
                    "p95_itl_ms": "default",
                },
            },
        )
        report = generate_reconcile_report(result)
        assert f"p95 ITL {DEFAULT_P95_ITL_MS:g}ms (built-in default)" in report

    def test_cooldown_suppressed_action_not_reported_as_healthy(self):
        """回归: 有触发信号但被冷却期压制时，不得声称「在可接受范围内」.

        否则同一条违反 SLO 的 telemetry 第二次 reconcile 会被误报为部署健康。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 6,
                "cooldown_blocked": True,
            },
        )
        report = generate_reconcile_report(result)
        assert "within acceptable parameters" not in report
        assert "No action needed" not in report
        assert "suppressed by cooldown" in report

    def test_cooldown_discloses_suppressed_action_detail(self):
        """回归: 冷却披露须包含被压制建议的内容（动作与参数变化）.

        只说「有信号被压制」不说压的是什么，运维无法判断是否需要人工提前
        执行同样的变更。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 6,
                "cooldown_blocked": True,
                "cooldown_blocked_action": {
                    "action": "scale_replicas",
                    "field": "replicas",
                    "from_value": 1,
                    "to_value": 2,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "suppressed by cooldown" in report
        assert "scale_replicas" in report
        assert "replicas 1 -> 2" in report

    def test_cooldown_discloses_trigger_reason(self):
        """回归: 冷却披露须包含触发原因（被压制动作的 reason）.

        OOM 不像 TTFT/ITL 那样有 pending_* 兜底披露：动作一旦被冷却压制，摘要里
        只剩一行 "OOM events: 12"，产物正文只有「有信号触发了一次变更」。读者
        因此看不出触发的是 OOM（该立刻人工换池）还是普通缩容（可以等），也就
        无法判断要不要人工提前执行。
        """
        reason = (
            "OOM detected (10 events in the last 5 windows); max_num_seqs already "
            "at floor, suggesting a larger-memory GPU pool instead"
        )
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 6,
                "cooldown_blocked": True,
                "cooldown_blocked_action": {
                    "action": "change_gpu_pool",
                    "field": "gpu_pool",
                    "from_value": "h800-sxm",
                    "to_value": "",
                    "reason": reason,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "Trigger: OOM detected (10 events in the last 5 windows)" in report
        assert "target requires manual selection" in report
        assert "within acceptable parameters" not in report

    def test_cooldown_without_reason_does_not_emit_empty_trigger(self):
        """对照: 摘要缺 reason（旧调用方）时不得输出空的 "Trigger: ." 残句."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 6,
                "cooldown_blocked": True,
                "cooldown_blocked_action": {
                    "action": "scale_replicas",
                    "field": "replicas",
                    "from_value": 1,
                    "to_value": 2,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "Trigger:" not in report
        assert "replicas 1 -> 2" in report

    def test_elevated_error_rate_not_reported_as_healthy(self):
        """回归: 延迟正常但错误率偏高时，不得声称「在可接受范围内」.

        部署失败 37% 请求却报「部署健康」会误导运维放弃排查。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 3,
                "errors": {"total_oom": 0, "avg_error_rate": 0.377},
                "error_rate_elevated": True,
            },
        )
        report = generate_reconcile_report(result)
        assert "within acceptable parameters" not in report
        assert "No action needed" not in report
        assert "Elevated error rate" in report
        assert "will not fix requests that fail" not in report

    def test_elevated_error_rate_reported_alongside_action(self):
        """回归: 同周期产出动作时，错误率偏高曾被 `not actions` 前置条件整条吞掉.

        动作只针对延迟/SLO 信号，37% 请求失败不会被这次调整修掉，
        报告必须单独列出该未解决信号，并说明本次动作不覆盖它。
        """
        action = ReconcileAction(
            action="adjust_max_num_seqs",
            field="max_num_seqs",
            from_value="64",
            to_value="32",
            reason="TTFT SLO violated",
            confidence=0.85,
            risk_level="low",
            requires_restart=False,
        )
        result = ReconcileResult(
            actions=[action],
            analysis_summary={
                "status": "analyzed",
                "windows": 3,
                "errors": {"total_oom": 0, "avg_error_rate": 0.37},
                "error_rate_elevated": True,
            },
        )
        report = generate_reconcile_report(result)
        assert "Action 1: adjust_max_num_seqs" in report
        assert "## Unresolved Signals" in report
        assert "Elevated error rate (37%)." in report
        assert "will not fix requests that fail" in report
        # 有动作时不能再写「延迟与 SLO 正常」——那个前提不成立
        assert "Latency and SLO metrics are within bounds" not in report

    def test_elevated_error_rate_with_kv_action_does_not_claim_latency_action(self):
        """回归: 同周期动作是切 KV dtype 时，不得说动作针对延迟/SLO 信号.

        旧文案固定写 action above only addresses the latency/SLO signal，
        但触发动作的其实是 KV 偏高，同批数据并无延迟违规——读者会误以为存在
        延迟 SLO 问题，同时真正被处理/未处理的信号反被说错。
        """
        action = ReconcileAction(
            action="change_kv_cache_dtype",
            field="kv_cache_dtype",
            from_value="auto",
            to_value="fp8",
            reason="KV cache utilization high (92%), switching to fp8 KV cache",
            confidence=0.75,
            risk_level="medium",
            requires_restart=True,
        )
        result = ReconcileResult(
            actions=[action],
            analysis_summary={
                "status": "analyzed",
                "windows": 3,
                "errors": {"total_oom": 0, "avg_error_rate": 0.37},
                "error_rate_elevated": True,
            },
        )
        report = generate_reconcile_report(result)
        assert "Elevated error rate (37%)." in report
        assert "only addresses the configuration signal it was triggered by" in report
        assert "only addresses the latency/SLO signal" not in report

    def test_kv_watermark_messages_keep_precision_within_rounding_margin(self):
        """回归: 刚越过/略低于 90% 高水位时，文案不得显示成阈值本身.

        - 无自动缓解：均值 0.90000001 旧打印 "KV ... high (90%)"，像 90% 本身就是
          high；
        - 刚越线：最新 0.90000001 旧打印 "90%" 却称已越过高水位，均值 0.89999999
          也打印 "90%" 却称未持续偏高，同屏两句互相打脸。
        """
        base = {
            "status": "analyzed",
            "windows": 5,
            "errors": {"total_oom": 0, "avg_error_rate": 0.0},
        }
        unactionable = {
            **base,
            "kv_cache_utilization": {
                "avg": 0.90000001,
                "values": [0.90000001] * 5,
            },
            "kv_high_unactionable": True,
        }
        report = generate_reconcile_report(
            ReconcileResult(actions=[], analysis_summary=unactionable)
        )
        assert "KV cache utilization high (90.000001%)" in report
        assert "high (90%)" not in report

        rising = {
            **base,
            "kv_high_rising": {
                "latest_kv": 0.90000001,
                "avg_kv": 0.89999999,
                "windows": 5,
                "windows_above_high": 1,
            },
        }
        report = generate_reconcile_report(
            ReconcileResult(actions=[], analysis_summary=rising)
        )
        assert "window (90.000001%) but not yet on average (89.999999% over" in report

    def test_low_util_blocked_by_kv_message_keeps_precision_at_watermark(self):
        """回归: 低负载缩容被 KV 拦下时，刚越线数值不得显示成阈值 90%."""
        summary = {
            "status": "analyzed",
            "windows": 6,
            "errors": {"total_oom": 0, "avg_error_rate": 0.0},
            "low_util_blocked_by_kv": {
                "windows": 6,
                "replicas": 2,
                "latest_kv": 0.90000001,
                "avg_kv": 0.89999999,
                "projected_kv": 1.79999998,
            },
        }
        report = generate_reconcile_report(
            ReconcileResult(actions=[], analysis_summary=summary)
        )
        assert (
            "KV cache is at 90.000001% (avg 89.999999%)" in report
        )

    def test_kv_high_unactionable_not_reported_as_healthy(self):
        """回归: KV 偏高但生效 dtype 已是最低占用时，不得声称「可接受范围」."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 5,
                "kv_high_unactionable": True,
                "kv_cache_utilization": {"avg": 0.92},
            },
        )
        report = generate_reconcile_report(result)
        assert "within acceptable parameters" not in report
        assert "No action needed" not in report
        assert "no automated relief available" in report

    def test_low_util_unactionable_not_reported_as_healthy(self):
        """回归: GPU 低利用但副本数已为 1 时，不得声称「可接受范围」."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 5,
                "low_util_unactionable": True,
            },
        )
        report = generate_reconcile_report(result)
        assert "within acceptable parameters" not in report
        assert "No action needed" not in report
        assert "single replica" in report

    def test_plan_over_capacity_not_reported_as_healthy(self):
        """回归: plan 自身超出 GPU 上限时不得输出「No action needed / 可接受」."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 5,
                "plan_over_capacity": {
                    "replicas": 3,
                    "gpus_per_replica": 4,
                    "footprint": 12,
                    "limit_name": "pool capacity",
                    "limit_value": 8,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "exceeds the GPU limit" in report
        assert "12 GPUs" in report
        assert "pool capacity" in report
        assert "No action needed" not in report
        assert "within acceptable parameters" not in report

    def test_low_util_does_not_advise_smaller_pool_under_memory_pressure(self):
        """回归: 同周期有 OOM / KV 高位时不得建议「换更小更便宜的池」.

        实测 OOM 12 次、GPU 全程 10%、副本数 1 的报告里，Action 1 的理由是
        「larger-memory GPU pool」，Unresolved Signals 却写着「smaller/cheaper
        GPU pool」——同一屏两条方向相反的换池建议。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 5,
                "low_util_unactionable": True,
                "errors": {"total_oom": 12},
            },
        )
        report = generate_reconcile_report(result)
        assert "memory pressure" in report
        assert "not advisable" in report
        assert "evaluate a smaller/cheaper GPU pool manually" not in report
        assert "No action needed" not in report

    def test_historical_oom_is_not_current_memory_pressure(self):
        """回归: 早已恢复的历史 OOM 不得把低利用率提示改写成「本周期存在显存压力」.

        实测 20 窗中仅第 3 窗 OOM 2 次（最近 5 窗无 OOM）、GPU 全程 10%、副本 1：
        决策侧已把该 OOM 归为 oom_historical 并写明「最近 5 窗无 OOM、本次不据此
        改配置」，旧输出层却按累计 total_oom 判定本周期存在显存压力，同一份报告
        一边说近期无 OOM，一边说本周期有显存压力（OOM 或 KV 接近上限）。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 20,
                "low_util_unactionable": True,
                "errors": {"total_oom": 2},
                "oom_historical": {
                    "total_events": 2,
                    "windows_since_last_oom": 15,
                    "recent_window_count": 5,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "already at a single replica" in report
        assert "evaluate a smaller/cheaper GPU pool manually" in report
        assert "OOM events occurred earlier" in report
        assert "this cycle also shows memory pressure" not in report
        assert "not advisable" not in report
        assert "No action needed" not in report

    def test_low_util_does_not_advise_smaller_pool_under_kv_rising(self):
        """回归: 最近窗口 KV 越线时，低利用提示不得建议换更小的池.

        副本数 1、GPU 持续低位、KV 最新窗口 92% 但均值 66% 时，决策侧同时置位
        low_util_unactionable 与 kv_high_rising：报告一边说「必要时降低
        max_num_seqs 或换更大显存的池」，一边又说「可人工换更小更便宜的池」。
        方向相反的两条换池建议不能同屏。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 5,
                "low_util_unactionable": True,
                "kv_high_rising": {
                    "latest_kv": 0.92,
                    "avg_kv": 0.664,
                    "windows": 5,
                    "windows_above_high": 1,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "this cycle also shows memory pressure" in report
        assert "not advisable" in report
        assert "evaluate a smaller/cheaper GPU pool manually" not in report
        assert "move to a larger-memory pool" in report
        assert "No action needed" not in report

    def test_kv_dtype_quality_blocked_not_reported_as_healthy(self):
        """回归: 切 fp8 被质量约束拦下时，decision_log 必须披露而非保持沉默.

        reconcile 被约束拦下切换后零操作，输出层此前照写「No action needed /
        within acceptable parameters」——KV 偏高的活跃容量信号被误报为健康。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 5,
                "kv_dtype_quality_blocked": {
                    "minimum_quality_retention": 0.999,
                    "fp8_quality_retention": 0.998,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "within acceptable parameters" not in report
        assert "No action needed" not in report
        assert "blocked by the quality constraint" in report
        assert "minimum_quality_retention" in report
        assert "0.999" in report

    def test_both_unactionable_flags_both_reported(self):
        """回归: 两个 unactionable 标记同时置位时，两条提示都必须输出.

        此前 reporter 用 elif 串联：「KV 已满且副本数已为 1」这类同时成立的场景
        只会输出 KV 那条，低利用率/成本信号被静默丢弃（CLI 却两条都打印），
        留档的 decision_log.md 与终端提示不一致。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 5,
                "kv_high_unactionable": True,
                "low_util_unactionable": True,
                "kv_cache_utilization": {"avg": 0.92},
            },
        )
        report = generate_reconcile_report(result)
        assert "within acceptable parameters" not in report
        assert "No action needed" not in report
        assert "no automated relief available" in report
        # 两个信号并存即存在显存压力：成本提示改用「不建议换更小的池」的措辞，
        # 不再反向建议换更便宜的池（KV 那条已建议换更大显存的池）。
        assert "memory pressure" in report
        assert "evaluate a smaller/cheaper GPU pool manually" not in report

    def test_error_rate_does_not_mask_kv_unactionable(self):
        """回归: 错误率偏高与 KV 偏高不可缓解同时成立时，两条提示都要输出.

        此前用 elif 串联，错误率那条会整条吞掉 KV 容量风险，decision_log.md 里
        看不到「KV 92% 且无自动缓解手段」——与 CLI 修复前同样的问题。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 4,
                "errors": {"total_oom": 0, "avg_error_rate": 0.37},
                "error_rate_elevated": True,
                "kv_high_unactionable": True,
                "kv_cache_utilization": {"avg": 0.92},
            },
        )
        report = generate_reconcile_report(result)
        assert "within acceptable parameters" not in report
        assert "No action needed" not in report
        assert "Elevated error rate" in report
        assert "no automated relief available" in report

    def test_elevated_error_rate_does_not_claim_latency_healthy_when_pending_violation(
        self,
    ):
        """回归: 错误率偏高 + 未达阈值的 TTFT 违反同时成立时，不得写「延迟正常」.

        此前错误率提示无条件断言 ``Latency and SLO metrics are within bounds``，
        而同一份 telemetry 里 TTFT 已连续 2 个窗口超过 SLO（未达 3 窗阈值所以不
        产出动作），报告上下两段互相打脸。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 2,
                "errors": {"total_oom": 0, "avg_error_rate": 0.37},
                "error_rate_elevated": True,
                "pending_ttft_violations": 2,
            },
        )
        report = generate_reconcile_report(result)
        assert "Elevated error rate (37%)." in report
        assert "TTFT SLO violated for 2 consecutive" in report
        # 前提不成立时不能声称延迟指标在界内
        assert "Latency and SLO metrics are within bounds" not in report
        assert "other unresolved signals are listed in this report" in report

    def test_elevated_error_rate_alone_keeps_latency_healthy_wording(self):
        """错误率偏高但无其他信号时，保留「延迟与 SLO 正常」这一有用判断."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 3,
                "errors": {"total_oom": 0, "avg_error_rate": 0.377},
                "error_rate_elevated": True,
            },
        )
        report = generate_reconcile_report(result)
        assert "Latency and SLO metrics are within bounds" in report
        assert "other unresolved signals are listed in this report" not in report

    def test_pending_itl_does_not_claim_ttft_suppressed_action_is_needed(self):
        """回归: 被冷却压制的动作来自 TTFT 时，ITL 段落不得宣称它就是所需变更.

        双延迟违反时 TTFT 与 ITL 的 elif 只生成 TTFT 候选（如降并发）。旧报告让
        ITL 段落也写「The change this breach needs is the suppressed suggestion
        above (adjust_max_num_seqs)」——把针对 TTFT 的降并发错归因为 ITL 处置。
        现仅当被压制动作 origin 与该指标一致才给出所需变更断言。
        """
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 4,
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
            },
        )
        report = generate_reconcile_report(result)
        ttft_chunk = report[
            report.index("**TTFT SLO violated") : report.index("**ITL SLO violated")
        ]
        itl_chunk = report[
            report.index("**ITL SLO violated") : report.index("## Safety Notes")
        ]
        assert "is the suppressed suggestion above" in ttft_chunk
        assert "is the suppressed suggestion above" not in itl_chunk
        assert "was generated for another signal, not for this breach" in itl_chunk
        assert "no action sized for this breach was emitted this cycle" in itl_chunk

    def test_cooldown_does_not_mask_error_rate(self):
        """回归: 冷却期压制操作时，错误率偏高的提示仍须输出."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 4,
                "cooldown_blocked": True,
                "errors": {"total_oom": 0, "avg_error_rate": 0.37},
                "error_rate_elevated": True,
            },
        )
        report = generate_reconcile_report(result)
        assert "suppressed by cooldown" in report
        assert "Elevated error rate" in report
        assert "within acceptable parameters" not in report

    def test_action_with_restart(self):
        action = ReconcileAction(
            action="change_kv_cache_dtype",
            field="kv_cache_dtype",
            from_value="auto",
            to_value="fp8",
            reason="KV high",
            confidence=0.75,
            risk_level="medium",
            requires_restart=True,
        )
        result = ReconcileResult(
            actions=[action],
            analysis_summary={"status": "analyzed", "windows": 5},
        )
        report = generate_reconcile_report(result)
        assert "Action 1: change_kv_cache_dtype" in report
        assert "Requires restart" in report

    def test_analysis_summary_rendered(self):
        analysis = {
            "status": "analyzed",
            "windows": 5,
            "ttft": {"avg": 900, "max": 1100, "trend": "increasing"},
            "itl": {"avg": 40, "max": 50, "trend": "stable"},
            "gpu_utilization": {"avg": 0.8, "max": 0.9},
            "kv_cache_utilization": {"avg": 0.8, "max": 0.92},
            "errors": {"total_oom": 2, "avg_error_rate": 0.01},
        }
        result = ReconcileResult(actions=[], analysis_summary=analysis)
        report = generate_reconcile_report(result)
        assert "Windows analyzed: 5" in report
        assert "OOM events: 2" in report

    def test_partial_analysis_dict_does_not_crash(self):
        """验证: 嵌套指标缺字段时用 .get() 兜底，不抛 KeyError."""
        analysis = {
            "status": "analyzed",
            "windows": 3,
            "ttft": {"max": 900, "trend": "stable"},  # 缺 avg
            "errors": {},  # 缺全部字段
        }
        result = ReconcileResult(actions=[], analysis_summary=analysis)
        report = generate_reconcile_report(result)
        assert "Windows analyzed: 3" in report
        assert "OOM events: 0" in report

    def test_unknown_trend_surfaced_with_note(self):
        """回归: 窗口数不足时报告写 trend=unknown 并说明原因，而不是兜底 stable."""
        analysis = {
            "status": "analyzed",
            "windows": 2,
            "ttft": {"avg": 900, "max": 900, "trend": "unknown"},
            "itl": {"avg": 40, "max": 40, "trend": "unknown"},
            "queue_depth": {"avg": 3, "max": 3, "trend": "unknown"},
        }
        result = ReconcileResult(actions=[], analysis_summary=analysis)
        report = generate_reconcile_report(result)
        assert "trend=unknown" in report
        assert "trend=stable" not in report
        assert "a trend needs at least 3 windows" in report

    def test_missing_trend_field_falls_back_to_unknown(self):
        """回归: 分析字典里没有 trend 字段时兜底 unknown，不能说成 stable."""
        analysis = {
            "status": "analyzed",
            "windows": 5,
            "ttft": {"avg": 900, "max": 900},
        }
        result = ReconcileResult(actions=[], analysis_summary=analysis)
        report = generate_reconcile_report(result)
        assert "trend=unknown" in report

    def test_change_gpu_pool_empty_target(self):
        """回归: change_gpu_pool 的 to_value 为空（需人工选池）时，
        报告不应输出「from A to 空」这种看似损坏的变更描述。
        """
        action = ReconcileAction(
            action="change_gpu_pool",
            field="gpu_pool",
            from_value="h800-sxm",
            to_value="",
            reason="TP already minimal, suggesting a higher-compute GPU pool instead",
            confidence=0.65,
            risk_level="high",
            requires_restart=True,
        )
        result = ReconcileResult(
            actions=[action],
            analysis_summary={"status": "analyzed", "windows": 5},
        )
        report = generate_reconcile_report(result)
        assert "to ``" not in report
        assert "manual selection" in report
        assert "h800-sxm" in report


def test_confidence_level_matches_profile_lookup_sources():
    """回归: 置信度档位与 ProfileLookup 的 source/confidence 一一对应.

    报告文案与 CLI 摘要共用该映射：两处各写一份 0.8/0.6/0.4 时，调阈值必然漏改
    一处，终端与报告会对同一份方案给出不同档位。
    """
    assert confidence_level(1.0) == "exact"  # 精确匹配
    assert confidence_level(0.7) == "interpolated"  # 同卡插值
    assert confidence_level(0.5) == "scaled"  # 跨 GPU 缩放
    assert confidence_level(0.3) == "default"  # 保守默认
    # 边界值归入更高一档，避免 0.8/0.6/0.4 恰好落在低档
    assert confidence_level(0.8) == "exact"
    assert confidence_level(0.6) == "interpolated"
    assert confidence_level(0.4) == "scaled"
