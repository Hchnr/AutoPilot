"""方案评分器测试."""

import pytest

from autopilot.estimator.memory import MemoryEstimator
from autopilot.estimator.profile_lookup import ProfileLookup
from autopilot.models import (
    BackendsConfig,
    ClusterSpec,
    DeploymentPlan,
    GpuPool,
    ModelSpec,
    PlanResult,
    ProfilesConfig,
    RuntimeProfile,
    SloConfig,
    SloConstraints,
    SloObjective,
    WorkloadSummary,
)
from autopilot.planner.candidate_generator import generate_candidates
from autopilot.planner.scorer import score_and_rank


@pytest.fixture
def profiles():
    return ProfilesConfig(
        profiles=[
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="bf16",
                tp=4,
                maximum_prefill_tokens_per_second=24000,
                maximum_decode_tokens_per_second=3600,
                base_ttft_ms=150,
                base_itl_ms=18,
            ),
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="fp8",
                tp=4,
                maximum_prefill_tokens_per_second=30000,
                maximum_decode_tokens_per_second=4200,
                base_ttft_ms=130,
                base_itl_ms=16,
            ),
        ]
    )


@pytest.fixture
def cluster():
    return ClusterSpec(
        gpu_pools=[
            GpuPool(
                id="h800",
                gpu_type="H800-80GB",
                count=8,
                memory_gb=80,
                topology="nvlink",
                hourly_cost_per_gpu=3.5,
            ),
        ]
    )


@pytest.fixture
def workload():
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


def _make_plan(**kwargs) -> DeploymentPlan:
    defaults = dict(
        gpu_pool="h800",
        gpu_type="H800-80GB",
        backend="vllm",
        replicas=1,
        tensor_parallel=4,
        pipeline_parallel=1,
        precision="bf16",
        kv_cache_dtype="auto",
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
    )
    defaults.update(kwargs)
    return DeploymentPlan(**defaults)


class TestScorer:
    """评分器测试集."""

    def test_ttft_uses_prefill_throughput(self, profiles, cluster, workload):
        """验证: TTFT 随输入长度增加，且与 prefill 吞吐自洽."""
        from autopilot.planner.scorer import _estimate_latency, _resolve_profile

        profile_lookup = ProfileLookup(profiles=profiles)
        plan = _make_plan(replicas=1)
        gp, pr = _resolve_profile(plan, profile_lookup, cluster)

        short = workload.model_copy(update={"input_tokens_p90": 1000})
        long = workload.model_copy(update={"input_tokens_p90": 4000})
        ttft_short, _, _ = _estimate_latency(plan, short, gp, pr)
        ttft_long, _, _ = _estimate_latency(plan, long, gp, pr)

        # 输入越长，TTFT 越大
        assert ttft_long > ttft_short
        # 差值应约等于 (4000-1000)/prefill_吞吐*1000
        prefill_tps = pr.profile.maximum_prefill_tokens_per_second
        expected_delta = (4000 - 1000) / prefill_tps * 1000.0
        assert abs((ttft_long - ttft_short) - expected_delta) < 1.0

    def test_latency_uses_peak_not_average_concurrency(
        self, profiles, cluster, workload
    ):
        """回归: 延迟/SLO 判定按峰值并发，不是平均并发.

        突发流量下平均并发 6、峰值并发 60：每副本批量上限 16 时峰值要排 4 轮、
        批内负载系数 1.6，TTFT 应是平均口径的数倍。此前按 estimated_concurrency
        估算，会让「峰值必然超 SLO」的方案以「在 SLO 内」被推荐；而同一份报告里
        的容量余量本来就按 peak_rps 算，两个口径必须同源。
        """
        from autopilot.planner.scorer import _estimate_latency, _resolve_profile

        profile_lookup = ProfileLookup(profiles=profiles)
        plan = _make_plan(replicas=1, max_num_seqs=16)
        gp, pr = _resolve_profile(plan, profile_lookup, cluster)

        calm = workload.model_copy(update={"peak_concurrency": 6.0})
        bursty = workload.model_copy(update={"peak_concurrency": 60.0})
        ttft_calm, _, _ = _estimate_latency(plan, calm, gp, pr)
        ttft_bursty, _, _ = _estimate_latency(plan, bursty, gp, pr)

        assert ttft_bursty > ttft_calm * 3

    def test_missing_peak_concurrency_falls_back_to_average(
        self, profiles, cluster, workload
    ):
        """对照: 旧产物/手工构造没有峰值并发时，回退到平均并发而不是 0."""
        from autopilot.planner.scorer import _estimate_latency, _resolve_profile

        profile_lookup = ProfileLookup(profiles=profiles)
        plan = _make_plan(replicas=1, max_num_seqs=16)
        gp, pr = _resolve_profile(plan, profile_lookup, cluster)

        legacy = workload.model_copy(update={"peak_concurrency": 0.0})
        ttft_legacy, _, _ = _estimate_latency(plan, legacy, gp, pr)
        ttft_average, _, _ = _estimate_latency(
            plan, workload.model_copy(update={"peak_concurrency": 6.0}), gp, pr
        )

        assert ttft_legacy == pytest.approx(ttft_average)

    def test_capacity_headroom_considers_prefill(self, profiles, cluster, workload):
        """验证: 容量余量受 prefill 瓶颈约束（高读入时余量下降）."""
        from autopilot.planner.scorer import (
            _compute_capacity_headroom,
            _resolve_profile,
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        plan = _make_plan(replicas=1)
        gp, pr = _resolve_profile(plan, profile_lookup, cluster)

        low_read = workload.model_copy(
            update={"peak_rps": 1.0, "input_tokens_p90": 1000}
        )
        high_read = workload.model_copy(
            update={"peak_rps": 1.0, "input_tokens_p90": 20000}
        )
        head_low = _compute_capacity_headroom(plan, low_read, gp, pr)
        head_high = _compute_capacity_headroom(plan, high_read, gp, pr)
        assert head_high < head_low

    def test_slo_hard_constraint(self, profiles, cluster, workload):
        """验证: SLO 不满足的方案被淘汰."""
        strict_slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=100, p95_itl_ms=10),  # 极严格
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        candidates = [_make_plan(replicas=1)]
        ranked = score_and_rank(
            candidates, workload, strict_slo, profile_lookup, cluster
        )
        # 极严格 SLO → 该方案应被淘汰
        assert ranked == []

    def test_rejection_reasons_are_counted(self, profiles, cluster, workload):
        """回归: 全部候选被淘汰时要能说清是 TTFT/ITL/容量余量哪一类卡住.

        此前只抛「无法生成任何可行部署方案，请检查约束条件」，运维无法判断该
        放宽延迟阈值、加副本还是换池。
        """
        from autopilot.planner.diagnostics import CandidateDiagnostics

        strict_slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=100, p95_itl_ms=10),
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        diagnostics = CandidateDiagnostics()
        ranked = score_and_rank(
            [_make_plan(replicas=1)],
            workload,
            strict_slo,
            profile_lookup,
            cluster,
            diagnostics=diagnostics,
        )
        assert ranked == []
        assert diagnostics.rejected_ttft == 1
        assert "TTFT 超 SLO" in diagnostics.describe()

    def test_capacity_rejection_counted_separately(self, profiles, cluster, workload):
        """验证: TTFT 达标但容量余量不足时计入 rejected_capacity 而非 TTFT."""
        from autopilot.planner.diagnostics import CandidateDiagnostics

        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=10000,
                p95_itl_ms=1000,
                minimum_capacity_headroom=0.99,
            ),
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        diagnostics = CandidateDiagnostics()
        ranked = score_and_rank(
            [_make_plan(replicas=1)],
            workload,
            slo,
            profile_lookup,
            cluster,
            diagnostics=diagnostics,
        )
        assert ranked == []
        assert diagnostics.rejected_capacity == 1
        assert diagnostics.rejected_ttft == 0
        assert "容量余量低于下限" in diagnostics.describe()

    def test_cost_ranking(self, profiles, cluster, workload):
        """验证: minimize_cost 时，低成本方案排名靠前."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=2000, p95_itl_ms=100),  # 宽松
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        candidates = [
            _make_plan(replicas=1),  # 4 GPUs → $14/hr
            _make_plan(replicas=2),  # 8 GPUs → $28/hr
        ]
        ranked = score_and_rank(candidates, workload, slo, profile_lookup, cluster)
        if len(ranked) >= 2:
            assert ranked[0].estimated_hourly_cost <= ranked[1].estimated_hourly_cost

    def test_at_least_scored(self, profiles, cluster, workload):
        """验证: 候选方案会被评分."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=2000, p95_itl_ms=100, minimum_capacity_headroom=0.0
            ),
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        candidates = [_make_plan(replicas=2)]
        ranked = score_and_rank(candidates, workload, slo, profile_lookup, cluster)
        assert len(ranked) > 0
        assert ranked[0].score > 0

    def test_rationale_generated(self, profiles, cluster, workload):
        """验证: 方案有决策理由."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=2000, p95_itl_ms=100, minimum_capacity_headroom=0.0
            ),
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        candidates = [_make_plan(replicas=2)]
        ranked = score_and_rank(candidates, workload, slo, profile_lookup, cluster)
        assert len(ranked) > 0
        assert "tp" in ranked[0].rationale
        assert "precision" in ranked[0].rationale

    def test_slo_filters_violating_plans(self, profiles, cluster, workload):
        """验证: 不满足 SLO 的方案被过滤掉."""
        # 极严格 SLO：TTFT 50ms, ITL 5ms — 几乎不可能满足
        strict_slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=50, p95_itl_ms=5, minimum_capacity_headroom=0.0
            ),
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        candidates = [_make_plan(replicas=1), _make_plan(replicas=2)]
        ranked = score_and_rank(
            candidates, workload, strict_slo, profile_lookup, cluster
        )
        # 严格 SLO 下应过滤大部分或全部方案
        assert len(ranked) < len(candidates)

    def test_communication_penalty_affects_scoring(self, profiles, workload):
        """回归: docs/plan.md 评估重点覆盖表声明「GPU 拓扑对并行方案的影响」由
        test_scorer.py 验证——本测试补齐该声明：同一方案在 PCIe 拓扑下应比
        NVLink 拓扑得到更差（或至少不同）的延迟估算与得分，使通信惩罚在
        评分路径上可观测，而非仅作为 profile 字段校验存在。
        """
        from autopilot.planner.scorer import _estimate_latency, _resolve_profile

        nvlink_cluster = ClusterSpec(
            gpu_pools=[
                GpuPool(
                    id="h800",
                    gpu_type="H800-80GB",
                    count=8,
                    memory_gb=80,
                    topology="nvlink",
                    hourly_cost_per_gpu=3.5,
                ),
            ]
        )
        pcie_cluster = nvlink_cluster.model_copy(deep=True)
        pcie_cluster.gpu_pools[0].topology = "pcie"

        plan = _make_plan(replicas=1)
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=800, p95_itl_ms=45, minimum_capacity_headroom=0.0
            ),
        )

        gp_nv, pr_nv = _resolve_profile(plan, ProfileLookup(profiles=profiles), nvlink_cluster)
        gp_pcie, pr_pcie = _resolve_profile(plan, ProfileLookup(profiles=profiles), pcie_cluster)
        ttft_nv, itl_nv, _ = _estimate_latency(plan, workload, gp_nv, pr_nv)
        ttft_pcie, itl_pcie, _ = _estimate_latency(plan, workload, gp_pcie, pr_pcie)

        # PCIe 通信惩罚使延迟估算变差（惩罚因子 > 1，严格增大）
        assert ttft_pcie > ttft_nv
        assert itl_pcie > itl_nv
        # 排序结果随之不同：两侧都通过硬约束时分数不同，pcie 侧也可能直接被淘汰
        rank_nv = score_and_rank([plan.model_copy(deep=True)], workload, slo, ProfileLookup(profiles=profiles), nvlink_cluster)
        rank_pcie = score_and_rank([plan.model_copy(deep=True)], workload, slo, ProfileLookup(profiles=profiles), pcie_cluster)
        if rank_nv and rank_pcie:
            assert rank_nv[0].score != rank_pcie[0].score

    def test_low_confidence_still_pruned_by_slo(self, profiles, cluster, workload):
        """验证: 低置信度(scaled=0.5)方案也必须受 SLO 硬约束约束（不得免检）."""
        # profile 仅有 H800-80GB；簇使用未知 GPU 类型 A100-40GB → 跨 GPU 缩放 conf=0.5
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=50, p95_itl_ms=5, minimum_capacity_headroom=0.0
            ),
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        unknown_cluster = ClusterSpec(
            gpu_pools=[
                GpuPool(
                    id="a100",
                    gpu_type="A100-40GB",
                    count=8,
                    memory_gb=40,
                    topology="pcie",
                    hourly_cost_per_gpu=2.0,
                ),
            ]
        )
        plan = _make_plan(gpu_pool="a100", gpu_type="A100-40GB")
        ranked = score_and_rank([plan], workload, slo, profile_lookup, unknown_cluster)
        assert plan.confidence == 0.5
        # 即便置信度低，超 SLO 也必须被淘汰
        assert ranked == []

    def test_goodput_ranking_differs_from_cost(self, profiles, cluster):
        """验证: maximize_goodput 和 minimize_cost 目标下排序可能不同."""
        cost_slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=3000, p95_itl_ms=200, minimum_capacity_headroom=0.0
            ),
        )
        goodput_slo = SloConfig(
            objective=SloObjective(primary="maximize_goodput"),
            constraints=SloConstraints(
                p95_ttft_ms=3000, p95_itl_ms=200, minimum_capacity_headroom=0.0
            ),
        )
        workload = WorkloadSummary(
            input_tokens_p50=500,
            input_tokens_p90=1000,
            input_tokens_p99=1500,
            output_tokens_p50=100,
            output_tokens_p90=200,
            output_tokens_p99=300,
            avg_rps=2.0,
            peak_rps=3.0,
            burst_ratio=1.5,
            prefix_reuse_rate=0.0,
            total_requests=100,
            requests_with_prefix=0,
            estimated_concurrency=2.0,
            is_prefill_heavy=False,
            is_latency_sensitive=True,
            has_time_pattern=False,
        )
        profile_lookup = ProfileLookup(profiles=profiles)

        # 注意：score_and_rank 会就地写入 plan.score，两次调用必须使用独立实例
        ranked_cost = score_and_rank(
            [_make_plan(replicas=1), _make_plan(replicas=2)],
            workload,
            cost_slo,
            profile_lookup,
            cluster,
        )
        ranked_goodput = score_and_rank(
            [_make_plan(replicas=1), _make_plan(replicas=2)],
            workload,
            goodput_slo,
            profile_lookup,
            cluster,
        )

        assert len(ranked_cost) == 2
        assert len(ranked_goodput) == 2

        # minimize_cost 应更偏好 1 副本（便宜）
        assert ranked_cost[0].estimated_hourly_cost <= ranked_cost[1].estimated_hourly_cost

        # goodput 目标下调低了对成本的权重，1/2 副本的分数差距应小于 cost 目标
        cost_gap = ranked_cost[0].score - ranked_cost[1].score
        goodput_gap = ranked_goodput[0].score - ranked_goodput[1].score
        assert goodput_gap < cost_gap

    def test_dedup_equivalent_kv_dtype(self, profiles, cluster, workload):
        """验证: 仅 kv_cache_dtype 不同但实际等价的候选被去重（保留最高分）."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=3000, p95_itl_ms=200, minimum_capacity_headroom=0.0
            ),
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        # bf16 权重下 auto 与 fp8 的 KV dtype 实际不同；但 fp8 权重下 auto≡fp8
        candidates = [
            _make_plan(precision="fp8", kv_cache_dtype="auto", replicas=4),
            _make_plan(precision="fp8", kv_cache_dtype="fp8", replicas=4),
            _make_plan(precision="bf16", kv_cache_dtype="auto", replicas=4),
            _make_plan(precision="bf16", kv_cache_dtype="fp8", replicas=4),
        ]
        ranked = score_and_rank(candidates, workload, slo, profile_lookup, cluster)
        # fp8: auto≡fp8 合并为 1；bf16: auto≠fp8 保留 2 → 共 3
        assert len(ranked) == 3
        precisions_kv = {(p.precision, p.kv_cache_dtype) for p in ranked}
        assert ("fp8", "auto") in precisions_kv or ("fp8", "fp8") in precisions_kv
        # bf16 的两种 KV dtype 行为不同，应都保留
        assert ("bf16", "auto") in precisions_kv
        assert ("bf16", "fp8") in precisions_kv

    def test_memory_headroom_computed(self, profiles, cluster, workload):
        """验证: 显存余量随峰值显存升高而下降，并被写入方案."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=3000, p95_itl_ms=200, minimum_capacity_headroom=0.0
            ),
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        light = _make_plan(
            precision="fp8", kv_cache_dtype="fp8", replicas=4,
            estimated_peak_memory_per_gpu_gb=20.0,
        )
        heavy = _make_plan(
            precision="bf16", kv_cache_dtype="auto", replicas=4,
            estimated_peak_memory_per_gpu_gb=60.0,
        )
        ranked = score_and_rank(
            [light, heavy], workload, slo, profile_lookup, cluster
        )
        by_prec = {p.precision: p for p in ranked}
        assert by_prec["fp8"].estimated_memory_headroom > (
            by_prec["bf16"].estimated_memory_headroom
        )
        assert 0.0 <= by_prec["fp8"].estimated_memory_headroom <= 1.0


class TestLargerTpRationale:
    """报告须解释「为什么没有选择更大的 TP」（任务书可解释性要求）."""

    def test_larger_tp_explained_when_exists(self, profiles, cluster, workload):
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4, estimated_hourly_cost=14.0)
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8, estimated_hourly_cost=28.0)
        larger.estimated_p95_ttft_ms = 234.0
        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "未选择更大 TP" in note
        assert "TP=8" in note
        assert "2.0 倍" in note
        assert "inf" not in note

    def test_zero_cost_pool_omits_ratio(self, profiles, cluster, workload):
        """回归: 推荐方案成本为 0（免费池）时不应输出 "inf 倍" 这种无效比值."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4, estimated_hourly_cost=0.0)
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8, estimated_hourly_cost=0.0)
        larger.estimated_p95_ttft_ms = 234.0
        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "未选择更大 TP" in note
        assert "inf" not in note
        assert "倍" not in note
        assert "P95 TTFT 仅改善约 51ms" in note
        # 无成本依据时不得输出成本断言「性价比不足」
        assert "性价比不足" not in note
        assert "综合得分更低" in note

    def test_tradeoff_headroom_and_tp_reason_keep_precision(self):
        """回归: plan 理由里的 :.0% 会把不同容量余量印成同一个整数百分比."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(
            tensor_parallel=4, replicas=4, estimated_hourly_cost=14.0
        )
        recommended.estimated_p95_ttft_ms = 285.0
        recommended.estimated_capacity_headroom = 0.246
        larger = _make_plan(tensor_parallel=8, replicas=2, estimated_hourly_cost=28.0)
        larger.estimated_p95_ttft_ms = 234.0
        larger.estimated_capacity_headroom = 0.2504
        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "容量余量 25.04% vs 24.6%" in note
        assert "25% vs 25%" not in note

    def test_no_note_when_no_larger_tp(self, profiles, cluster, workload):
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=8, estimated_hourly_cost=28.0)
        smaller = _make_plan(tensor_parallel=4, estimated_hourly_cost=14.0)
        assert _explain_larger_tp(recommended, [recommended, smaller]) == ""

    def test_no_note_when_larger_tp_on_other_pool(self, profiles, cluster, workload):
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4, estimated_hourly_cost=14.0)
        other = _make_plan(
            gpu_pool="l40s", tensor_parallel=8, estimated_hourly_cost=20.0
        )
        assert _explain_larger_tp(recommended, [recommended, other]) == ""

    def test_cheaper_larger_tp_with_other_replicas_not_called_poor_value(self):
        """回归: 更大 TP 方案只是副本数更少（更便宜）时，不得判成「性价比不足」.

        实测 TP=2/7 副本（21.0/h）被推荐、TP=4/2 副本（12.0/h）排在其后：
        旧文案写「其成本约为推荐的 0.6 倍，P95 TTFT 未见改善，性价比不足」——
        比推荐便宜 40% 的方案被扣上「性价比不足」，成本差其实全部来自副本数。
        """
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=2, replicas=7)
        recommended.estimated_hourly_cost = 21.0
        recommended.estimated_p95_ttft_ms = 900.0
        recommended.estimated_capacity_headroom = 0.45
        larger = _make_plan(tensor_parallel=4, replicas=2)
        larger.estimated_hourly_cost = 12.0
        larger.estimated_p95_ttft_ms = 950.0
        larger.estimated_capacity_headroom = 0.12

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "性价比不足" not in note
        # 必须点名副本数差异，并说明成本差不能归因给 TP
        assert "2 副本 vs 推荐 7 副本" in note
        assert "不代表 TP 自身代价" in note
        assert "21.0" in note and "12.0" in note
        assert "容量余量 12% vs 45%" in note

    def test_same_replicas_alt_attributes_cost_to_tp(self):
        """验证: 存在同副本数对照时，成本倍数确实只反映 TP."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=2, replicas=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 900.0
        # 副本数不同的更大 TP 方案（不应被选中当作 TP 代价对照）
        other_replicas = _make_plan(tensor_parallel=8, replicas=1)
        other_replicas.estimated_hourly_cost = 9.0
        other_replicas.estimated_p95_ttft_ms = 700.0
        same_replicas = _make_plan(tensor_parallel=4, replicas=4)
        same_replicas.estimated_hourly_cost = 28.0
        same_replicas.estimated_p95_ttft_ms = 800.0

        note = _explain_larger_tp(
            recommended, [recommended, other_replicas, same_replicas]
        )
        assert "TP=4" in note
        assert "2.0 倍" in note
        assert "性价比不足" in note

    def test_same_replicas_cost_ratio_above_one_keeps_precision(self):
        """回归: 成本高 4% 时 ``:.1f`` 印成「1.0 倍」却断言「性价比不足」."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4, replicas=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8, replicas=4)
        larger.estimated_hourly_cost = 14.56
        larger.estimated_p95_ttft_ms = 285.0

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "1.04 倍" in note
        assert "1.0 倍" not in note
        assert "性价比不足" in note

    def test_same_replicas_cost_float_noise_not_called_poor_value(self):
        """对照: 成本相同的浮点噪声不得把结论从综合得分改成性价比不足."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4, replicas=4)
        recommended.estimated_hourly_cost = 10.0
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8, replicas=4)
        larger.estimated_hourly_cost = 10.0 + 1e-13
        larger.estimated_p95_ttft_ms = 285.0

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "1.0 倍" in note
        assert "综合得分更低" in note
        assert "性价比不足" not in note

    def test_cheaper_same_replicas_alt_not_called_poor_value(self):
        """验证: 同副本数但总卡数不变（PP 更小）时也不断言「性价比不足」."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4, pipeline_parallel=2, replicas=1)
        recommended.estimated_hourly_cost = 28.0
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8, pipeline_parallel=1, replicas=1)
        larger.estimated_hourly_cost = 28.0
        larger.estimated_p95_ttft_ms = 285.0

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "1.0 倍" in note
        assert "性价比不足" not in note
        assert "综合得分更低" in note

    def test_larger_tp_worse_latency_is_stated_as_regression(self):
        """回归: 更大 TP 的 P95 TTFT 反而更差时，理由须写「变差」而不是「未见改善」.

        实测 scenario_2（长生成）推荐 TP=4（158.39ms），同一池同副本的 TP=8 估算
        171.92ms、成本 2.0 倍：旧文案写「P95 TTFT 未见改善，性价比不足」，读者会
        以为两者持平；实际是成本翻倍且延迟倒退 14ms，方向与产物里的两个估算值相反。
        """
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 158.39
        larger = _make_plan(tensor_parallel=8)
        larger.estimated_hourly_cost = 28.0
        larger.estimated_p95_ttft_ms = 171.92

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "P95 TTFT 反而变差约 14ms" in note
        assert "158.39ms → 171.92ms" in note
        # 持平的说法会掩盖倒退方向
        assert "未见改善" not in note
        # 更贵且更慢，性价比结论仍然成立
        assert "2.0 倍" in note
        assert "性价比不足" in note

    def test_larger_tp_worse_latency_pair_not_rounded_equal(self):
        """回归: 「反而变差」括号里的两端按 :.0f 会把不同值印成同一个数.

        推荐 800.6ms、更大 TP 801.4ms 差 0.8ms（注明「变差约 1ms」），旧文案
        写「（801ms → 801ms）」——两端相等却称变差，读者看不出倒退发生在哪。
        """
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 800.6
        larger = _make_plan(tensor_parallel=8)
        larger.estimated_hourly_cost = 28.0
        larger.estimated_p95_ttft_ms = 801.4

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "P95 TTFT 反而变差约 1ms（800.6ms → 801.4ms）" in note
        assert "（801ms → 801ms）" not in note

    def test_larger_tp_sub_ms_delta_not_rounded_to_zero_gain(self):
        """回归: 差值不足 1ms 时写「未见改善」，不能写「仅改善约 0ms」."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8)
        larger.estimated_hourly_cost = 28.0
        larger.estimated_p95_ttft_ms = 284.6

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "未见改善" in note
        assert "仅改善约 0ms" not in note
        assert "变差" not in note

    def test_larger_tp_improvement_still_reported_with_magnitude(self):
        """对照: 更大 TP 确实更好时仍报出改善幅度，不误判成倒退."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 285.12
        larger = _make_plan(tensor_parallel=8)
        larger.estimated_hourly_cost = 28.0
        larger.estimated_p95_ttft_ms = 233.56

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "P95 TTFT 仅改善约 52ms" in note
        assert "变差" not in note
        assert "未见改善" not in note

    def test_rationale_includes_larger_tp_note_in_ranking(self, cluster):
        """端到端: score_and_rank 会给推荐方案补上更大 TP 的说明."""
        profiles_cfg = ProfilesConfig(
            profiles=[
                RuntimeProfile(
                    gpu_type="H800-80GB",
                    backend="vllm",
                    precision="bf16",
                    tp=tp,
                    maximum_prefill_tokens_per_second=24000,
                    maximum_decode_tokens_per_second=40000,
                    base_ttft_ms=150,
                    base_itl_ms=18,
                )
                for tp in (4, 8)
            ]
        )
        profile_lookup = ProfileLookup(profiles=profiles_cfg)
        light = WorkloadSummary(
            input_tokens_p50=2000,
            input_tokens_p90=3000,
            input_tokens_p99=5000,
            output_tokens_p50=300,
            output_tokens_p90=500,
            output_tokens_p99=800,
            avg_rps=10.0,
            peak_rps=5.0,
            burst_ratio=1.5,
            prefix_reuse_rate=0.7,
            total_requests=500,
            requests_with_prefix=400,
            estimated_concurrency=6.0,
            is_prefill_heavy=True,
            is_latency_sensitive=True,
            has_time_pattern=False,
        )
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=3000, p95_itl_ms=200, minimum_capacity_headroom=0.0
            ),
        )
        plans = [
            _make_plan(tensor_parallel=4),
            _make_plan(tensor_parallel=8),
        ]
        ranked = score_and_rank(plans, light, slo, profile_lookup, cluster)
        assert len(ranked) == 2
        assert ranked[0].tensor_parallel == 4
        assert "未选择更大 TP" in ranked[0].rationale["tp"]
        assert "TP=8" in ranked[0].rationale["tp"]


class TestPrefixCacheRationale:
    """关闭 Prefix Cache 时理由应指向真正的瓶颈（覆盖率或复用率）."""

    def _workload(self, **kw) -> WorkloadSummary:
        base = dict(
            input_tokens_p50=2000,
            input_tokens_p90=3000,
            input_tokens_p99=5000,
            output_tokens_p50=300,
            output_tokens_p90=500,
            output_tokens_p99=800,
            avg_rps=10.0,
            peak_rps=15.0,
            burst_ratio=1.5,
            prefix_reuse_rate=0.5,
            total_requests=1000,
            requests_with_prefix=400,
            estimated_concurrency=6.0,
            is_prefill_heavy=True,
            is_latency_sensitive=True,
            has_time_pattern=False,
        )
        base.update(kw)
        return WorkloadSummary(**base)

    def test_prefix_cache_rationale_keeps_precision_below_thresholds(self):
        """回归: 覆盖率 29.96% / 复用率 19.96% 曾被印成 30% / 20%（需 >30% / >20%）."""
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        workload = self._workload(
            total_requests=10000,
            requests_with_prefix=2996,
            prefix_reuse_rate=0.1996,
        )
        reason = _disabled_prefix_cache_reason(workload)
        assert "覆盖率仅 29.96%(需 >30%)" in reason
        assert "复用率仅 19.96%(需 >30%)" in reason
        assert "覆盖率仅 30%" not in reason

    def test_reuse_float_noise_at_threshold_attributed_to_reuse(self):
        """回归: 复用率 1 - 7/10 = 0.30000000000000004 曾被当作达标，关闭理由
        转而归咎后端；应作为未超过 30% 边界展示为「复用率仅 30%(需 >30%)」。
        """
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        reason = _disabled_prefix_cache_reason(
            self._workload(
                total_requests=20,
                requests_with_prefix=10,
                prefix_reuse_rate=1.0 - 7 / 10,
            )
        )
        assert "复用率仅 30%(需 >30%)" in reason
        assert "覆盖率" not in reason
        assert "后端" not in reason

    def test_low_reuse_only_keeps_precision_below_threshold(self):
        """回归: 覆盖率达标但复用率 29.996% 曾被印成「复用率仅 30%(需 >30%)」。

        复用率单独不达标时走独立分支，此前未传 reference，结果与被比较的 30%
        阈值完全相同却仍称「仅」，读者无法看出为何关闭 Prefix Cache。对照恰好
        等于 30% 的边界值保持简洁显示 30%（仍不满足 >30%）。
        """
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        workload = self._workload(
            total_requests=1000,
            requests_with_prefix=800,
            prefix_reuse_rate=0.29996,
        )
        reason = _disabled_prefix_cache_reason(workload)
        assert "复用率仅 29.996%(需 >30%)" in reason
        assert "覆盖率" not in reason

        boundary = _disabled_prefix_cache_reason(
            self._workload(
                total_requests=1000,
                requests_with_prefix=800,
                prefix_reuse_rate=0.3,
            )
        )
        assert "复用率仅 30%(需 >30%)" in boundary

    def test_both_low_keeps_reuse_precision_below_threshold(self):
        """回归: 覆盖率与复用率同时不达标时，复用率 29.996% 曾被印成 30%。

        对照覆盖率 29.996% 已经保留精度（上轮修复），同一句中复用率仍丢精度，
        造成「29.996%(需 >30%)、复用率仅 30%(需 >30%)」的自相矛盾展示。
        """
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        workload = self._workload(
            total_requests=10000,
            requests_with_prefix=2999,
            prefix_reuse_rate=0.29996,
        )
        reason = _disabled_prefix_cache_reason(workload)
        assert "覆盖率仅 29.99%(需 >30%)" in reason
        assert "复用率仅 29.996%(需 >30%)" in reason

    def test_low_coverage_cited_when_reuse_ok(self):
        """验证: 复用率达标但覆盖率不足时，理由指向覆盖率而非复用率。

        回归: 此前无论何种原因统一写「复用率仅 X%」，当复用率其实达标（如 50%）
        时正确性反转，误导用户以为复用率是瓶颈。
        """
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        reason = _disabled_prefix_cache_reason(
            self._workload(requests_with_prefix=93, prefix_reuse_rate=0.5)
        )
        assert "覆盖率" in reason
        assert "复用率" not in reason

    def test_low_reuse_cited_when_coverage_ok(self):
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        reason = _disabled_prefix_cache_reason(
            self._workload(requests_with_prefix=800, prefix_reuse_rate=0.0)
        )
        assert "复用率" in reason
        assert "覆盖率" not in reason

    def test_both_low_cited(self):
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        reason = _disabled_prefix_cache_reason(
            self._workload(requests_with_prefix=100, prefix_reuse_rate=0.1)
        )
        assert "覆盖率" in reason
        assert "复用率" in reason

    def test_backend_unsupported_not_attributed_to_workload(self):
        """回归: workload 两指标均达标但后端不支持 prefix_cache 时关闭，
        理由不应输出与实际数值矛盾的「覆盖率/复用率仅 X%」。
        """
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        reason = _disabled_prefix_cache_reason(
            self._workload(requests_with_prefix=900, prefix_reuse_rate=0.9)
        )
        assert "后端" in reason
        assert "复用率" not in reason
        assert "覆盖率" not in reason

    def test_enabled_rationale_mentions_coverage_and_reuse(self, profiles, cluster):
        """验证: 启用时理由同时给出覆盖率与复用率，便于用户核对."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=3000, p95_itl_ms=200, minimum_capacity_headroom=0.0
            ),
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        plan = _make_plan(replicas=4, enable_prefix_cache=True)
        ranked = score_and_rank(
            [plan],
            self._workload(requests_with_prefix=900, prefix_reuse_rate=0.9),
            slo,
            profile_lookup,
            cluster,
        )
        assert len(ranked) == 1
        rationale = ranked[0].rationale["prefix_cache"]
        assert "覆盖率" in rationale
        assert "复用率" in rationale


class TestObjectiveWeights:
    """优化目标权重与 secondary 语义."""

    def test_weights_match_documented_table(self):
        from autopilot.planner.scorer import _weights_for

        cost_slo = SloConfig(
            objective=SloObjective(
                primary="minimize_hourly_cost", secondary="minimize_hourly_cost"
            ),
            constraints=SloConstraints(),
        )
        goodput_slo = SloConfig(
            objective=SloObjective(
                primary="maximize_goodput", secondary="maximize_goodput"
            ),
            constraints=SloConstraints(),
        )
        assert _weights_for(cost_slo) == (0.5, 0.2, 0.2, 0.1)
        assert _weights_for(goodput_slo) == (0.2, 0.3, 0.4, 0.1)

    def test_weights_depend_only_on_primary(self):
        """secondary 不改变主权重（仅在排序时打破同分）。"""
        from autopilot.planner.scorer import _weights_for

        a = SloConfig(
            objective=SloObjective(
                primary="minimize_hourly_cost", secondary="maximize_goodput"
            ),
            constraints=SloConstraints(),
        )
        b = SloConfig(
            objective=SloObjective(
                primary="minimize_hourly_cost", secondary="minimize_hourly_cost"
            ),
            constraints=SloConstraints(),
        )
        assert _weights_for(a) == _weights_for(b)

    def test_objective_literal_validation(self):
        import pytest as _pytest
        from pydantic import ValidationError

        with _pytest.raises(ValidationError):
            SloObjective(primary="minimize_cost")  # 拼写错误
        with _pytest.raises(ValidationError):
            SloObjective(secondary="balanced")

    def test_objective_rejects_unknown_field(self):
        """回归: primary 拼错(primry)不应被静默忽略而回退默认目标."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SloObjective(**{"primry": "maximize_goodput"})

    def test_slo_config_rejects_unknown_field(self):
        """回归: SLO 顶层未知键应被拒绝，避免配置被静默忽略."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SloConfig(
                **{
                    "objective": {"primary": "maximize_goodput"},
                    "constraints": {"p95_ttft_ms": 800},
                    "foobar": 1,
                }
            )


class TestPrecisionRationale:
    """精度理由应按实际精度表述（回归: 非 fp8 一律误述为 BF16 全精度）."""

    def test_fp8_mentions_fp8(self):
        from autopilot.planner.scorer import _precision_rationale

        assert "FP8" in _precision_rationale("fp8")

    def test_bf16_mentions_bf16(self):
        from autopilot.planner.scorer import _precision_rationale

        assert "BF16" in _precision_rationale("bf16")

    def test_int8_not_misstated_as_bf16(self):
        """回归: int8/int4 不应被表述为「BF16 全精度」."""
        from autopilot.planner.scorer import _precision_rationale

        for p in ("int8", "int4"):
            text = _precision_rationale(p)
            assert "BF16" not in text
            assert p.upper() in text

    def test_fp16_not_misstated_as_bf16(self):
        from autopilot.planner.scorer import _precision_rationale

        text = _precision_rationale("fp16")
        assert "FP16" in text


class TestDegenerateScorerPaths:
    """退化输入：幽灵池、零吞吐 profile、secondary 同分排序."""

    def test_resolve_profile_ghost_pool(self, profiles, cluster):
        """plan 引用不存在的 pool id 时返回 (None, None)."""
        from autopilot.planner.scorer import _resolve_profile

        plan = _make_plan(gpu_pool="ghost")
        gpu_pool, result = _resolve_profile(plan, ProfileLookup(profiles), cluster)
        assert gpu_pool is None
        assert result is None

    def test_ghost_pool_latency_and_headroom_defaults(self, workload):
        """pool/profile 缺失时延迟返回哨兵值、余量返回 0（防御分支）."""
        from autopilot.planner.scorer import (
            _compute_capacity_headroom,
            _estimate_latency,
        )

        assert _estimate_latency(_make_plan(), workload, None, None) == (
            999999.0,
            999999.0,
            0.0,
        )
        assert _compute_capacity_headroom(_make_plan(), workload, None, None) == 0.0

    def test_ghost_pool_cost_is_inf(self, cluster):
        """pool 缺失时成本返回 inf（无法计价）."""
        from autopilot.planner.scorer import _compute_cost

        assert _compute_cost(_make_plan(gpu_pool="ghost"), cluster) == float("inf")

    def test_ghost_pool_memory_headroom_guard(self, workload):
        """pool 缺失时显存余量防御分支返回 0（阈值极端时理论可达）."""
        from autopilot.planner.scorer import _compute_capacity_headroom

        # ghost pool 场景下 _resolve_profile 返回 (None, None)
        assert _compute_capacity_headroom(_make_plan(), workload, None, None) == 0.0

    def test_secondary_minimize_cost_rank(self, profiles, cluster, workload):
        """secondary=minimize_hourly_cost 时排序路径正常执行."""
        slo = SloConfig(
            objective=SloObjective(
                primary="minimize_hourly_cost", secondary="minimize_hourly_cost"
            ),
            constraints=SloConstraints(p95_ttft_ms=800, p95_itl_ms=45),
        )
        model = ModelSpec(
            name="qwen3-7b",
            architecture="decoder_only",
            parameter_count="7B",
            num_layers=28,
            hidden_size=3584,
            num_attention_heads=28,
            num_kv_heads=4,
            supported_precisions=["bf16"],
            max_model_len=8192,
        )
        backends = BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": ["bf16"],
                        "supported_kv_cache_dtypes": ["auto"],
                        "tp_values": [4],
                        "pp_values": [1],
                        "features": {"prefix_cache": True, "chunked_prefill": True},
                    }
                }
            }
        )
        cands = generate_candidates(
            model,
            cluster,
            backends,
            workload.model_copy(update={"peak_rps": 5.0}),
            MemoryEstimator(model),
            slo,
        )
        assert cands
        ranked = score_and_rank(
            cands,
            workload.model_copy(update={"peak_rps": 5.0}),
            slo,
            ProfileLookup(profiles),
            cluster,
        )
        assert ranked


class TestExtremeThresholdGuards:
    """极端但合法的阈值下的防御分支."""

    def test_ghost_pool_memory_headroom_zero_with_huge_slo(
        self, cluster, workload, unmatched_profiles
    ):
        """SLO 阈值极大时哨兵延迟可通过硬约束，pool 缺失的显存余量防御为 0."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=2_000_000.0,
                p95_itl_ms=2_000_000.0,
                minimum_capacity_headroom=0.0,
            ),
        )
        plan = _make_plan(gpu_pool="ghost")
        ranked = score_and_rank(
            [plan],
            workload,
            slo,
            ProfileLookup(unmatched_profiles),
            cluster,
        )
        # ghost pool 成本为 inf，仍会产出评分但显存余量走防御分支
        assert ranked
        assert ranked[0].estimated_memory_headroom == 0.0
        assert ranked[0].estimated_hourly_cost == float("inf")


class TestMaxNumSeqsRationale:
    """max_num_seqs 必须在产物里说明来源（按并发推导 vs 被显存收敛）."""

    @pytest.fixture
    def narrow_gpu_setup(self):
        """48GB 池 + 长上下文高并发：可行批量必然被显存从「并发×1.5」压下来."""
        model = ModelSpec(
            name="qwen3-32b",
            architecture="decoder_only",
            parameter_count="32B",
            num_layers=64,
            hidden_size=4096,
            num_attention_heads=32,
            num_kv_heads=8,
            supported_precisions=["bf16", "fp8"],
            max_model_len=32768,
        )
        cluster = ClusterSpec(
            gpu_pools=[
                GpuPool(
                    id="l40s",
                    gpu_type="L40S-48GB",
                    count=16,
                    memory_gb=48,
                    topology="pcie",
                    hourly_cost_per_gpu=1.0,
                )
            ]
        )
        backends = BackendsConfig.from_dict(
            {
                "backends": {
                    "sglang": {
                        "supported_precisions": ["bf16", "fp8"],
                        "supported_kv_cache_dtypes": ["auto", "fp8"],
                        "tp_values": [1, 2, 4],
                        "pp_values": [1],
                        "features": {"prefix_cache": True, "chunked_prefill": True},
                    }
                }
            }
        )
        profiles = ProfilesConfig(
            profiles=[
                RuntimeProfile(
                    gpu_type="L40S-48GB",
                    backend="sglang",
                    precision=precision,
                    tp=tp,
                    maximum_prefill_tokens_per_second=9000 * tp,
                    maximum_decode_tokens_per_second=1500 * (tp**0.8),
                    base_ttft_ms=260.0,
                    base_itl_ms=26.0,
                    runtime_memory_overhead_gb=6.0,
                )
                for precision in ("bf16", "fp8")
                for tp in (1, 2, 4)
            ]
        )
        workload = WorkloadSummary(
            input_tokens_p50=5200,
            input_tokens_p90=7000,
            input_tokens_p99=8000,
            output_tokens_p50=700,
            output_tokens_p90=900,
            output_tokens_p99=1000,
            avg_rps=3.0,
            peak_rps=5.0,
            burst_ratio=1.67,
            prefix_reuse_rate=0.5,
            total_requests=1000,
            requests_with_prefix=600,
            estimated_concurrency=48.2,
            is_prefill_heavy=True,
            is_latency_sensitive=True,
            has_time_pattern=False,
        )
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=3000.0,
                p95_itl_ms=60.0,
                minimum_capacity_headroom=0.15,
                maximum_gpu_count=16,
            ),
        )
        return model, cluster, backends, profiles, workload, slo

    def test_clamped_batch_is_explained(self, narrow_gpu_setup):
        """回归: 批量被显存从 72 收敛到实际值时，产物必须写明收敛原因.

        此前收敛只发生在候选生成期的 INFO 日志里，yaml/json/report 都不体现：
        运维看到远小于「并发 × 1.5」的批量，无法判断是按流量推导还是被显存压下来。
        """
        from autopilot.planner.candidate_generator import _decide_max_num_seqs
        from autopilot.reporter.plan_reporter import generate_plan_report

        model, cluster, backends, profiles, workload, slo = narrow_gpu_setup
        ranked = score_and_rank(
            generate_candidates(
                model=model,
                cluster=cluster,
                backends=backends,
                workload=workload,
                memory_estimator=MemoryEstimator(model),
                slo=slo,
                profile_lookup=ProfileLookup(profiles),
            ),
            workload,
            slo,
            ProfileLookup(profiles),
            cluster,
        )
        assert ranked
        decided = _decide_max_num_seqs(workload, 48)
        # 同分方案里既有被显存收敛的批量、也有未被收敛的：本用例只关心前者的文案，
        # 因此按「确实被收敛」挑，而不是假定推荐方案一定是被收敛的那个。
        clamped = [p for p in ranked if p.max_num_seqs < decided]
        assert clamped, "前提：确实有被显存收敛的候选"
        plan = clamped[0]
        reason = plan.rationale["max_num_seqs"]
        assert "受显存约束" in reason
        assert str(decided) in reason
        assert str(plan.max_num_seqs) in reason

        report = generate_plan_report(
            PlanResult(
                recommended=plan,
                alternatives=ranked[1:3],
                workload_summary=workload.model_dump(),
                memory_details={},
            ),
            workload,
            slo,
            model,
            backends,
        )
        assert "Why this max_num_seqs" in report
        assert "受显存约束" in report

    def test_unclamped_batch_cites_concurrency(self, narrow_gpu_setup):
        """未触发收敛时说明按并发推导，且不得出现「受显存约束」这类误述."""
        from autopilot.planner.scorer import _generate_rationale

        _model, cluster, _backends, _profiles, workload, _slo = narrow_gpu_setup
        # 低并发：原定批量取下限 16，与计划值一致，不会触发显存收敛
        low_load = workload.model_copy(update={"estimated_concurrency": 1.1})
        plan = _make_plan(gpu_pool="l40s", max_num_seqs=16)
        reason = _generate_rationale(plan, low_load, cluster)["max_num_seqs"]
        assert "受显存约束" not in reason
        assert str(plan.max_num_seqs) in reason

    def test_low_concurrency_batch_cites_floor_not_tier_cap(self, narrow_gpu_setup):
        """回归: 低并发时批量来自下限，旧文案却写成「并发×1.5」且「受档位上限约束」.

        预估并发 1.1 → 1.1×1.5=1.65 → int=1 → 抬到下限 16；48GB 档位上限是 128，
        根本没有约束到 16。旧文案两句话都不成立，运维会误以为批量是按流量推导的。
        """
        from autopilot.planner.scorer import _generate_rationale

        _model, cluster, _backends, _profiles, workload, _slo = narrow_gpu_setup
        low_load = workload.model_copy(update={"estimated_concurrency": 1.1})
        plan = _make_plan(gpu_pool="l40s", max_num_seqs=16)
        reason = _generate_rationale(plan, low_load, cluster)["max_num_seqs"]
        assert "推导的批量不足下限 16" in reason
        assert "故取下限 16" in reason
        # 未生效的约束不得被写成生效
        assert "批量余量" not in reason
        assert "档位上限" not in reason

    def test_tier_cap_batch_cites_tier_cap(self, narrow_gpu_setup):
        """高并发撞上档位上限时，理由必须点名档位上限而不是「按并发取」."""
        from autopilot.planner.scorer import _generate_rationale

        _model, cluster, _backends, _profiles, workload, _slo = narrow_gpu_setup
        # 200 × 1.5 = 300 > 48GB 档位上限 128
        high_load = workload.model_copy(update={"estimated_concurrency": 200.0})
        plan = _make_plan(gpu_pool="l40s", max_num_seqs=128)
        reason = _generate_rationale(plan, high_load, cluster)["max_num_seqs"]
        assert "超过 48GB 单卡显存档位上限 128" in reason
        assert "取档位上限 128" in reason
    def test_mid_concurrency_batch_notes_tier_cap_not_binding(self, narrow_gpu_setup):
        """并发推导值未触顶时，说明它按流量取且未触及档位上限."""
        from autopilot.planner.scorer import _generate_rationale

        _model, cluster, _backends, _profiles, workload, _slo = narrow_gpu_setup
        # 50 × 1.5 = 75，介于下限 16 与 48GB 档位上限 128 之间
        mid_load = workload.model_copy(update={"estimated_concurrency": 50.0})
        plan = _make_plan(gpu_pool="l40s", max_num_seqs=75)
        reason = _generate_rationale(plan, mid_load, cluster)["max_num_seqs"]
        assert "批量余量取 75" in reason
        assert "未触及 48GB 单卡显存档位上限 128" in reason


class TestTpRationale:
    """TP 理由必须与实际切分行为一致."""

    def test_tp_one_does_not_claim_sharding(self, cluster, workload):
        """回归: TP=1 时旧文案写「切分到 1 张 GPU，减少单卡显存压力」自相矛盾.

        TP=1 不做任何切分，整模型权重都压在单卡上——显存压力没有被缓解，
        真正的理由是「单卡放得下、省掉跨卡通信」。运维按旧文案会误以为
        调小 TP 能降低单卡显存占用。
        """
        from autopilot.planner.scorer import _generate_rationale

        plan = _make_plan(tensor_parallel=1)
        reason = _generate_rationale(plan, workload, cluster)["tp"]
        assert "减少单卡显存压力" not in reason
        assert "无需跨卡切分" in reason

    def test_larger_tp_keeps_sharding_reason(self, cluster, workload):
        """TP>1 时仍应说清楚「切分到 N 张 GPU，降低单卡显存」，并带上 NVLink 说明."""
        from autopilot.planner.scorer import _generate_rationale

        plan = _make_plan(tensor_parallel=4)
        reason = _generate_rationale(plan, workload, cluster)["tp"]
        assert "切分到 4 张 GPU" in reason
        assert "减少单卡显存压力" in reason
        assert "NVLink" in reason


class TestBatchLimitAwareLatency:
    """延迟估算必须把 max_num_seqs 当成每副本批次上限.

    候选生成阶段已把 max_num_seqs 当每副本容量估算副本数，延迟估算却只按
    「并发 / 副本数」摊平并发，于是一份「每副本并发 30 > 批次上限 24」的方案
    会被估成和「批次上限 64」一样快，甚至宣称 TTFT 仍在 SLO 内。
    """

    def _estimate(self, profiles, cluster, workload, **overrides):
        from autopilot.planner.scorer import _estimate_latency, _resolve_profile

        plan = _make_plan(**overrides)
        gp, pr = _resolve_profile(plan, ProfileLookup(profiles=profiles), cluster)
        return _estimate_latency(plan, workload, gp, pr)

    def test_cap_not_binding_matches_unbounded(self, profiles, cluster, workload):
        """验证: 批次上限高于每副本并发时，估算与「无上限」完全一致."""
        busy = workload.model_copy(update={"estimated_concurrency": 60.0})
        capped = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=30)
        loose = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=64)
        assert capped[0] == pytest.approx(loose[0])
        assert capped[1] == pytest.approx(loose[1])

    def test_cap_binding_adds_queue_waves_to_ttft(self, profiles, cluster, workload):
        """验证: 每副本并发 30 超批次上限 24 → 排队 2 轮，TTFT 明显变大."""
        busy = workload.model_copy(update={"estimated_concurrency": 60.0})
        loose = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=64)
        tight = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=24)
        # 批内并发被压到 24（负载因子 3.0 → 2.4），再乘 2 轮排队
        assert tight[0] == pytest.approx(loose[0] * (2.4 / 3.0) * 2)
        # 上限压到 8：批内饱和在下限（1.0），排队 4 轮
        floor = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=8)
        assert floor[0] == pytest.approx(loose[0] * (1.0 / 3.0) * 4)

    def test_itl_saturates_at_batch_cap(self, profiles, cluster, workload):
        """验证: 批内并发饱和在上限，ITL 不再随每副本并发无限外推."""
        busy = workload.model_copy(update={"estimated_concurrency": 60.0})
        loose = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=64)
        tight = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=24)
        assert tight[1] == pytest.approx(loose[1] * (2.4 / 3.0))
        assert tight[1] < loose[1]

    def test_over_cap_plan_not_reported_within_tight_ttft(
        self, profiles, cluster, workload
    ):
        """验证: 每副本并发超上限的计划不会被当成满足严格 TTFT SLO（回归旧缺陷）."""
        from autopilot.planner.scorer import _estimate_latency, _resolve_profile

        busy = workload.model_copy(update={"estimated_concurrency": 60.0})
        loose = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=64)
        # 门槛取「批次上限不生效时」的 TTFT：上限不紧的方案应落在门槛内
        threshold = loose[0] * 1.05
        expected_within = {64: True, 30: True, 24: False}
        for seqs, within in expected_within.items():
            plan = _make_plan(replicas=2, max_num_seqs=seqs)
            gp, pr = _resolve_profile(plan, ProfileLookup(profiles=profiles), cluster)
            ttft, _, _ = _estimate_latency(plan, busy, gp, pr)
            assert (ttft <= threshold) is within


class TestLatencyDrivenReplicas:
    """延迟超 SLO 时应先加副本，而不是把整条组合淘汰.

    副本数在候选生成阶段按 ``minimum_capacity_headroom`` 反推（吞吐口径），
    延迟只是评分阶段的事后过滤。于是 SLO 由 TTFT 绑定时，旧实现会：
    池里还有卡、加一个副本就能满足 SLO，却直接报「无法生成任何可行部署方案」。
    """

    @staticmethod
    def _busy_workload(workload, concurrency: float):
        """每副本并发 64/副本数，配 max_num_seqs=8 → 排队轮次随副本数下降."""
        return workload.model_copy(
            update={"estimated_concurrency": concurrency, "peak_concurrency": concurrency}
        )

    @staticmethod
    def _wide_cluster(cluster, count: int):
        pool = cluster.gpu_pools[0].model_copy(update={"count": count})
        return cluster.model_copy(update={"gpu_pools": [pool]})

    def _run(self, profiles, cluster, workload_summary, slo):
        return score_and_rank(
            [_make_plan(replicas=1, max_num_seqs=8)],
            workload_summary,
            slo,
            ProfileLookup(profiles=profiles),
            cluster,
        )

    def _slo(self, **constraints) -> SloConfig:
        return SloConfig(
            objective=SloObjective(
                primary="minimize_hourly_cost", secondary="maximize_goodput"
            ),
            constraints=SloConstraints(**constraints),
        )

    def test_replicas_raised_until_ttft_fits(self, profiles, cluster, workload):
        """64 并发 / 批次上限 8：1 副本排队 8 轮超 SLO，加副本后应在池内可行."""
        busy = self._busy_workload(workload, 64.0)
        slo = self._slo(p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16)
        ranked = self._run(profiles, self._wide_cluster(cluster, 16), busy, slo)

        assert len(ranked) == 1
        plan = ranked[0]
        assert plan.replicas > 1
        assert plan.estimated_p95_ttft_ms <= slo.constraints.p95_ttft_ms
        # 只加到刚好够用：再少一个副本就超 SLO
        tighter = plan.model_copy(update={"replicas": plan.replicas - 1})
        from autopilot.planner.scorer import _estimate_latency, _resolve_profile

        gp, pr = _resolve_profile(tighter, ProfileLookup(profiles=profiles), cluster)
        ttft, _, _ = _estimate_latency(tighter, busy, gp, pr)
        assert ttft > slo.constraints.p95_ttft_ms

    def test_upscaled_plan_counted_in_cost(self, profiles, cluster, workload):
        """加副本后的成本必须按实际副本数计（不能仍按 1 副本报成本）."""
        busy = self._busy_workload(workload, 64.0)
        slo = self._slo(p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16)
        plan = self._run(profiles, self._wide_cluster(cluster, 16), busy, slo)[0]
        gpus = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
        assert plan.estimated_hourly_cost == pytest.approx(gpus * 3.5)

    def test_upscale_is_explained_in_rationale(self, profiles, cluster, workload):
        """产物里必须写明副本数是被延迟 SLO 顶上来的，否则读者以为它按容量推导."""
        busy = self._busy_workload(workload, 64.0)
        slo = self._slo(p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16)
        plan = self._run(profiles, self._wide_cluster(cluster, 16), busy, slo)[0]
        assert "副本数从按容量余量推导的 1 个提到" in plan.rationale["replicas"]

    def test_upscale_rationale_keeps_fractional_ms_precision(
        self, profiles, cluster, workload
    ):
        """回归: 延迟 SLO 顶高副本数的理由行曾用 :.0f，把 SLO 与估算值都取整.

        显式声明 SLO=799.6ms / 44.7ms 时，旧理由行会写成「SLO 上限 800ms / 45ms」，
        与用户配置不符、让人以为阈值就是整数；estimated_p95_ttft/itl 同为连续估算
        值，一并改用 format_number，保留的小数与该计划其他产物一致。
        """
        from autopilot.formatting import format_number

        busy = self._busy_workload(workload, 64.0)
        slo = self._slo(p95_ttft_ms=799.6, p95_itl_ms=44.7, maximum_gpu_count=16)
        plan = self._run(profiles, self._wide_cluster(cluster, 16), busy, slo)[0]
        rationale = plan.rationale["replicas"]
        assert f"P95 TTFT 压到 {format_number(plan.estimated_p95_ttft_ms)}ms" in rationale
        assert f"ITL 压到 {format_number(plan.estimated_p95_itl_ms)}ms" in rationale
        assert "SLO 上限 799.6ms / 44.7ms" in rationale
        # 对照：取整后的 SLO 上限不出现（否则无法判断离线上限多远）
        assert "SLO 上限 800ms / 45ms" not in rationale

    def test_no_upscale_beyond_pool(self, profiles, cluster, workload):
        """池里没有余量时不能凭空加副本：8 卡池 / TP=4 最多 2 副本，超 SLO 仍淘汰."""
        from autopilot.planner.diagnostics import CandidateDiagnostics

        busy = self._busy_workload(workload, 64.0)
        slo = self._slo(p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16)
        diagnostics = CandidateDiagnostics()
        ranked = score_and_rank(
            [_make_plan(replicas=1, max_num_seqs=8)],
            busy,
            slo,
            ProfileLookup(profiles=profiles),
            cluster,
            diagnostics,
        )

        # 2 副本 × 32 并发 / 上限 8 = 4 轮排队，仍超 800ms
        assert ranked == []
        assert diagnostics.rejected_ttft == 1

    def test_no_upscale_beyond_gpu_budget(self, profiles, cluster, workload):
        """额度（maximum_gpu_count）比池更紧时以额度为上限."""
        from autopilot.planner.diagnostics import CandidateDiagnostics

        busy = self._busy_workload(workload, 64.0)
        slo = self._slo(p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=4)
        diagnostics = CandidateDiagnostics()
        ranked = score_and_rank(
            [_make_plan(replicas=1, max_num_seqs=8)],
            busy,
            slo,
            ProfileLookup(profiles=profiles),
            self._wide_cluster(cluster, 16),
            diagnostics,
        )

        # 额度只够 1 副本（TP=4），无法靠加副本改善延迟
        assert ranked == []
        assert diagnostics.rejected_ttft == 1


def test_itl_slo_boundary_float_edge_not_rejected(cluster, workload):
    """回归: ITL 估算恰等于 SLO 时，浮点噪声不得把唯一候选误淘汰.

    profile base_itl_ms=24、PCIe 通信惩罚 1.35，数学上 ITL=32.4ms；浮点连乘
    得到 32.400000000000006，旧实现用严格 ``>`` 判为超 SLO，候选全部淘汰后
    工具报「无法生成任何可行部署方案」。
    """
    from autopilot.planner.diagnostics import CandidateDiagnostics

    custom_profiles = ProfilesConfig(
        profiles=[
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="bf16",
                tp=4,
                maximum_prefill_tokens_per_second=24000,
                maximum_decode_tokens_per_second=3600,
                base_ttft_ms=150,
                base_itl_ms=24,
            )
        ]
    )
    pcie_cluster = ClusterSpec(
        gpu_pools=[
            GpuPool(
                id="h800",
                gpu_type="H800-80GB",
                count=8,
                memory_gb=80,
                topology="pcie",
                hourly_cost_per_gpu=3.5,
            )
        ]
    )
    steady = workload.model_copy(
        update={"peak_rps": 5.0, "avg_rps": 5.0, "burst_ratio": 1.0}
    )
    lookup = ProfileLookup(profiles=custom_profiles)
    plan = _make_plan(replicas=1, max_num_seqs=64)

    at_boundary = SloConfig(
        objective=SloObjective(primary="minimize_hourly_cost"),
        constraints=SloConstraints(
            p95_ttft_ms=400, p95_itl_ms=32.4, minimum_capacity_headroom=0.0
        ),
    )
    diagnostics = CandidateDiagnostics()
    ranked = score_and_rank(
        [plan], steady, at_boundary, lookup, pcie_cluster, diagnostics
    )
    assert len(ranked) == 1
    assert ranked[0].estimated_p95_itl_ms == pytest.approx(32.4)
    assert diagnostics.rejected_itl == 0

    # 对照：阈值略低于 32.4（远超浮点误差）时必须淘汰
    strict = SloConfig(
        objective=SloObjective(primary="minimize_hourly_cost"),
        constraints=SloConstraints(
            p95_ttft_ms=400, p95_itl_ms=32.39, minimum_capacity_headroom=0.0
        ),
    )
    diagnostics = CandidateDiagnostics()
    assert score_and_rank([plan], steady, strict, lookup, pcie_cluster, diagnostics) == []
    assert diagnostics.rejected_itl == 1


def test_capacity_headroom_boundary_float_edge_not_rejected(cluster, workload):
    """回归: 容量余量恰等于下限时，浮点误差不得误淘汰候选.

    decode 能力 1 token/s、需求 0.8 token/s，理论余量恰为 0.20；浮点算出
    0.19999999999999996，旧实现严格 ``<`` 判为不达标。
    """
    from autopilot.planner.diagnostics import CandidateDiagnostics

    custom_profiles = ProfilesConfig(
        profiles=[
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="bf16",
                tp=4,
                maximum_prefill_tokens_per_second=24000,
                maximum_decode_tokens_per_second=1,
                base_ttft_ms=150,
                base_itl_ms=18,
            )
        ]
    )
    tiny_decode = workload.model_copy(
        update={
            "peak_rps": 0.8,
            "avg_rps": 0.8,
            "burst_ratio": 1.0,
            "output_tokens_p50": 1,
        }
    )
    lookup = ProfileLookup(profiles=custom_profiles)
    plan = _make_plan(replicas=1, max_num_seqs=64)

    at_boundary = SloConfig(
        objective=SloObjective(primary="minimize_hourly_cost"),
        constraints=SloConstraints(
            p95_ttft_ms=1000, p95_itl_ms=100, minimum_capacity_headroom=0.2
        ),
    )
    diagnostics = CandidateDiagnostics()
    ranked = score_and_rank(
        [plan], tiny_decode, at_boundary, lookup, cluster, diagnostics
    )
    assert len(ranked) == 1
    assert ranked[0].estimated_capacity_headroom == pytest.approx(0.2)
    assert diagnostics.rejected_capacity == 0

    # 对照：下限略高（远超浮点误差）时必须淘汰
    strict = SloConfig(
        objective=SloObjective(primary="minimize_hourly_cost"),
        constraints=SloConstraints(
            p95_ttft_ms=1000, p95_itl_ms=100, minimum_capacity_headroom=0.2001
        ),
    )
    diagnostics = CandidateDiagnostics()
    assert score_and_rank([plan], tiny_decode, strict, lookup, cluster, diagnostics) == []
    assert diagnostics.rejected_capacity == 1


def test_queue_waves_integer_boundary_float_edge(cluster, profiles, workload):
    """回归: 每副本并发恰为批次上限整数倍时，浮点误差不得多算排队轮次.

    峰值并发由 Little's Law 连乘得到，可能为 16.000000000000004；除以
    max_num_seqs=16 得 1.0000000000000002，旧实现 ceil 成 2 轮，TTFT 从
    440ms 翻倍到 880ms，把满足 500ms SLO 的唯一候选误淘汰。
    """
    from autopilot.planner.diagnostics import CandidateDiagnostics

    boundary = workload.model_copy(
        update={
            "peak_rps": 5.0,
            "avg_rps": 5.0,
            "burst_ratio": 1.0,
            "estimated_concurrency": 10.0,
            "peak_concurrency": 16.000000000000004,
        }
    )
    lookup = ProfileLookup(profiles=profiles)
    plan = _make_plan(replicas=1, max_num_seqs=16)
    # 池只有 4 卡（TP=4 已占满），无法靠加副本把 2 轮排队压回 SLO
    single_replica_cluster = ClusterSpec(
        gpu_pools=[cluster.gpu_pools[0].model_copy(update={"count": 4})]
    )
    slo = SloConfig(
        objective=SloObjective(primary="minimize_hourly_cost"),
        constraints=SloConstraints(
            p95_ttft_ms=500, p95_itl_ms=1000, minimum_capacity_headroom=0.0
        ),
    )
    diagnostics = CandidateDiagnostics()
    ranked = score_and_rank(
        [plan], boundary, slo, lookup, single_replica_cluster, diagnostics
    )
    assert len(ranked) == 1
    assert ranked[0].estimated_p95_ttft_ms == pytest.approx(440.0)
    assert diagnostics.rejected_ttft == 0

    # 对照：并发真正超过批次上限（16.5 → 2 轮），TTFT 翻倍必须淘汰
    over = boundary.model_copy(update={"peak_concurrency": 16.5})
    diagnostics = CandidateDiagnostics()
    assert (
        score_and_rank(
            [plan], over, slo, lookup, single_replica_cluster, diagnostics
        )
        == []
    )
    assert diagnostics.rejected_ttft == 1
