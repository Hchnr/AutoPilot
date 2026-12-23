"""Plan scorer tests."""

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
    """Scorer test suite."""

    def test_ttft_uses_prefill_throughput(self, profiles, cluster, workload):
        """Verify: TTFT grows with input length and is consistent with prefill throughput."""
        from autopilot.planner.scorer import _estimate_latency, _resolve_profile

        profile_lookup = ProfileLookup(profiles=profiles)
        plan = _make_plan(replicas=1)
        gp, pr = _resolve_profile(plan, profile_lookup, cluster)

        short = workload.model_copy(update={"input_tokens_p90": 1000})
        long = workload.model_copy(update={"input_tokens_p90": 4000})
        ttft_short, _, _ = _estimate_latency(plan, short, gp, pr)
        ttft_long, _, _ = _estimate_latency(plan, long, gp, pr)

        # Longer input means larger TTFT
        assert ttft_long > ttft_short
        # The delta should be roughly (4000-1000)/prefill_throughput*1000
        prefill_tps = pr.profile.maximum_prefill_tokens_per_second
        expected_delta = (4000 - 1000) / prefill_tps * 1000.0
        assert abs((ttft_long - ttft_short) - expected_delta) < 1.0

    def test_latency_uses_peak_not_average_concurrency(
        self, profiles, cluster, workload
    ):
        """Regression: latency/SLO judgments use peak concurrency, not average concurrency.

        Under bursty traffic with average concurrency 6 and peak concurrency
        60: with a per-replica batch limit of 16, the peak needs 4 queueing
        rounds and an in-batch load factor of 1.6, so TTFT should be several
        times the average-basis estimate. Previously estimated_concurrency was
        used, letting plans that "would inevitably exceed the SLO at peak" be
        recommended as "within SLO"; capacity headroom in the same report is
        already computed from peak_rps, so both bases must share one source.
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
        """Control: legacy artifacts / hand-built fixtures without peak concurrency fall back to average concurrency, not 0."""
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
        """Verify: capacity headroom is constrained by the prefill bottleneck (headroom drops with heavy input)."""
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
        """Verify: plans violating the SLO are eliminated."""
        strict_slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=100, p95_itl_ms=10),  # extremely strict
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        candidates = [_make_plan(replicas=1)]
        ranked = score_and_rank(
            candidates, workload, strict_slo, profile_lookup, cluster
        )
        # extremely strict SLO -> the plan should be eliminated
        assert ranked == []

    def test_rejection_reasons_are_counted(self, profiles, cluster, workload):
        """Regression: when all candidates are eliminated, the text must say which constraint got stuck: TTFT / ITL / capacity headroom.

        Previously it only raised "cannot generate any feasible deployment
        plan, please check the constraints", leaving operations unable to tell
        whether to relax latency thresholds, add replicas, or change pools.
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
        assert "TTFT over the SLO" in diagnostics.describe()

    def test_capacity_rejection_counted_separately(self, profiles, cluster, workload):
        """Verify: when TTFT passes but capacity headroom is insufficient, it counts into rejected_capacity rather than TTFT."""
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
        assert "capacity headroom below the floor" in diagnostics.describe()

    def test_cost_ranking(self, profiles, cluster, workload):
        """Verify: under minimize_cost, cheaper plans rank first."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=2000, p95_itl_ms=100),  # lenient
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
        """Verify: candidates get scored."""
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
        """Verify: plans carry a decision rationale."""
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
        """Verify: plans violating the SLO are filtered out."""
        # extremely strict SLO: TTFT 50ms, ITL 5ms — nearly impossible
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
        # under a strict SLO, most or all plans should be filtered
        assert len(ranked) < len(candidates)

    def test_communication_penalty_affects_scoring(self, profiles, workload):
        """Regression: docs/plan.md's evaluation coverage table declares that "the impact of GPU
        topology on parallel plans" is verified by test_scorer.py — this test fulfills that
        declaration: the same plan under a PCIe topology should get a worse (or at least
        different) latency estimate and score than under NVLink, making the communication
        penalty observable on the scoring path rather than existing only as profile field
        validation.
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

        # The PCIe communication penalty worsens the latency estimate (penalty > 1, strictly greater)
        assert ttft_pcie > ttft_nv
        assert itl_pcie > itl_nv
        # The ranking differs accordingly: when both sides pass hard constraints the scores differ; the pcie side may also be eliminated outright
        rank_nv = score_and_rank([plan.model_copy(deep=True)], workload, slo, ProfileLookup(profiles=profiles), nvlink_cluster)
        rank_pcie = score_and_rank([plan.model_copy(deep=True)], workload, slo, ProfileLookup(profiles=profiles), pcie_cluster)
        if rank_nv and rank_pcie:
            assert rank_nv[0].score != rank_pcie[0].score

    def test_low_confidence_still_pruned_by_slo(self, profiles, cluster, workload):
        """Verify: low-confidence (scaled=0.5) plans must also be subject to the SLO hard constraint (no exemption)."""
        # profile only has H800-80GB; the cluster uses unknown GPU type A100-40GB -> cross-GPU scaling conf=0.5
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
        # even with low confidence, exceeding the SLO must be eliminated
        assert ranked == []

    def test_goodput_ranking_differs_from_cost(self, profiles, cluster):
        """Verify: ranking can differ between maximize_goodput and minimize_cost."""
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

        # Note: score_and_rank writes plan.score in place; the two calls must use independent instances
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

        # minimize_cost should prefer 1 replica (cheaper)
        assert ranked_cost[0].estimated_hourly_cost <= ranked_cost[1].estimated_hourly_cost

        # goodput lowers the cost weight, so the 1/2-replica score gap should be smaller than under cost
        cost_gap = ranked_cost[0].score - ranked_cost[1].score
        goodput_gap = ranked_goodput[0].score - ranked_goodput[1].score
        assert goodput_gap < cost_gap

    def test_dedup_equivalent_kv_dtype(self, profiles, cluster, workload):
        """Verify: candidates differing only in kv_cache_dtype but actually equivalent are deduplicated (the highest-scoring one is kept)."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=3000, p95_itl_ms=200, minimum_capacity_headroom=0.0
            ),
        )
        profile_lookup = ProfileLookup(profiles=profiles)
        # under bf16 weights, auto and fp8 KV dtypes actually differ; but under fp8 weights auto≡fp8
        candidates = [
            _make_plan(precision="fp8", kv_cache_dtype="auto", replicas=4),
            _make_plan(precision="fp8", kv_cache_dtype="fp8", replicas=4),
            _make_plan(precision="bf16", kv_cache_dtype="auto", replicas=4),
            _make_plan(precision="bf16", kv_cache_dtype="fp8", replicas=4),
        ]
        ranked = score_and_rank(candidates, workload, slo, profile_lookup, cluster)
        # fp8: auto≡fp8 merges to 1; bf16: auto≠fp8 keeps 2 -> 3 in total
        assert len(ranked) == 3
        precisions_kv = {(p.precision, p.kv_cache_dtype) for p in ranked}
        assert ("fp8", "auto") in precisions_kv or ("fp8", "fp8") in precisions_kv
        # the two bf16 KV dtypes behave differently; both should be kept
        assert ("bf16", "auto") in precisions_kv
        assert ("bf16", "fp8") in precisions_kv

    def test_memory_headroom_computed(self, profiles, cluster, workload):
        """Verify: memory headroom drops as peak memory rises and is written into the plan."""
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
    """The report must explain "why a larger TP was not chosen" (explainability requirement from the task spec)."""

    def test_larger_tp_explained_when_exists(self, profiles, cluster, workload):
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4, estimated_hourly_cost=14.0)
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8, estimated_hourly_cost=28.0)
        larger.estimated_p95_ttft_ms = 234.0
        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "A larger TP was not chosen" in note
        assert "TP=8" in note
        assert "about 2.0x" in note
        assert "inf" not in note

    def test_zero_cost_pool_omits_ratio(self, profiles, cluster, workload):
        """Regression: when the recommended plan's cost is 0 (free pool), an invalid ratio like "inf x" must not be printed."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4, estimated_hourly_cost=0.0)
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8, estimated_hourly_cost=0.0)
        larger.estimated_p95_ttft_ms = 234.0
        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "A larger TP was not chosen" in note
        assert "inf" not in note
        assert "x the recommendation" not in note
        assert "P95 TTFT improves by only about 51ms" in note
        # without a cost basis, the cost verdict "poor value for money" must not be printed
        assert "poor value for money" not in note
        assert "lower composite score" in note

    def test_tradeoff_headroom_and_tp_reason_keep_precision(self):
        """Regression: ``:.0%`` in the plan rationale printed different capacity headrooms as the same integer percentage."""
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
        assert "capacity headroom 25.04% vs 24.6%" in note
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
        """Regression: when the larger-TP plan is merely cheaper (fewer replicas), it must not be called "poor value for money".

        Observed: TP=2/7 replicas (21.0/h) was recommended and TP=4/2 replicas
        (12.0/h) ranked second: the old text said "its cost is about 0.6x the
        recommendation, P95 TTFT shows no improvement, poor value for money" —
        a plan 40% cheaper than the recommendation was labeled "poor value for
        money", while the entire cost difference came from the replica count.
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
        assert "poor value for money" not in note
        # must name the replica-count difference and state that the cost difference is not attributable to the TP itself
        assert "2 replicas vs recommended 7" in note
        assert "does not reflect the TP's own cost" in note
        assert "21.0" in note and "12.0" in note
        assert "capacity headroom 12% vs 45%" in note

    def test_same_replicas_alt_attributes_cost_to_tp(self):
        """Verify: with a same-replica-count comparison, the cost multiplier really reflects only the TP."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=2, replicas=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 900.0
        # a larger-TP plan with a different replica count (must not be picked as the TP cost comparison)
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
        assert "2.0x" in note
        assert "poor value for money" in note

    def test_same_replicas_cost_ratio_above_one_keeps_precision(self):
        """Regression: with a cost 4% higher, ``:.1f`` printed "1.0x" while asserting "poor value for money"."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4, replicas=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8, replicas=4)
        larger.estimated_hourly_cost = 14.56
        larger.estimated_p95_ttft_ms = 285.0

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "1.04x" in note
        assert "1.0x" not in note
        assert "poor value for money" in note

    def test_same_replicas_cost_float_noise_not_called_poor_value(self):
        """Control: float noise at equal cost must not turn the verdict from composite score into poor value for money."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4, replicas=4)
        recommended.estimated_hourly_cost = 10.0
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8, replicas=4)
        larger.estimated_hourly_cost = 10.0 + 1e-13
        larger.estimated_p95_ttft_ms = 285.0

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "1.0x" in note
        assert "lower composite score" in note
        assert "poor value for money" not in note

    def test_cheaper_same_replicas_alt_not_called_poor_value(self):
        """Verify: same replica count with unchanged total GPUs (smaller PP) also must not assert "poor value for money"."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4, pipeline_parallel=2, replicas=1)
        recommended.estimated_hourly_cost = 28.0
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8, pipeline_parallel=1, replicas=1)
        larger.estimated_hourly_cost = 28.0
        larger.estimated_p95_ttft_ms = 285.0

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "1.0x" in note
        assert "poor value for money" not in note
        assert "lower composite score" in note

    def test_larger_tp_worse_latency_is_stated_as_regression(self):
        """Regression: when the larger TP's P95 TTFT is actually worse, the rationale must say "worse", not "no improvement".

        Observed: scenario_2 (long generation) recommended TP=4 (158.39ms);
        TP=8 in the same pool with the same replica count estimated 171.92ms at
        2.0x the cost: the old text said "P95 TTFT shows no improvement, poor
        value for money", making readers think the two were equal; in fact the
        cost doubled and latency regressed 14ms — the opposite direction of the
        two estimates in the artifact.
        """
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 158.39
        larger = _make_plan(tensor_parallel=8)
        larger.estimated_hourly_cost = 28.0
        larger.estimated_p95_ttft_ms = 171.92

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "P95 TTFT is actually worse by about 14ms" in note
        assert "158.39ms → 171.92ms" in note
        # a "no change" phrasing would hide the regression direction
        assert "no improvement" not in note
        # costlier and slower: the value-for-money verdict still holds
        assert "2.0x" in note
        assert "poor value for money" in note

    def test_larger_tp_worse_latency_pair_not_rounded_equal(self):
        """Regression: the pair inside the "actually worse" parentheses printed different values as the same number under :.0f.

        Recommendation 800.6ms, larger TP 801.4ms, a 0.8ms difference (noted as
        "worse by about 1ms"); the old text wrote "(801ms → 801ms)" — the two
        ends equal yet claimed to be worse, leaving readers unable to see where
        the regression happened.
        """
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 800.6
        larger = _make_plan(tensor_parallel=8)
        larger.estimated_hourly_cost = 28.0
        larger.estimated_p95_ttft_ms = 801.4

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "P95 TTFT is actually worse by about 1ms (800.6ms → 801.4ms)" in note
        assert "(801ms → 801ms)" not in note

    def test_larger_tp_sub_ms_delta_not_rounded_to_zero_gain(self):
        """Regression: when the difference is under 1ms, write "no improvement", not "improves by only about 0ms"."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 285.0
        larger = _make_plan(tensor_parallel=8)
        larger.estimated_hourly_cost = 28.0
        larger.estimated_p95_ttft_ms = 284.6

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "shows no improvement" in note
        assert "improves by only about 0ms" not in note
        assert "worse" not in note

    def test_larger_tp_improvement_still_reported_with_magnitude(self):
        """Control: when the larger TP is genuinely better, still report the magnitude instead of misjudging it as a regression."""
        from autopilot.planner.scorer import _explain_larger_tp

        recommended = _make_plan(tensor_parallel=4)
        recommended.estimated_hourly_cost = 14.0
        recommended.estimated_p95_ttft_ms = 285.12
        larger = _make_plan(tensor_parallel=8)
        larger.estimated_hourly_cost = 28.0
        larger.estimated_p95_ttft_ms = 233.56

        note = _explain_larger_tp(recommended, [recommended, larger])
        assert "P95 TTFT improves by only about 52ms" in note
        assert "worse" not in note
        assert "no improvement" not in note

    def test_rationale_includes_larger_tp_note_in_ranking(self, cluster):
        """End-to-end: score_and_rank appends the larger-TP explanation to the recommended plan."""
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
        assert "A larger TP was not chosen" in ranked[0].rationale["tp"]
        assert "TP=8" in ranked[0].rationale["tp"]


class TestPrefixCacheRationale:
    """When Prefix Cache is disabled, the rationale should point at the real bottleneck (coverage or reuse)."""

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
        """Regression: coverage 29.96% / reuse 19.96% were printed as 30% / 20% (requiring >30% / >20%)."""
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        workload = self._workload(
            total_requests=10000,
            requests_with_prefix=2996,
            prefix_reuse_rate=0.1996,
        )
        reason = _disabled_prefix_cache_reason(workload)
        assert "prefix coverage only 29.96% (needs >30%)" in reason
        assert "reuse rate only 19.96% (needs >30%)" in reason
        assert "prefix coverage only 30%" not in reason

    def test_reuse_float_noise_at_threshold_attributed_to_reuse(self):
        """Regression: reuse rate 1 - 7/10 = 0.30000000000000004 was treated as passing and the disable rationale blamed the backend instead; it should display as the not-exceeding-30% boundary "reuse rate only 30% (needs >30%)".
        """
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        reason = _disabled_prefix_cache_reason(
            self._workload(
                total_requests=20,
                requests_with_prefix=10,
                prefix_reuse_rate=1.0 - 7 / 10,
            )
        )
        assert "reuse rate only 30% (needs >30%)" in reason
        assert "coverage" not in reason
        assert "backend" not in reason

    def test_low_reuse_only_keeps_precision_below_threshold(self):
        """Regression: with coverage passing but reuse at 29.996%, the text printed "reuse rate only 30% (needs >30%)".

        When only the reuse rate misses the bar, an independent branch is
        taken; reference was not passed before, so a result identical to the
        30% threshold being compared was still called "only", leaving readers
        unable to see why Prefix Cache was disabled. A boundary value exactly
        equal to 30% keeps the concise "30%" display (still failing >30%).
        """
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        workload = self._workload(
            total_requests=1000,
            requests_with_prefix=800,
            prefix_reuse_rate=0.29996,
        )
        reason = _disabled_prefix_cache_reason(workload)
        assert "reuse rate only 29.996% (needs >30%)" in reason
        assert "coverage" not in reason

        boundary = _disabled_prefix_cache_reason(
            self._workload(
                total_requests=1000,
                requests_with_prefix=800,
                prefix_reuse_rate=0.3,
            )
        )
        assert "reuse rate only 30% (needs >30%)" in boundary

    def test_both_low_keeps_reuse_precision_below_threshold(self):
        """Regression: when coverage and reuse both miss the bar, reuse 29.996% was printed as 30%.

        Coverage 29.996% already kept its precision (fixed in the previous
        round), but reuse in the same sentence still lost precision, producing
        the self-contradictory "29.99% (needs >30%), reuse rate only 30%
        (needs >30%)".
        """
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        workload = self._workload(
            total_requests=10000,
            requests_with_prefix=2999,
            prefix_reuse_rate=0.29996,
        )
        reason = _disabled_prefix_cache_reason(workload)
        assert "prefix coverage only 29.99% (needs >30%)" in reason
        assert "reuse rate only 29.996% (needs >30%)" in reason

    def test_low_coverage_cited_when_reuse_ok(self):
        """Verify: when the reuse rate passes but coverage does not, the rationale points at coverage, not reuse.

        Regression: previously every reason was written uniformly as "reuse
        rate only X%"; when reuse actually passed (e.g. 50%) the attribution
        inverted, misleading users into thinking reuse was the bottleneck.
        """
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        reason = _disabled_prefix_cache_reason(
            self._workload(requests_with_prefix=93, prefix_reuse_rate=0.5)
        )
        assert "coverage" in reason
        assert "reuse" not in reason

    def test_low_reuse_cited_when_coverage_ok(self):
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        reason = _disabled_prefix_cache_reason(
            self._workload(requests_with_prefix=800, prefix_reuse_rate=0.0)
        )
        assert "reuse" in reason
        assert "coverage" not in reason

    def test_both_low_cited(self):
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        reason = _disabled_prefix_cache_reason(
            self._workload(requests_with_prefix=100, prefix_reuse_rate=0.1)
        )
        assert "coverage" in reason
        assert "reuse" in reason

    def test_backend_unsupported_not_attributed_to_workload(self):
        """Regression: when both workload metrics pass but the backend does not support prefix_cache, the disable rationale must not output "coverage/reuse only X%", contradicting the actual numbers.
        """
        from autopilot.planner.scorer import _disabled_prefix_cache_reason

        reason = _disabled_prefix_cache_reason(
            self._workload(requests_with_prefix=900, prefix_reuse_rate=0.9)
        )
        assert "backend" in reason
        assert "reuse" not in reason
        assert "coverage" not in reason

    def test_enabled_rationale_mentions_coverage_and_reuse(self, profiles, cluster):
        """Verify: when enabled, the rationale gives both coverage and reuse so users can verify."""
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
        assert "coverage" in rationale
        assert "reuse" in rationale


class TestObjectiveWeights:
    """Objective weights and secondary semantics."""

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
        """secondary does not change the primary weights (it only breaks ties during sorting)."""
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
            SloObjective(primary="minimize_cost")  # typo
        with _pytest.raises(ValidationError):
            SloObjective(secondary="balanced")

    def test_objective_rejects_unknown_field(self):
        """Regression: a misspelled primary (primry) must not be silently ignored, falling back to the default objective."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SloObjective(**{"primry": "maximize_goodput"})

    def test_slo_config_rejects_unknown_field(self):
        """Regression: unknown top-level SLO keys must be rejected so the config is not silently ignored."""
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
    """The precision rationale must match the actual precision (regression: anything non-fp8 was misstated as BF16 full precision)."""

    def test_fp8_mentions_fp8(self):
        from autopilot.planner.scorer import _precision_rationale

        assert "FP8" in _precision_rationale("fp8")

    def test_bf16_mentions_bf16(self):
        from autopilot.planner.scorer import _precision_rationale

        assert "BF16" in _precision_rationale("bf16")

    def test_int8_not_misstated_as_bf16(self):
        """Regression: int8/int4 must not be described as "BF16 full precision"."""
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
    """Degenerate inputs: ghost pool, zero-throughput profile, secondary tie-breaking."""

    def test_resolve_profile_ghost_pool(self, profiles, cluster):
        """Returns (None, None) when the plan references a nonexistent pool id."""
        from autopilot.planner.scorer import _resolve_profile

        plan = _make_plan(gpu_pool="ghost")
        gpu_pool, result = _resolve_profile(plan, ProfileLookup(profiles), cluster)
        assert gpu_pool is None
        assert result is None

    def test_ghost_pool_latency_and_headroom_defaults(self, workload):
        """With pool/profile missing, latency returns sentinel values and headroom returns 0 (defensive branches)."""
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
        """With the pool missing, cost returns inf (unpriceable)."""
        from autopilot.planner.scorer import _compute_cost

        assert _compute_cost(_make_plan(gpu_pool="ghost"), cluster) == float("inf")

    def test_ghost_pool_memory_headroom_guard(self, workload):
        """With the pool missing, the memory-headroom defensive branch returns 0 (reachable under extreme thresholds)."""
        from autopilot.planner.scorer import _compute_capacity_headroom

        # in the ghost-pool scenario _resolve_profile returns (None, None)
        assert _compute_capacity_headroom(_make_plan(), workload, None, None) == 0.0

    def test_secondary_minimize_cost_rank(self, profiles, cluster, workload):
        """The sorting path runs normally with secondary=minimize_hourly_cost."""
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
    """Defensive branches under extreme but legal thresholds."""

    def test_ghost_pool_memory_headroom_zero_with_huge_slo(
        self, cluster, workload, unmatched_profiles
    ):
        """With a huge SLO threshold, sentinel latencies pass the hard constraints and the missing pool's memory headroom defends to 0."""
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
        # the ghost pool's cost is inf; a score is still produced but memory headroom takes the defensive branch
        assert ranked
        assert ranked[0].estimated_memory_headroom == 0.0
        assert ranked[0].estimated_hourly_cost == float("inf")


class TestMaxNumSeqsRationale:
    """max_num_seqs must state its source in the artifact (derived from concurrency vs clamped by memory)."""

    @pytest.fixture
    def narrow_gpu_setup(self):
        """48GB pool + long-context high concurrency: the feasible batch is necessarily clamped by memory below "concurrency x 1.5"."""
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
        """Regression: when the batch is clamped by memory from 72 to the actual value, the artifact must state the clamping reason.

        Previously the clamping appeared only in an INFO log at candidate
        generation time; yaml/json/report showed nothing: operations sees a
        batch far below "concurrency x 1.5" and cannot tell whether it was
        derived from traffic or squeezed down by memory.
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
        # among equal-score plans there are both memory-clamped and
        # unclamped batches: this case only cares about the former's text,
        # so it picks plans that are actually clamped rather than assuming the
        # recommended plan is the clamped one.
        clamped = [p for p in ranked if p.max_num_seqs < decided]
        assert clamped, "precondition: there really are memory-clamped candidates"
        plan = clamped[0]
        reason = plan.rationale["max_num_seqs"]
        assert "Memory-constrained" in reason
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
        assert "Memory-constrained" in report

    def test_unclamped_batch_cites_concurrency(self, narrow_gpu_setup):
        """When clamping is not triggered, state that it was derived from concurrency and must not contain misstatements like "memory-constrained"."""
        from autopilot.planner.scorer import _generate_rationale

        _model, cluster, _backends, _profiles, workload, _slo = narrow_gpu_setup
        # low concurrency: the decided batch takes the floor 16, matching the plan value, so memory clamping is not triggered
        low_load = workload.model_copy(update={"estimated_concurrency": 1.1})
        plan = _make_plan(gpu_pool="l40s", max_num_seqs=16)
        reason = _generate_rationale(plan, low_load, cluster)["max_num_seqs"]
        assert "Memory-constrained" not in reason
        assert str(plan.max_num_seqs) in reason

    def test_low_concurrency_batch_cites_floor_not_tier_cap(self, narrow_gpu_setup):
        """Regression: at low concurrency the batch comes from the floor, yet the old text said "concurrency x 1.5" and "capped by the memory tier".

        Estimated concurrency 1.1 -> 1.1x1.5=1.65 -> int=1 -> raised to the
        floor 16; the 48GB tier cap is 128, which never constrained 16. Neither
        sentence in the old text held, so operations would think the batch was
        derived from traffic.
        """
        from autopilot.planner.scorer import _generate_rationale

        _model, cluster, _backends, _profiles, workload, _slo = narrow_gpu_setup
        low_load = workload.model_copy(update={"estimated_concurrency": 1.1})
        plan = _make_plan(gpu_pool="l40s", max_num_seqs=16)
        reason = _generate_rationale(plan, low_load, cluster)["max_num_seqs"]
        assert f"falls below the floor {16}" in reason
        assert f"so the floor {plan.max_num_seqs} is used" in reason
        # constraints that did not take effect must not be described as effective
        assert "headroom of" not in reason
        assert "tier cap" not in reason

    def test_tier_cap_batch_cites_tier_cap(self, narrow_gpu_setup):
        """When high concurrency hits the tier cap, the rationale must name the tier cap rather than "taken from concurrency"."""
        from autopilot.planner.scorer import _generate_rationale

        _model, cluster, _backends, _profiles, workload, _slo = narrow_gpu_setup
        # 200 x 1.5 = 300 > the 48GB tier cap of 128
        high_load = workload.model_copy(update={"estimated_concurrency": 200.0})
        plan = _make_plan(gpu_pool="l40s", max_num_seqs=128)
        reason = _generate_rationale(plan, high_load, cluster)["max_num_seqs"]
        assert "exceeds the 48GB per-GPU memory tier cap 128" in reason
        assert "using the tier cap 128" in reason
    def test_mid_concurrency_batch_notes_tier_cap_not_binding(self, narrow_gpu_setup):
        """When the concurrency-derived value does not hit the cap, state that it was taken from traffic and did not touch the tier cap."""
        from autopilot.planner.scorer import _generate_rationale

        _model, cluster, _backends, _profiles, workload, _slo = narrow_gpu_setup
        # 50 x 1.5 = 75, between the floor 16 and the 48GB tier cap of 128
        mid_load = workload.model_copy(update={"estimated_concurrency": 50.0})
        plan = _make_plan(gpu_pool="l40s", max_num_seqs=75)
        reason = _generate_rationale(plan, mid_load, cluster)["max_num_seqs"]
        assert "headroom of \"concurrency x 1.5\": 75" in reason
        assert "below the 48GB per-GPU memory tier cap 128" in reason


class TestTpRationale:
    """The TP rationale must match the actual sharding behavior."""

    def test_tp_one_does_not_claim_sharding(self, cluster, workload):
        """Regression: with TP=1 the old text said "sharded across 1 GPU, reducing per-GPU memory pressure" — self-contradictory.

        TP=1 does no sharding at all; the whole model's weights land on the
        single GPU — memory pressure is not relieved. The real reason is "the
        single GPU has room, saving cross-GPU communication". Following the old
        text, operations would think lowering TP reduces per-GPU memory.
        """
        from autopilot.planner.scorer import _generate_rationale

        plan = _make_plan(tensor_parallel=1)
        reason = _generate_rationale(plan, workload, cluster)["tp"]
        assert "reducing per-GPU memory pressure" not in reason
        assert "no cross-GPU sharding needed" in reason

    def test_larger_tp_keeps_sharding_reason(self, cluster, workload):
        """With TP>1, still explain "sharded across N GPUs, reducing per-GPU memory pressure", plus the NVLink note."""
        from autopilot.planner.scorer import _generate_rationale

        plan = _make_plan(tensor_parallel=4)
        reason = _generate_rationale(plan, workload, cluster)["tp"]
        assert "sharded across 4 GPUs" in reason
        assert "reducing per-GPU memory pressure" in reason
        assert "NVLink" in reason


class TestBatchLimitAwareLatency:
    """The latency estimate must treat max_num_seqs as the per-replica batch limit.

    Candidate generation already sizes replicas treating max_num_seqs as
    per-replica capacity, but the latency estimate spread concurrency merely
    as "concurrency / replicas", so a plan with "per-replica concurrency 30 >
    batch limit 24" was estimated as fast as one with "batch limit 64", even
    claiming TTFT stayed within the SLO.
    """

    def _estimate(self, profiles, cluster, workload, **overrides):
        from autopilot.planner.scorer import _estimate_latency, _resolve_profile

        plan = _make_plan(**overrides)
        gp, pr = _resolve_profile(plan, ProfileLookup(profiles=profiles), cluster)
        return _estimate_latency(plan, workload, gp, pr)

    def test_cap_not_binding_matches_unbounded(self, profiles, cluster, workload):
        """Verify: with the batch limit above per-replica concurrency, the estimate is exactly the same as unbounded."""
        busy = workload.model_copy(update={"estimated_concurrency": 60.0})
        capped = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=30)
        loose = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=64)
        assert capped[0] == pytest.approx(loose[0])
        assert capped[1] == pytest.approx(loose[1])

    def test_cap_binding_adds_queue_waves_to_ttft(self, profiles, cluster, workload):
        """Verify: per-replica concurrency 30 over the batch limit 24 -> 2 queueing rounds, TTFT clearly larger."""
        busy = workload.model_copy(update={"estimated_concurrency": 60.0})
        loose = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=64)
        tight = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=24)
        # in-batch concurrency clamped to 24 (load factor 3.0 -> 2.4), then multiplied by 2 queueing rounds
        assert tight[0] == pytest.approx(loose[0] * (2.4 / 3.0) * 2)
        # cap clamped to 8: in-batch saturation at the floor (1.0), 4 queueing rounds
        floor = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=8)
        assert floor[0] == pytest.approx(loose[0] * (1.0 / 3.0) * 4)

    def test_itl_saturates_at_batch_cap(self, profiles, cluster, workload):
        """Verify: in-batch concurrency saturates at the cap; ITL no longer extrapolates unboundedly with per-replica concurrency."""
        busy = workload.model_copy(update={"estimated_concurrency": 60.0})
        loose = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=64)
        tight = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=24)
        assert tight[1] == pytest.approx(loose[1] * (2.4 / 3.0))
        assert tight[1] < loose[1]

    def test_over_cap_plan_not_reported_within_tight_ttft(
        self, profiles, cluster, workload
    ):
        """Verify: plans whose per-replica concurrency exceeds the cap are not reported as meeting a strict TTFT SLO (regression of an old defect)."""
        from autopilot.planner.scorer import _estimate_latency, _resolve_profile

        busy = workload.model_copy(update={"estimated_concurrency": 60.0})
        loose = self._estimate(profiles, cluster, busy, replicas=2, max_num_seqs=64)
        # threshold taken as the TTFT "when the batch limit is not binding": a plan with a loose cap should land within it
        threshold = loose[0] * 1.05
        expected_within = {64: True, 30: True, 24: False}
        for seqs, within in expected_within.items():
            plan = _make_plan(replicas=2, max_num_seqs=seqs)
            gp, pr = _resolve_profile(plan, ProfileLookup(profiles=profiles), cluster)
            ttft, _, _ = _estimate_latency(plan, busy, gp, pr)
            assert (ttft <= threshold) is within


class TestLatencyDrivenReplicas:
    """When latency exceeds the SLO, add replicas first instead of eliminating the whole combination.

    The replica count is back-derived at candidate generation from
    ``minimum_capacity_headroom`` (throughput basis); latency is merely a
    post-hoc filter at scoring. So when the SLO is actually TTFT-bound, the old
    implementation would: with GPUs still free in the pool, adding one replica
    would satisfy the SLO, yet it reported "cannot generate any feasible
    deployment plan".
    """

    @staticmethod
    def _busy_workload(workload, concurrency: float):
        """Per-replica concurrency 64 / replicas, with max_num_seqs=8 -> queueing rounds drop as replicas rise."""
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
        """64 concurrency / batch limit 8: 1 replica queues 8 rounds, over the SLO; adding replicas should be feasible within the pool."""
        busy = self._busy_workload(workload, 64.0)
        slo = self._slo(p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16)
        ranked = self._run(profiles, self._wide_cluster(cluster, 16), busy, slo)

        assert len(ranked) == 1
        plan = ranked[0]
        assert plan.replicas > 1
        assert plan.estimated_p95_ttft_ms <= slo.constraints.p95_ttft_ms
        # raised to just enough: one fewer replica exceeds the SLO
        tighter = plan.model_copy(update={"replicas": plan.replicas - 1})
        from autopilot.planner.scorer import _estimate_latency, _resolve_profile

        gp, pr = _resolve_profile(tighter, ProfileLookup(profiles=profiles), cluster)
        ttft, _, _ = _estimate_latency(tighter, busy, gp, pr)
        assert ttft > slo.constraints.p95_ttft_ms

    def test_upscaled_plan_counted_in_cost(self, profiles, cluster, workload):
        """The upscaled plan's cost must be computed at the actual replica count (not still at 1 replica)."""
        busy = self._busy_workload(workload, 64.0)
        slo = self._slo(p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16)
        plan = self._run(profiles, self._wide_cluster(cluster, 16), busy, slo)[0]
        gpus = plan.replicas * plan.tensor_parallel * plan.pipeline_parallel
        assert plan.estimated_hourly_cost == pytest.approx(gpus * 3.5)

    def test_upscale_is_explained_in_rationale(self, profiles, cluster, workload):
        """The artifact must state that the replica count was pushed up by the latency SLO, otherwise readers assume it was derived from capacity."""
        busy = self._busy_workload(workload, 64.0)
        slo = self._slo(p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=16)
        plan = self._run(profiles, self._wide_cluster(cluster, 16), busy, slo)[0]
        assert (
            "Replica count raised from 1 (derived from capacity headroom) to" in plan.rationale["replicas"]
        )

    def test_upscale_rationale_keeps_fractional_ms_precision(
        self, profiles, cluster, workload
    ):
        """Regression: the upscaled-replica rationale line used :.0f, rounding both the SLO and the estimates.

        With SLO explicitly declared as 799.6ms / 44.7ms, the old line wrote
        "SLO limits 800ms / 45ms", mismatching the user config and suggesting
        integer thresholds; estimated_p95_ttft/itl are continuous estimates
        too, so they also use format_number, keeping decimals consistent with
        the rest of the plan's artifact.
        """
        from autopilot.formatting import format_number

        busy = self._busy_workload(workload, 64.0)
        slo = self._slo(p95_ttft_ms=799.6, p95_itl_ms=44.7, maximum_gpu_count=16)
        plan = self._run(profiles, self._wide_cluster(cluster, 16), busy, slo)[0]
        rationale = plan.rationale["replicas"]
        assert f"P95 TTFT down to {format_number(plan.estimated_p95_ttft_ms)}ms" in rationale
        assert f"ITL down to {format_number(plan.estimated_p95_itl_ms)}ms" in rationale
        assert "SLO limits 799.6ms / 44.7ms" in rationale
        # control: the rounded SLO limits must not appear (otherwise the distance to the online limit cannot be judged)
        assert "SLO limits 800ms / 45ms" not in rationale

    def test_no_upscale_beyond_pool(self, profiles, cluster, workload):
        """Without pool headroom, replicas cannot be conjured up: an 8-GPU pool / TP=4 allows at most 2 replicas; still over the SLO means eliminated."""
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

        # 2 replicas x 32 concurrency / limit 8 = 4 queueing rounds, still over 800ms
        assert ranked == []
        assert diagnostics.rejected_ttft == 1

    def test_no_upscale_beyond_gpu_budget(self, profiles, cluster, workload):
        """When the budget (maximum_gpu_count) is tighter than the pool, the budget is the cap."""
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

        # the budget only allows 1 replica (TP=4); latency cannot be improved by adding replicas
        assert ranked == []
        assert diagnostics.rejected_ttft == 1


def test_itl_slo_boundary_float_edge_not_rejected(cluster, workload):
    """Regression: when the ITL estimate exactly equals the SLO, float noise must not eliminate the only candidate.

    profile base_itl_ms=24 with PCIe communication penalty 1.35 gives
    mathematically ITL=32.4ms; the float product yields
    32.400000000000006, and the old implementation's strict ``>`` judged it
    over the SLO, eliminating all candidates and reporting "cannot generate
    any feasible deployment plan".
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

    # Control: threshold slightly below 32.4 (far beyond float error) must reject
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
    """Regression: capacity headroom exactly equal to the floor must not be
    rejected due to float error.

    decode capability 1 token/s, demand 0.8 token/s, theoretical headroom is
    exactly 0.20; floating point computes 0.19999999999999996, and the old
    implementation's strict ``<`` judged it as below the floor.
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

    # Control: floor slightly higher (far beyond float error) must reject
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
    """Regression: when per-replica concurrency is exactly an integer multiple
    of the batch limit, float error must not overcount queueing waves.

    Peak concurrency comes from multiplying Little's Law factors and may be
    16.000000000000004; divided by max_num_seqs=16 gives 1.0000000000000002,
    which the old implementation ceiled to 2 waves, doubling TTFT from 440ms
    to 880ms and wrongly rejecting the only candidate meeting the 500ms SLO.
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
    # The pool has only 4 GPUs (TP=4 fully occupies it), so adding replicas
    # cannot bring the 2-wave queueing back within the SLO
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

    # Control: concurrency truly above the batch limit (16.5 → 2 waves),
    # doubled TTFT must be rejected
    over = boundary.model_copy(update={"peak_concurrency": 16.5})
    diagnostics = CandidateDiagnostics()
    assert (
        score_and_rank(
            [plan], over, slo, lookup, single_replica_cluster, diagnostics
        )
        == []
    )
    assert diagnostics.rejected_ttft == 1
