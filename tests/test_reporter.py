"""Reporter unit tests (covering the plan/reconcile report branches)."""
import re

import pytest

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
    """Plan report generation."""

    def _render(self, plan: DeploymentPlan, alts=None, workload=None, slo=None, cluster=None) -> str:
        result = PlanResult(
            recommended=plan,
            alternatives=alts or [],
            memory_details={
                "model_weight_per_gpu_gb": 14.9,
                "kv_cache_per_token_bytes": 65536,
            },
        )
        return generate_plan_report(
            result, workload or _workload(), slo or _slo(), _model(), _backends(), cluster
        )

    def test_peak_concurrency_disclosed_when_trace_is_bursty(self):
        """Regression: under bursty traffic the report must state both the average
        and peak concurrency, and which one the SLO check is based on.

        Latency is estimated on peak concurrency (the SLO covers peak-moment
        requests), and the capacity headroom also uses peak_rps; writing only
        "Estimated concurrency: 6.0" makes readers take that average as the
        denominator of the SLO check, missing that concurrency is an order of
        magnitude higher under bursts.
        """
        report = self._render(
            _plan(), workload=_workload().model_copy(update={"peak_concurrency": 60.0})
        )
        assert "- Peak concurrency: 60.0 at peak RPS" in report
        assert "sized on this, not on the average-load figure above" in report

    def test_spot_pool_selection_discloses_reclamation_risk(self):
        """A plan running on a spot pool must say so: silently planning
        production traffic on reclaimable GPUs is exactly the kind of unstated
        assumption the report exists to surface."""
        from autopilot.models import ClusterSpec, GpuPool

        cluster = ClusterSpec(
            gpu_pools=[
                GpuPool(
                    id="h800",
                    gpu_type="H800-80GB",
                    count=8,
                    memory_gb=80,
                    topology="nvlink",
                    hourly_cost_per_gpu=1.0,
                    pricing_model="spot",
                ),
                GpuPool(
                    id="pool-b",
                    gpu_type="H800-80GB",
                    count=8,
                    memory_gb=80,
                    topology="nvlink",
                    hourly_cost_per_gpu=3.0,
                ),
            ]
        )
        report = self._render(_plan(), cluster=cluster)
        assert "Spot pricing" in report
        assert "on-demand fallback pool(s) available in the cluster: pool-b" in report

    def test_spot_pool_without_on_demand_fallback_names_the_gap(self):
        """A spot-only cluster has nowhere to fail over: the warning must say
        that explicitly instead of implying a fallback exists."""
        from autopilot.models import ClusterSpec, GpuPool

        cluster = ClusterSpec(
            gpu_pools=[
                GpuPool(
                    id="h800",
                    gpu_type="H800-80GB",
                    count=8,
                    memory_gb=80,
                    topology="nvlink",
                    hourly_cost_per_gpu=1.0,
                    pricing_model="spot",
                )
            ]
        )
        report = self._render(_plan(), cluster=cluster)
        assert "no on-demand pool exists in the cluster" in report

    def test_on_demand_pool_no_spot_warning(self):
        """Control: the default pricing model must not trigger the warning."""
        from autopilot.models import ClusterSpec, GpuPool

        cluster = ClusterSpec(
            gpu_pools=[
                GpuPool(
                    id="h800",
                    gpu_type="H800-80GB",
                    count=8,
                    memory_gb=80,
                    topology="nvlink",
                    hourly_cost_per_gpu=3.0,
                )
            ]
        )
        report = self._render(_plan(), cluster=cluster)
        assert "Spot pricing" not in report

    def test_no_peak_concurrency_line_for_smooth_traffic(self):
        """Control: when peak and average concurrency match, the same line is not printed twice."""
        report = self._render(
            _plan(), workload=_workload().model_copy(update={"peak_concurrency": 6.0})
        )
        assert "Peak concurrency" not in report

    def test_pp_plan_discloses_unmeasured_pipeline(self):
        """Regression: for PP>1 the latency/throughput come from a TP profile; the report must state that pipeline bubbles are not modeled.

        Profile keys are (gpu, backend, precision, tp) with no pipeline
        dimension. A 70B model that only fits PP=2 got a report reading "P95 TTFT
        433ms, capacity headroom 55.54%, High confidence (1.00): Profile data
        available for this configuration" — readers take that as a calibrated
        PP=2 topology, while both numbers are a direct reuse of a single-stage
        profile.
        """
        report = self._render(_plan(pipeline_parallel=2))
        assert "⚠️ **PP=2 was never measured**" in report
        assert "carry no pipeline dimension" in report
        assert "efficiency loss" in report
        assert "the capacity headroom is an upper bound" in report
        assert "PP=2 pipeline behaviour is not separately calibrated" in report

    def test_fractional_constraint_and_pipeline_loss_keep_precision(self):
        """Regression: the plan report's percentages must not truncate user-declared
        constraints and pipeline loss.

        minimum_capacity_headroom=0.125 used to be printed as 12% (:.0%) in both
        the summary and the Required minimum line, and PP=8's 87.5% pipeline
        efficiency loss as 88%; both now go through format_percent (up to two
        decimals, trailing zeros dropped).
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
        """Control: with PP=1 the profile describes this topology by itself, so no extra warning line."""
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
        """Verify: the report states the pool's usable GPU count — the physical ceiling of reconcile scale-out, which must be visible."""
        report = self._render(_plan(gpu_pool_capacity=8))
        assert "- GPU Pool Capacity: 8 GPUs" in report

    def test_gpu_pool_capacity_absent_for_legacy_plan(self):
        """Verify: a legacy plan without the field does not invent a capacity line."""
        assert "GPU Pool Capacity" not in self._render(_plan())

    def test_concurrency_line_states_serving_time_assumption(self):
        """Verify: the concurrency figure must be labeled as an assumption, not a measurement.

        Concurrency is derived from a "per-token serving time", which then drives
        max_num_seqs via "concurrency × 1.5"; a bare number makes operators treat it
        as measured concurrency and trust the batch ceiling accordingly.
        """
        report = self._render(_plan())
        assert "Estimated concurrency: 6.0" in report
        assert "assumed 20ms decode + 0.5ms prefill per token" in report
        assert "see Unverified Assumptions" in report

    def test_unverified_assumptions_disclose_per_token_serving_time(self):
        """Verify: the assumptions list covers the serving-time assumption and states how it affects the batch ceiling."""
        report = self._render(_plan())
        section = report.split("## Unverified Assumptions")[1].split("\n## ")[0]
        assert "Per-token serving time is assumed to be 20ms/token for decode" in section
        assert "0.5ms/token for prefill" in section
        assert "max num seqs" in section

    def test_oversized_context_is_disclosed(self):
        """Regression: when the P99 context exceeds max_model_len it used to be truncated silently.

        The candidate generator caps the KV cache context at min(P99 input +
        P99 output, max_model_len), silently dropping anything beyond the
        window: those requests cannot complete a full pass in the backend
        (truncated or rejected), yet the report carried neither a warning nor
        the "only holds for traffic that fits" qualifier, so operators read the
        capacity/latency figures as covering all traffic.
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
        """Regression: when the context exceeds the window by only 0.01 token, the warning must not read as two equal numbers.

        Percentile linear interpolation produces decimals (e.g. P99 input
        4095.01 + output 1 = 4096.01); the old report printed them via :.0f as
        "4096 tokens > max_model_len = 4096", which does not look like a
        violation at all.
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
        """Control: traffic that fits must not trigger the warning (noise control)."""
        report = self._render(_plan())
        assert "exceeds the model context window" not in report

    def test_kv_sizing_context_disclosed_with_long_context_risk(self):
        """Regression: peak memory was estimated on the P99 context only, yet the report presented it as worst-case.

        KV cache takes min(P99 input + P99 output, max_model_len) (here 5800, not
        32768), but the model accepts requests up to 32k. The old report only
        gave "bytes per token" and "peak memory X GB, headroom Y%", so readers
        treated the headroom as a worst-case bound — in reality a few
        long-context requests exhaust it. The sizing basis and the risk
        direction must both be stated.
        """
        report = self._render(_plan(kv_sizing_context_tokens=5800))
        assert "KV cache sizing context: 5800 tokens per sequence" in report
        assert "max_model_len=32768" in report
        assert "Memory headroom is not a worst-case bound" in report
        assert "~5.65× the KV of the assumed sequence" in report

    def test_kv_ratio_just_above_one_keeps_precision(self):
        """Regression: when the KV amplification ratio is just above 1, it must not print "~1.0×".

        32768/31500 ≈ 1.04: ``:.1f`` would write "~1.0× the KV of the assumed
        sequence" — the warning says the headroom is not a worst-case bound
        while the number equals the assumption.
        """
        report = self._render(_plan(kv_sizing_context_tokens=31500))
        assert "~1.04× the KV of the assumed sequence" in report
        assert "~1.0× the KV of the assumed sequence" not in report

    def test_kv_sizing_context_at_window_has_no_risk_warning(self):
        """Control: when the context is already reserved at max_model_len, no long-request risk warning."""
        report = self._render(_plan(kv_sizing_context_tokens=32768))
        assert "KV cache sizing context: 32768 tokens per sequence" in report
        assert "not a worst-case bound" not in report

    def test_kv_sizing_context_absent_for_legacy_plan(self):
        """Verify: a legacy plan without the field does not invent a sizing-basis line."""
        assert "KV cache sizing context" not in self._render(_plan())

    def test_unverified_assumptions_disclose_kv_sizing_context(self):
        """Verify: the assumptions list states that peak memory/headroom only hold for the observed load."""
        report = self._render(_plan(kv_sizing_context_tokens=5800))
        section = report.split("## Unverified Assumptions")[1].split("\n## ")[0]
        assert "KV cache is sized on the trace's P99 context" in section
        assert "not worst-case guarantees" in section

    def test_end_to_end_latency_is_estimated_not_just_ttft_itl(self):
        """Regression: p99_e2e_ms was declared but never checked, and the report never mentioned it.

        The old report only printed P95 TTFT and P95 ITL, so readers believed all
        three SLOs were compared; measured on scenario_3 (P99 output 2977 tokens):
        TTFT 277ms + ITL 16ms × 2976 ≈ 47.9s, far above the declared 30s, with no
        mention. It now derives an end-to-end estimate from "TTFT + ITL × (P99
        output tokens - 1)": _plan() 300ms + 15ms × 799 = 12285ms.
        """
        report = self._render(_plan())
        assert "Estimated P99 end-to-end latency: 12285ms" in report
        # The default p99_e2e_ms (10000ms) is nobody's budget; no warning on that basis
        assert "exceeds the declared P99 budget" not in report

    def test_end_to_end_formula_is_reproducible_with_fractional_operands(self):
        """Regression: formula operands must reproduce the result, not be rounded before display.

        With ITL 16.3038ms and TTFT 158.388ms the old implementation printed
        "158 + 16 × 3942" via :.0f while the result was computed from unrounded
        values as 64429ms — a reader recomputing gets 63230, off by 1199ms. The
        repo's creed is "no threshold, no verification"; the formula must be
        recomputable: operands and result both keep the needed decimals
        (result at most two, recomputation error within 0.005ms).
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
        """Regression: :g's default 6 significant digits and two-decimal tokens distort the formula operands.

        158.3884 + 16.30384 × 799.333 would print as "158.388 + 16.3038 × 799.33",
        putting the reader's recomputation ~0.09ms off the displayed result —
        beyond the report's promised 0.005ms recomputation tolerance.
        Operands now uniformly keep 15 significant digits; a reference value
        that is exactly an integer still gets no ".0" appended.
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
        """Regression: after passing the SLO filter, the report line must not round the estimate into looking like a violation.

        estimated_p95_ttft=799.6ms against SLO=799.7ms passes the strict
        comparison, but the old report printed "800ms (SLO: 799.7ms)" via :.0f —
        a number clearly above the limit labeled as passing; same for ITL
        (44.96ms printed as 45ms against a 45.0ms limit). Both lines now use
        format_number like the formula and the breach warnings, so
        799.6 < 799.7 and 44.96 < 45 are visible.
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
        """Regression: an explicitly declared p99_e2e_ms exceeded by the plan must be flagged, not passed over silently."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=800, p95_itl_ms=45, p99_e2e_ms=8000),
        )
        report = self._render(_plan(), slo=slo)
        assert "exceeds the declared P99 budget" in report
        assert "12285ms > p99_e2e_ms = 8000.0ms" in report
        assert "only enforces P95 TTFT and P95 ITL" in report

    def test_declared_end_to_end_budget_violation_keeps_precision(self):
        """Regression: an estimate crossing the P99 budget must not be rounded back to the budget itself.

        e2e=12285.3995ms against budget 12285.2ms: the old warning printed
        "12285ms > p99_e2e_ms = 12285.2ms" — readers see a number smaller than the
        budget yet are told it is exceeded. The breach line now uses
        format_number and keeps decimals, showing 12285.4 > 12285.2; an integer
        value 12285 stays terse (the existing 8000.0ms comparison is unaffected).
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
        """Regression: an estimate that just crosses the line and rounds to the budget must still read as a breach.

        10.004 + 10.0 × 799 = 8000.004ms clearly exceeds the 8000ms budget; the old
        implementation printed only the two-decimal estimate (8000ms), which
        lined up with the budget 8000.0ms as "8000ms > p99_e2e_ms = 8000.0ms".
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
        """Regression: an estimate within the budget's float error band must not be flagged.

        300 + 15.000000000000002 × 799 = 12285.000000000002, printed as 12285ms by
        format_number; the old strict ``>`` would emit the self-contradictory
        warning "12285ms > p99_e2e_ms = 12285.0ms" against a budget of 12285. A
        genuine breach (ITL=15.0001 → 12285.0799ms) must still warn.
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
        """Regression: when the plan fills the pool capacity, "add replicas" cannot be advised.

        The recommended plan is replicas=2 × TP4 = 8 GPUs and the pool capacity
        is exactly 8: the same report shows `Total GPUs: 8` and `GPU Pool
        Capacity: 8 GPUs` at the top while advising "add replicas / a faster
        pool" below — not a single spare card remains in the pool, so acting on
        it only leads to expanding the pool first. Such advice must be sized
        against the allowance, and when not even one replica fits, say so.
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
        """Regression: when maximum_gpu_count is exhausted (the pool being larger does not help), "add replicas" is equally out of reach."""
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
        """Control: when one more replica fits, keep "add replicas / a faster pool"; do not misreport the allowance as exhausted."""
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(p95_ttft_ms=800, p95_itl_ms=45, p99_e2e_ms=8000),
        )
        report = self._render(_plan(gpu_pool_capacity=12), slo=slo)
        assert "Either add replicas / a faster pool" in report
        assert "remain under" not in report

    def test_declared_end_to_end_budget_met_has_no_warning(self):
        """Control: when the declared budget is wide enough, only the estimate is printed, no warning."""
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
        """Regression: token percentiles are linear-interpolated decimals; the summary and the formula operands used to round separately.

        P99 output 3943.1 was printed as 3943 in Workload Summary while the
        formula wrote 3942.1 + 1; recomputing from the top number is off by
        0.1 token (the ITL product amplifies that to about 1.6ms on long
        outputs). All percentiles, E2E formula operands and the unverified
        assumption notes now go through format_number.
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
        # Control: integer values still print as integers, no forced ".0"
        assert "P50=2000.0" not in report

    def test_format_number_never_prints_negative_zero(self):
        """Regression: format_number(-0.0 / -0.001) used to print ``-0``, and format_percent followed with ``-0%``; rounded to two decimals it is 0 and must not display as negative zero."""
        from autopilot.formatting import format_number, format_percent

        assert format_number(-0.0) == "0"
        assert format_number(-0.001) == "0"
        assert format_percent(-0.0) == "0%"
        assert format_percent(-0.00001) == "0%"
        # Negative control: negative numbers that remain nonzero after two decimals keep the sign
        assert format_number(-0.006) == "-0.01"
        assert format_percent(-0.05) == "-5%"
        assert format_number(0.004) == "0"

    def test_format_reference_disambiguates_threshold_collision(self):
        """Regression: two decimals alone can still collide with the threshold on display; decimals are added on demand to disambiguate."""
        from autopilot.formatting import format_number, format_percent

        assert format_percent(0.05004, reference=0.05) == "5.004%"
        assert format_number(8000.004, reference=8000.0) == "8000.004"
        # Negative control: when the existing precision already distinguishes, keep it consistent, do not force extra digits
        assert format_percent(0.6, reference=0.05) == "60%"
        assert format_number(12285.3995, reference=12285.2) == "12285.4"
        # When the value equals the reference, return immediately instead of falling into a precision-padding loop
        assert format_percent(0.05, reference=0.05) == "5%"
        assert format_number(8000.0, reference=8000.0) == "8000"

    def test_unverified_assumptions_disclose_end_to_end_is_derived(self):
        """Verify: the assumptions list states that the end-to-end figure is derived and that p99_e2e_ms never filters candidates."""
        report = self._render(_plan())
        section = report.split("## Unverified Assumptions")[1].split("\n## ")[0]
        assert "End-to-end latency is derived, not measured" in section
        assert "p99_e2e_ms in slo.yaml is never used to reject candidates" in section

    def test_assumed_constraints_disclosed_when_slo_omits_fields(self):
        """Regression: constraints missing from slo.yaml took built-in defaults, and the report must name them instead of passing them off as declared values.

        ``_slo()`` declares only TTFT/ITL; the other four items fall back to
        built-in defaults. If the report always writes ``SLO: ... max GPU count
        16``, readers take that as their own declared target: when the real SLO
        is looser the plan is over-provisioned; when it is stricter the
        recommended plan misses the SLO while the report still claims "met".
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
        """Control: with all six constraints declared in slo.yaml, no built-in-default note."""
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
        """Regression: the version field in backends.yaml is only a declaration; AutoPilot never verifies the actual version.

        Previously this field was input-only with no artifact trace: after
        writing version: ">=0.6.0", the report said nothing, and operators
        believed the version was checked (while prefix cache / chunked prefill
        capabilities are built on it). It is now disclosed per backend the plan
        actually uses.
        """
        report = self._render(_plan())
        section = report.split("## Unverified Assumptions")[1].split("\n## ")[0]
        assert "vllm >=0.6.0" in section
        assert "declared, not verified" in section

    def test_backend_version_floor_omitted_when_not_declared(self):
        """Control: with no declared version, the assumptions list does not invent a ">=0.1.0" entry."""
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
        """Regression: with only the recommended plan, the old report rendered a bare table header; readers could not distinguish "all other candidates were eliminated by hard constraints" from "report generation failed / data missing".
        """
        report = self._render(_plan())
        assert "| # | GPU Pool" not in report
        assert "No other feasible plan exists besides the recommended one" in report

    def test_alternatives_table_rendered_when_present(self):
        """Control: with alternatives, the table is still rendered and the "no other feasible plan" note is absent."""
        report = self._render(
            _plan(), alts=[_plan(gpu_pool="l40s", estimated_hourly_cost=12.0)]
        )
        assert "| 1 | l40s" in report
        assert "No other feasible plan exists besides the recommended one" not in report

    def test_prefix_coverage_shown(self):
        """Regression: the report must give the prefix coverage rate, otherwise "50% reuse rate yet Prefix Cache disabled" confuses readers (the real bottleneck is the coverage rate).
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
        """Regression: with a zero observation span, the report must state that RPS is an assumed value, not a measured one.

        When the workload only has same-timestamp records (or a single record),
        avg_rps degrades to "record count / 1 second". The report previously
        wrote "Average RPS: 10.00" directly, so readers treated it as measured
        throughput; provisioning by it overstates capacity, and with a longer
        real span it can even be misled by "no feasible plan".
        """
        workload = _workload().model_copy(update={"rps_span_unknown": True})
        report = self._render(_plan(), workload=workload)
        assert "**RPS basis is assumed, not measured**" in report
        # An actionable remediation must be given, not just an admission of uncertainty
        assert "re-export the trace with real per-request timestamps" in report

    def test_plan_report_low_rate_time_pattern_valley_not_rounded_to_zero(self):
        """Regression: the nonzero valley value 1/300 RPS in a low-rate time pattern must not print as valley=0.00 RPS."""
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
        """Regression: a low-rate measured trace must not print mean/peak as 0.00 RPS."""
        workload = _workload().model_copy(
            update={"avg_rps": 0.003, "peak_rps": 0.004}
        )
        report = self._render(_plan(), workload=workload)
        assert "- Average RPS: 0.003, Peak RPS: 0.004" in report
        assert "0.00, Peak RPS: 0.00" not in report
        # Control: normal rates still keep the two-decimal format
        assert "Average RPS: 10.00, Peak RPS: 15.00" in self._render(
            _plan(), workload=_workload()
        )

    def test_reconcile_report_low_request_rate_not_rounded_to_zero(self):
        """Regression: the observed request rate 0.003/0.004 in reconcile must not print as avg=0.00, max=0.00."""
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
        """Control: a normal trace with a positive span must not carry that disclosure (otherwise the warning loses its meaning)."""
        report = self._render(_plan(), workload=_workload())
        assert "RPS basis is assumed" not in report

    def test_confidence_high(self):
        assert "High confidence" in self._render(_plan(confidence=0.9))

    def test_confidence_medium(self):
        assert "Medium confidence" in self._render(_plan(confidence=0.6))

    def test_interpolated_confidence_includes_latency_caveat(self):
        """Regression: interpolated confidence is exactly 0.7, and the old `< 0.7` check excluded it from
        the Unverified Assumptions disclosure "interpolated/scaled/default profile latency estimates may be
        off", contradicting the Confidence section's "Profile interpolated"."""
        caveat = "Latency estimates are based on interpolated"
        for confidence in (0.7, 0.75, 0.6):
            section = self._render(_plan(confidence=confidence)).split(
                "## Unverified Assumptions"
            )[1].split("\n## ")[0]
            assert caveat in section, confidence
        # Negative control: exactly-matched profiles (>= 0.8) must not carry the disclosure
        exact_section = self._render(_plan(confidence=1.0)).split(
            "## Unverified Assumptions"
        )[1].split("\n## ")[0]
        assert caveat not in exact_section
        boundary_section = self._render(_plan(confidence=0.8)).split(
            "## Unverified Assumptions"
        )[1].split("\n## ")[0]
        assert caveat not in boundary_section

    def test_confidence_scaled_names_cross_gpu_provenance(self):
        """Regression: 0.5 (scaled across GPU types) must not be described as "interpolated on this GPU".

        0.7 = interpolation/scaling across TPs on the same GPU; 0.5 = taking
        another GPU's measured values times a 0.8 penalty. Both previously
        shared the wording "interpolated from similar configurations", making
        readers think the numbers came from same-GPU measured interpolation and
        underestimating the risk of cross-GPU extrapolation.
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
        """Regression: when two alternatives differ only in kv_cache_dtype (fp8 vs auto), the table must distinguish them, otherwise the two rows render identically and the user cannot tell the difference.
        """
        fp8 = _plan(kv_cache_dtype="fp8")
        auto = _plan(kv_cache_dtype="auto")
        report = self._render(_plan(), alts=[fp8, auto])
        assert "KV Dtype" in report
        assert "| fp8 |" in report
        assert "| auto(→bf16) |" in report

    def test_alternatives_auto_kv_resolved_to_weight_precision(self):
        """Regression: when the KV dtype is auto, the row must annotate the dtype resolved from the weight precision, otherwise operators cannot read the actual memory footprint off the alternatives table.
        """
        report = self._render(_plan(), alts=[_plan()])
        assert "auto(→bf16)" in report

    def test_alternatives_explicit_kv_dtype_not_annotated(self):
        """An explicit dtype (e.g. fp8) gets no resolved-dtype annotation."""
        report = self._render(_plan(), alts=[_plan(kv_cache_dtype="fp8")])
        assert "| fp8 |" in report
        assert "auto(" not in report

    def test_alternatives_auto_kv_int4_precision(self):
        """With int4 weights, auto resolves to int4 KV (0.5 bytes/element); the annotation must follow."""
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
        """Regression: when only TTFT differs and ITL is identical, it must not be summarized as higher/lower latency.

        The word "latency" makes readers believe end-to-end decoding is
        faster/slower too, while the evidence covers only the first token.
        With ITL unchanged, it must say only higher/lower TTFT.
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
        """Regression: when the alternative's headroom is lower while cost/latency are equal, it must not be miswritten as "similar profile"."""
        rec = _plan(replicas=2, estimated_capacity_headroom=0.4)
        worse = _plan(replicas=2, estimated_capacity_headroom=0.2)
        assert _describe_tradeoff(rec, worse) == "less headroom"

    def test_describe_tradeoff_mixed_latency_directions(self):
        """Regression: when TTFT is lower but ITL is higher, it must not be glossed over as "lower latency".

        The typical shape of an alternative with a larger batch limit is
        "lower TTFT (fewer queueing waves) but higher ITL (larger batches)":
        the old implementation compared TTFT only, so the alternatives table
        said "lower latency" — the opposite of the fact that decoding is slower
        per token; choosing by that line directly harms the decode SLO.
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
        """Control: when TTFT is identical and only ITL is worse, it must say higher ITL, not stay silent."""
        rec = _plan(replicas=2, estimated_p95_itl_ms=15.0)
        worse_itl = _plan(replicas=2, estimated_p95_itl_ms=45.0)
        assert _describe_tradeoff(rec, worse_itl) == "higher ITL"

    def test_describe_tradeoff_same_direction_latency(self):
        """Control: when TTFT and ITL move the same direction, keep the summary word lower/higher latency."""
        rec = _plan(
            replicas=2, estimated_p95_ttft_ms=400.0, estimated_p95_itl_ms=30.0
        )
        better = _plan(
            replicas=2, estimated_p95_ttft_ms=300.0, estimated_p95_itl_ms=15.0
        )
        assert _describe_tradeoff(rec, better) == "lower latency"


class TestReconcileReporter:
    """Reconcile report generation."""

    def test_current_deployment_shows_pp_and_pool_capacity(self):
        """Regression: Current Deployment must give PP and pool capacity, otherwise the total GPU count / scale-out ceiling cannot be accounted for.

        Total GPUs = replicas × TP × PP, and the scale_replicas ceiling is the
        smaller of "GPU budget / pool capacity". Previously only Replicas and
        TP were listed: readers could neither compute the current footprint
        nor tell whether a suggested scale-up fits in the pool.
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
        """Control: legacy artifacts without gpu_pool_capacity must not invent a capacity line."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={"status": "analyzed", "windows": 3},
            current_plan={"replicas": 1, "tensor_parallel": 1, "pipeline_parallel": 1},
        )
        report = generate_reconcile_report(result)
        assert "GPU Pool Capacity" not in report
        assert "- PP: 1" in report

    def test_no_data(self):
        """Regression: with no telemetry data, the report must not claim "within acceptable parameters" (a conclusion drawn from zero evidence)."""
        result = ReconcileResult(actions=[], analysis_summary={"status": "no_data"})
        report = generate_reconcile_report(result)
        assert "No telemetry data available" in report
        assert "Insufficient data" in report
        assert "within acceptable parameters" not in report

    def test_no_action_healthy_analysis(self):
        """Control: only with a normal analysis and no operations is the deployment described as within acceptable parameters."""
        result = ReconcileResult(
            actions=[], analysis_summary={"status": "analyzed", "windows": 5}
        )
        report = generate_reconcile_report(result)
        assert "No action needed" in report
        assert "Insufficient data" not in report

    def test_load_beyond_plan_suppresses_healthy_verdict(self):
        """Regression: when the observed load far exceeds the planning assumption, the report must not also say "within acceptable parameters".

        The plan's replica count / capacity headroom / latency estimates all
        derive from traffic.jsonl's rates. Previously scenario_2's report
        opened with "telemetry peaks at 5.50 req/s while the plan is sized for
        0.18 req/s (30×)", and the tail still printed
        "No action needed. Current deployment is within acceptable parameters."
        — restating "stale input" as "already tuned".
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
        """Regression: when a scale-up-direction signal exists in the same cycle, the report must say why scale-down was not proposed rather than vaguely claiming none was made."""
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
        """Regression: ratio 2.4 printed via ``:.0f`` would read "2× more", mismatching the adjacent
        1.20 req/s / 0.50 req/s and erasing the just-crossed-2x magnitude information.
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
        """Regression: with low rates, 0.004/0.002 printed via ``:.2f`` side by side as 0.00 vs 0.00 while claiming 2x."""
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
        """Regression: when OOMs happened only in older windows, the report must state the timing and must not claim "within acceptable parameters"."""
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
        """Regression: when the latest window's error rate crosses the line but the average does not, the report must not claim "within acceptable parameters"."""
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
        """Regression: 5.04% must not be rounded into "5%, above the 5% threshold".

        When the observed error rate is just above the 5% threshold, the old
        output pressed both the latest value and the threshold into ``5%``
        via :.0%, so the same sentence read "5% is above the 5% threshold" —
        self-contradictory; the average could be pressed to the threshold too.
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
        """Regression: error rate 5.004% against a 5% threshold was previously compressed into "5% over 5%" by two decimals."""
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
        """Regression: when the mean 5.0004% is just above the 5% threshold, it must not print as "Elevated (5%)".

        The threshold comparison already tolerates float error, but the report
        still displayed the mean with the default two decimals: 5.0004% was
        rounded to 5%. The text called 5% elevated while it exactly equals the
        5% health threshold, leaving readers unable to tell whether it is a
        violation or a tie. It now keeps precision as needed against the
        threshold.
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
        """Regression: when the mean 4.99996% is below the 5% threshold, it must not print as "stays at 5%".

        The rising wording says "the mean is only" to stress that the mean has
        not crossed the line; if 4.99996% was rounded to 5%, the same sentence
        would pair "stays at 5%" with "5% health threshold" — a tie contradiction
        implying the mean had crossed. It now displays 4.99996% against the
        threshold as the reference.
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
        """Regression: the remaining percentage displays in the report also used :.0% / :.1% truncation.

        Raw GPU/KV metrics, Elevated error rate (5.04% printed as 5.0%), KV
        unactionable and rising (90.04% printed as 90%), scale-down blocked by
        KV and capacity-headroom collapse could all round a just-crossed
        value into the threshold itself; they now all go through
        format_percent.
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
        """Regression: when actions exist in the same cycle, the report must not also say "no configuration change is justified".

        Measured: scenario_1 plan (sized for 0.50 req/s) with a 21 req/s peak and
        TTFT violated for 6 consecutive windows listed `adjust_max_num_seqs
        64 -> 38` while Unresolved Signals read "No configuration change is
        justified by this telemetry" — self-contradictory on one screen. The
        action indeed cannot fix "plan input out of date", but the wording must
        become "the action is computed on the stale baseline and is not a
        re-sizing".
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
        """Control: load beyond the plan and elevated error rate are two separate things and must be listed one by one."""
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
        # The error-rate note's "latency metrics are normal" premise is refuted by the stale plan
        assert "Latency and SLO metrics are within bounds" not in report

    def test_applied_thresholds_and_source_reported(self):
        """Regression: the report must state the effective thresholds and their source, otherwise the "SLO violated" verdict cannot be reviewed."""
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
        """Control: with no recorded thresholds (legacy artifacts / hand-built dicts), no fabricated threshold line."""
        result = ReconcileResult(
            actions=[], analysis_summary={"status": "analyzed", "windows": 3}
        )
        report = generate_reconcile_report(result)
        assert "SLO thresholds applied" not in report

    def test_default_slo_source_disclosed(self):
        """Regression: when the threshold comes from a built-in default it must be declared explicitly (never silently judged against assumed 800/45ms)."""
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
        # The values must come from the same constants in models/slo.py (this used to be a hand-copied 800/45)
        assert (
            f"(TTFT {DEFAULT_P95_TTFT_MS:g}ms / ITL {DEFAULT_P95_ITL_MS:g}ms)" in report
        )

    def test_snapshot_slo_source_not_warned(self):
        """Control: when the threshold comes from the plan snapshot / an explicit file, no built-in-default warning."""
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
        """Regression: thresholds not written in --slo must be labeled with their source (snapshot / built-in default), not counted as file declarations.

        Otherwise "source: explicit --slo file" presents an ITL inherited from
        the snapshot as a user declaration, and operators cannot tell whether
        a number should be obeyed.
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
        # The declared TTFT must not appear in the "not written" list
        assert "p95 TTFT 1500ms" not in report

    def test_assumed_snapshot_threshold_flagged_as_never_declared(self):
        """Regression: when a snapshot threshold is itself a built-in default, it must be marked "never declared".

        The plan stage already warned "slo.yaml does not declare P95 ITL", but if
        reconcile only writes "source: plan snapshot", 45ms reads like a
        user-declared target, and the ITL violation verdict and scale-up
        recommendation derived from it may be wrong.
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
        # The TTFT truly declared in the snapshot's slo.yaml must not be named
        assert "p95 TTFT 800ms (built-in default" not in report
        # A snapshot still exists, so no "no SLO information at all" warning
        assert "SLO thresholds unknown" not in report

    def test_partial_explicit_over_assumed_snapshot_warns(self):
        """Regression: when --slo inherits a built-in default, the note must not be weakened to "write it to override".

        This plan's ITL snapshot value was never declared by anyone; writing
        only "not set by --slo" makes operators believe copying it into --slo is
        the fix, while what actually needs doing is completing slo.yaml and
        re-running plan.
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
        """Regression: a snapshot_assumed non-latency constraint must not escalate a snapshot-inherited declared threshold into a warning.

        The plan's slo.yaml explicitly wrote TTFT/ITL but not maximum_gpu_count
        and friends, so those fields are snapshot_assumed in the snapshot. When
        reconcile covers TTFT via --slo, the inherited ITL's source is snapshot
        (a real user declaration), but the old implementation iterated all
        fields, saw maximum_gpu_count=snapshot_assumed, and escalated to the
        "built-in default never declared; complete slo.yaml and re-run plan"
        ⚠️ warning, contradicting the plain ℹ️ note the terminal showed in the
        same cycle.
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
        # Control: when the inherited list really contains snapshot_assumed, the escalation must still fire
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
        """With no snapshot, the inherited value is a built-in default nobody declared; the source must still be stated."""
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
        """Regression: when a trigger signal fired but was suppressed by the cooldown, the report must not claim "within acceptable parameters".

        Otherwise the same SLO-violating telemetry reads as a healthy deployment
        on the second reconcile.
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
        """Regression: the cooldown disclosure must include the suppressed suggestion's content (action and parameter change).

        Saying only "a signal was suppressed" without naming it leaves
        operators unable to decide whether the same change should be applied
        manually ahead of schedule.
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
        """Regression: the cooldown disclosure must include the trigger reason (the suppressed action's reason).

        Unlike TTFT/ITL, OOM has no pending_* fallback disclosure: once the
        action is suppressed, the summary shows only one line "OOM events: 12"
        and the body only "a signal fired once". Readers cannot tell whether
        the trigger was OOM (switch pools manually now) or an ordinary
        scale-down (safe to wait), so they cannot judge whether to act manually
        in advance.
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
        """Control: when the summary lacks reason (legacy caller), no dangling "Trigger: ." fragment."""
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
        """Regression: with normal latency but an elevated error rate, the report must not claim "within acceptable parameters".

        Reporting a healthy deployment while 37% of requests fail misleads
        operators into abandoning investigation.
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
        """Regression: when actions exist in the same cycle, an elevated error rate was swallowed whole by the ``not actions`` guard.

        Actions only target latency/SLO signals; a 37% failure rate is not fixed
        by this adjustment, so the report must list the unresolved signal
        separately and state that the action does not cover it.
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
        # With actions the "latency metrics are normal" premise fails
        assert "Latency and SLO metrics are within bounds" not in report

    def test_elevated_error_rate_with_kv_action_does_not_claim_latency_action(self):
        """Regression: when this cycle's action is a KV dtype switch, the report must not say the action addresses the latency/SLO signal.

        The old wording always wrote "action above only addresses the
        latency/SLO signal", but the trigger was high KV with no latency
        violation in the same batch — readers would assume a latency SLO problem
        exists, while the actually handled/unhandled signals are described
        backwards.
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
        """Regression: when the value just crosses / sits just under the 90% watermark, the text must not display the threshold itself.

        - No automated remedy: mean 0.90000001 previously printed "KV ...
          high (90%)", reading as if 90% itself were high;
        - Just crossed: latest 0.90000001 previously printed "90%" while
          claiming it had crossed the watermark, and mean 0.89999999 also
          printed "90%" while claiming it had not yet become sustained-high —
          two contradictory sentences on one screen.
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
        """Regression: when a low-load scale-down is blocked by KV, a just-crossed value must not display as the 90% threshold."""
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
        """Regression: KV high but the effective dtype already has the lowest overhead — no "acceptable" claim."""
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
        """Regression: GPU low but already a single replica — no "acceptable" claim."""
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
        """Regression: when the plan itself exceeds the GPU limit, no "No action needed / acceptable" verdict."""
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
        """Regression: with OOM / high KV in the same cycle, no "move to a smaller/cheaper pool" advice.

        Measured report with 12 OOMs, 10% GPU utilization and 1 replica: Action
        1's rationale was a larger-memory GPU pool while Unresolved Signals
        wrote a smaller/cheaper GPU pool — two opposite pool-move advices on one
        screen.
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
        """Regression: a historical OOM that has long recovered must not rewrite the low-utilization note into "this cycle shows memory pressure".

        Measured: 20 windows with 2 OOMs only in window 3 (none in the recent 5),
        10% GPU utilization and 1 replica — the decision side already
        classified it as oom_historical and wrote "no OOM in the recent 5
        windows, no config change on that basis this cycle", yet the old output
        layer judged "memory pressure exists" from the cumulative total_oom,
        so the same report said "no recent OOM" and "memory pressure exists" at
        once.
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
        """Regression: when the latest window's KV crossed the line, the low-utilization note must not suggest a smaller pool.

        1 replica, persistently low GPU, KV 92% in the latest window but 66%
        on average: the decision side sets both low_util_unactionable and
        kv_high_rising, and the report said "lower max_num_seqs or move to a
        larger-memory pool if needed" while also saying "move to a
        smaller/cheaper pool manually". Two opposite pool-move advices cannot
        share one screen.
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
        """Regression: when switching to fp8 is blocked by the quality constraint, decision_log must disclose it instead of staying silent.

        After the block, reconcile performed zero operations, yet the output
        layer still wrote "No action needed / within acceptable parameters" —
        an active capacity signal misreported as healthy.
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
        """Regression: when both unactionable flags are set, both notes must be emitted.

        The old reporter chained them with elif: "KV full and already a single
        replica" is a simultaneously valid case, but only the KV note came
        out and the low-utilization / cost signal was silently dropped (the CLI
        prints both) — the archived decision_log.md disagreed with the terminal.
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
        # Both signals coexisting means memory pressure exists: the cost note
        # uses the "moving to a smaller pool is not advisable" wording instead of
        # advising the opposite move (the KV note already suggests a larger pool).
        assert "memory pressure" in report
        assert "evaluate a smaller/cheaper GPU pool manually" not in report

    def test_error_rate_does_not_mask_kv_unactionable(self):
        """Regression: elevated error rate and unactionable KV high can hold simultaneously; both notes must be emitted.

        The elif chain previously swallowed the whole KV capacity risk: with
        error rate 37% and KV at 92% with no automated relief, decision_log.md
        never showed "KV at 92% with no automated relief" — the same bug the CLI
        had before its fix.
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
        """Regression: elevated error rate + a below-threshold TTFT violation — no "latency metrics are normal".

        The error-rate note previously asserted ``Latency and SLO metrics are
        within bounds`` unconditionally, while the same telemetry had TTFT
        exceeding the SLO for 2 consecutive windows (below the 3-window
        threshold, hence no action) — the two paragraphs contradicted each other.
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
        # The premise fails, so "latency metrics are within bounds" must not appear
        assert "Latency and SLO metrics are within bounds" not in report
        assert "other unresolved signals are listed in this report" in report

    def test_elevated_error_rate_alone_keeps_latency_healthy_wording(self):
        """Control: elevated error rate with no other signal keeps the useful "latency metrics are normal" judgment."""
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
        """Regression: when the suppressed action came from TTFT, the ITL paragraph must not claim it is the needed change.

        With both latency metrics violated, the TTFT/ITL elif chain produced
        only a TTFT candidate (e.g. lower concurrency). The old report let the
        ITL paragraph write "The change this breach needs is the suppressed
        suggestion above (adjust_max_num_seqs)" — mis-attributing the TTFT-sized
        lower-concurrency to the ITL breach. The needed-change assertion is now
        only made when the suppressed action's origin matches the metric.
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
        """Regression: with actions suppressed by the cooldown, the elevated-error-rate note must still be emitted."""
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
        """Verify: nested metrics missing fields fall back through .get() without KeyError."""
        analysis = {
            "status": "analyzed",
            "windows": 3,
            "ttft": {"max": 900, "trend": "stable"},  # missing avg
            "errors": {},  # missing all fields
        }
        result = ReconcileResult(actions=[], analysis_summary=analysis)
        report = generate_reconcile_report(result)
        assert "Windows analyzed: 3" in report
        assert "OOM events: 0" in report

    def test_unknown_trend_surfaced_with_note(self):
        """Regression: with too few windows the report writes trend=unknown and explains why, instead of falling back to stable."""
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
        """Regression: with no trend field in the analysis dict, fall back to unknown, never stable."""
        analysis = {
            "status": "analyzed",
            "windows": 5,
            "ttft": {"avg": 900, "max": 900},
        }
        result = ReconcileResult(actions=[], analysis_summary=analysis)
        report = generate_reconcile_report(result)
        assert "trend=unknown" in report

    def test_change_gpu_pool_empty_target(self):
        """Regression: with change_gpu_pool's to_value empty (target pool requires manual selection), the report must not render a seemingly broken "from A to (empty)" change description.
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
    """Regression: the confidence tier must match ProfileLookup's source/confidence one-to-one.

    The report wording and the CLI summary share this mapping: with each side
    keeping its own 0.8/0.6/0.4, changing a threshold would inevitably miss one
    copy and the terminal and report would assign different tiers to the same
    plan.
    """
    assert confidence_level(1.0) == "exact"  # exact match
    assert confidence_level(0.7) == "interpolated"  # same-GPU interpolation
    assert confidence_level(0.5) == "scaled"  # cross-GPU scaling
    assert confidence_level(0.3) == "default"  # conservative default
    # Boundary values fall into the higher tier so 0.8/0.6/0.4 never land on the lower one
    assert confidence_level(0.8) == "exact"
    assert confidence_level(0.6) == "interpolated"
    assert confidence_level(0.4) == "scaled"


class TestMultiPoolAdvisoryRendering:
    """The multi-pool placement advisory section of the plan report."""

    def _render_with_placement(self, placement: dict) -> str:
        from autopilot.reporter.plan_reporter import generate_plan_report as _gen

        result = PlanResult(
            recommended=_plan(),
            alternatives=[],
            memory_details={},
            multi_pool_placement=placement,
        )
        return _gen(result, _workload(), _slo(), _model(), _backends())

    def test_advisory_lists_pool_split(self):
        report = self._render_with_placement(
            {
                "placements": [
                    {"pool_id": "pool-a", "replicas": 4},
                    {"pool_id": "pool-b", "replicas": 3},
                ],
                "caveat": "cross-pool latency overhead is not modeled",
            }
        )
        assert "## Multi-Pool Placement Advisory" in report
        assert "`pool-a`: 4 replica(s)" in report
        assert "`pool-b`: 3 replica(s)" in report
        assert "cross-pool latency overhead is not modeled" in report
        assert "Still short" not in report

    def test_advisory_discloses_shortfall(self):
        report = self._render_with_placement(
            {
                "placements": [{"pool_id": "pool-a", "replicas": 4}],
                "shortfall": 2,
                "caveat": "cross-pool latency overhead is not modeled",
            }
        )
        assert "Still short 2 replica(s)" in report

    def test_no_advisory_no_section(self):
        report = self._render_with_placement(None)
        assert "Multi-Pool Placement Advisory" not in report


class TestFormattingRateFallbacks:
    """format_rate: tiny non-zero rates must not display as 0.00."""

    def test_sub_hundredths_rate_keeps_significant_digits(self):
        from autopilot.formatting import format_rate

        # 0.004 would round to "0.00"; the six-significant-digit branch covers it
        assert format_rate(0.004) == "0.004"
        # below 1e-4 the .15f + strip branch renders it faithfully
        assert format_rate(0.00005) == "0.00005"
        # control: normal rates keep two decimals
        assert format_rate(1.5) == "1.50"
        assert format_rate(0.0) == "0.00"

    def test_format_number_contrast_fallback_is_stable(self):
        """Distinct floats that render identically at every contrast precision
        (beyond float64's representable digits) fall through to the
        max-decimal render without crashing."""
        from autopilot.formatting import format_number

        assert format_number(1e17 + 1.0, reference=1e17) == "100000000000000000"


class TestMetricsExporterValueGuard:
    def test_non_numeric_sample_rejected(self):
        from autopilot.reporter.metrics_exporter import _fmt_value

        with pytest.raises(TypeError, match="Non-numeric sample"):
            _fmt_value("0.5")
        with pytest.raises(TypeError, match="Non-numeric sample"):
            _fmt_value(True)


class TestReconcileDisclosureNotes:
    """Unresolved-signal disclosures that only trigger via decision-engine flags."""

    def test_predictive_scale_up_blocked_note_renders_details(self):
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 5,
                "predictive_scale_up_blocked": {
                    "latest_ttft_ms": 700,
                    "ttft_slo_ms": 800,
                    "queue_trend": "increasing",
                    "replicas": 2,
                    "gpus_per_replica": 4,
                    "next_total_gpus": 12,
                },
            },
            current_plan={"replicas": 2, "tensor_parallel": 4, "pipeline_parallel": 1},
        )
        report = generate_reconcile_report(result)
        assert "**Predictive scale-up blocked.**" in report
        assert "87.5% of the 800ms budget" in report
        assert "would need 12 GPUs" in report

    def test_gpu_headroom_blocked_note_uses_headroom_wording(self):
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 5,
                "predictive_scale_up_blocked": {
                    "trigger": "headroom",
                    "gpu_utilization": 0.80,
                    "replicas": 2,
                    "gpus_per_replica": 4,
                    "next_total_gpus": 12,
                },
            },
            current_plan={"replicas": 2, "tensor_parallel": 4, "pipeline_parallel": 1},
        )
        report = generate_reconcile_report(result)
        assert "**GPU headroom scale-up blocked.**" in report
        assert "3-window average GPU utilization" in report
        assert "would need 12 GPUs" in report
        assert "Predictive scale-up blocked" not in report

    def test_predictive_note_absent_without_block(self):
        result = ReconcileResult(
            actions=[],
            analysis_summary={"status": "analyzed", "windows": 5},
        )
        report = generate_reconcile_report(result)
        assert "Predictive scale-up blocked" not in report

    def test_low_util_at_scale_to_zero_floor_discloses(self):
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 6,
                "low_util_unactionable": True,
                "low_util_floor_replicas": 0,
            },
        )
        report = generate_reconcile_report(result)
        assert "already at the declared minimum of 0 replicas" in report
        assert "not a statement that the deployment is healthy" in report

    def test_scale_down_blocked_by_kv_without_projection_discloses(self):
        """Single replica + declared scale-to-zero: no amplification projection
        exists; the note must say the only step left stops serving."""
        result = ReconcileResult(
            actions=[],
            analysis_summary={
                "status": "analyzed",
                "windows": 6,
                "low_util_blocked_by_kv": {
                    "windows": 4,
                    "latest_kv": 0.92,
                    "avg_kv": 0.90,
                    "projected_kv": None,
                },
            },
        )
        report = generate_reconcile_report(result)
        assert "Scale-down suppressed by KV cache pressure" in report
        assert "92%" in report
