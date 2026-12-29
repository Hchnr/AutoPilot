"""Candidate plan generator tests."""

import logging

import pytest

from autopilot.estimator.memory import MemoryEstimator
from autopilot.estimator.profile_lookup import ProfileLookup
from autopilot.models import (
    BackendsConfig,
    ClusterSpec,
    GpuPool,
    ModelSpec,
    SloConfig,
    SloConstraints,
    SloObjective,
    WorkloadSummary,
)
from autopilot.planner.candidate_generator import (
    _decide_max_num_seqs,
    _decide_prefill_chunk_size,
    _decide_prefix_cache,
    _fit_max_num_seqs,
    generate_candidates,
)
from autopilot.planner.scorer import score_and_rank


def _backends_without_chunked_prefill() -> BackendsConfig:
    """A TensorRT-LLM-like backend: does not support chunked prefill."""
    return BackendsConfig.from_dict(
        {
            "backends": {
                "vllm": {
                    "supported_precisions": ["bf16", "fp8"],
                    "supported_kv_cache_dtypes": ["auto", "fp8"],
                    "tp_values": [1, 2, 4, 8],
                    "pp_values": [1, 2],
                    "features": {"prefix_cache": True, "chunked_prefill": False},
                }
            }
        }
    )


@pytest.fixture
def model():
    return ModelSpec(
        name="qwen3-32b",
        architecture="decoder_only",
        parameter_count="32B",
        num_layers=64,
        hidden_size=5120,
        num_attention_heads=40,
        num_kv_heads=8,
        supported_precisions=["bf16", "fp8"],
        max_model_len=32768,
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
            GpuPool(
                id="l40s",
                gpu_type="L40S-48GB",
                count=16,
                memory_gb=48,
                topology="pcie",
                hourly_cost_per_gpu=1.5,
            ),
        ]
    )


@pytest.fixture
def backends():
    return BackendsConfig.from_dict(
        {
            "backends": {
                "vllm": {
                    "supported_precisions": ["bf16", "fp8"],
                    "supported_kv_cache_dtypes": ["auto", "fp8"],
                    "tp_values": [1, 2, 4, 8],
                    "pp_values": [1, 2],
                    "features": {"prefix_cache": True, "chunked_prefill": True},
                }
            }
        }
    )


@pytest.fixture
def workload():
    return WorkloadSummary(
        input_tokens_p50=2000,
        input_tokens_p90=4000,
        input_tokens_p99=6000,
        output_tokens_p50=300,
        output_tokens_p90=600,
        output_tokens_p99=1000,
        avg_rps=10.0,
        peak_rps=20.0,
        burst_ratio=2.0,
        prefix_reuse_rate=0.8,
        total_requests=500,
        requests_with_prefix=400,
        estimated_concurrency=8.0,
        is_prefill_heavy=True,
        is_latency_sensitive=True,
        has_time_pattern=True,
        peak_window_rps=20.0,
        valley_window_rps=5.0,
    )


@pytest.fixture
def slo():
    return SloConfig(
        objective=SloObjective(primary="minimize_hourly_cost"),
        constraints=SloConstraints(p95_ttft_ms=800, p95_itl_ms=45, maximum_gpu_count=8),
    )


class TestCandidateGenerator:
    """Candidate generator test suite."""

    def test_generates_candidates(self, model, cluster, backends, workload, slo):
        """Verify: candidates can be generated."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        assert len(candidates) > 0

    def test_gpu_pool_capacity_recorded(self, model, cluster, backends, workload, slo):
        """Verify: candidates record the owning GPU pool's available cards (the physical cap for reconcile scale-out)."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        pools = {pool.id: pool.count for pool in cluster.gpu_pools}
        assert candidates
        for c in candidates:
            assert c.gpu_pool_capacity == pools[c.gpu_pool]

    def test_kv_sizing_context_recorded(self, model, cluster, backends, workload, slo):
        """Verify: the plan records the per-sequence context length used for KV/peak memory estimation.

        Memory is reserved for the trace's P99 context (input_p99 + output_p99
        = 7000) rather than max_model_len. Without this number in the plan, the
        artifact can only give "bytes per token"; readers cannot tell which
        request length "peak memory X GB" corresponds to, nor see how long
        requests would eat into that headroom.
        """
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        assert candidates
        for c in candidates:
            assert c.kv_sizing_context_tokens == 7000

    def test_kv_sizing_context_capped_at_model_window(
        self, model, cluster, backends, workload, slo
    ):
        """Verify: when the P99 context exceeds max_model_len, the window length is recorded (never an over-window value)."""
        short_model = model.model_copy(update={"max_model_len": 8192})
        long_workload = workload.model_copy(
            update={"input_tokens_p99": 30000, "output_tokens_p99": 5000}
        )
        candidates = generate_candidates(
            short_model,
            cluster,
            backends,
            long_workload,
            MemoryEstimator(model=short_model),
            slo,
        )
        assert candidates
        for c in candidates:
            assert c.kv_sizing_context_tokens == 8192

    def test_unknown_gpu_warns_for_fp8_kv_cache_without_fp8_weights(
        self, model, cluster, backends, workload, slo, caplog
    ):
        """Regression: unknown GPUs only warn for fp8 weights; bf16 weights + fp8 KV passed silently.

        fp8 KV cache has the same sm_89 requirement as fp8 weights: known
        sm_80 gets pruned, and for unlisted models the policy is "don't guess,
        warn once and continue". Previously the warning only fired when
        precision == "fp8"; with a bf16-only model, the terminal showed nothing
        and users had no idea fp8 KV support was unverified.
        """
        bf16_model = model.model_copy(update={"supported_precisions": ["bf16"]})
        unknown_pool = cluster.gpu_pools[0].model_copy(
            update={"gpu_type": "MI300X-192GB"}
        )
        unknown_cluster = cluster.model_copy(update={"gpu_pools": [unknown_pool]})
        with caplog.at_level(logging.WARNING):
            candidates = generate_candidates(
                bf16_model,
                unknown_cluster,
                backends,
                workload,
                MemoryEstimator(model=bf16_model),
                slo,
            )
        assert any(
            c.precision == "bf16" and c.kv_cache_dtype == "fp8" for c in candidates
        )
        warnings = [r for r in caplog.records if "not verified" in r.getMessage()]
        assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
        assert "fp8 KV cache" in warnings[0].getMessage()

        # Control: a known architecture (H800) must not trigger the unknown-model warning
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            generate_candidates(
                bf16_model,
                cluster.model_copy(update={"gpu_pools": [cluster.gpu_pools[0]]}),
                backends,
                workload,
                MemoryEstimator(model=bf16_model),
                slo,
            )
        assert not [r for r in caplog.records if "not verified" in r.getMessage()]

    def test_unknown_gpu_warns_for_both_fp8_weight_and_kv_aspects(
        self, model, cluster, backends, workload, slo, caplog
    ):
        """Regression: an unknown GPU hitting both fp8 weights and fp8 KV must warn for both aspects.

        The dedup key was previously gpu_type only: when the model declared
        both bf16/fp8 and the backend supported fp8 KV, whichever warning fired
        first suppressed the other, so users assumed only one aspect was
        unverified. Deduplicating by (gpu_type, aspect) warns once per aspect,
        while the same aspect across multiple tp/pp/kv combinations does not
        flood the output.
        """
        unknown_pool = cluster.gpu_pools[0].model_copy(
            update={"gpu_type": "MI300X-192GB"}
        )
        unknown_cluster = cluster.model_copy(update={"gpu_pools": [unknown_pool]})
        with caplog.at_level(logging.WARNING):
            generate_candidates(
                model,
                unknown_cluster,
                backends,
                workload,
                MemoryEstimator(model=model),
                slo,
            )
        warnings = [
            r.getMessage() for r in caplog.records if "not verified" in r.getMessage()
        ]
        assert len(warnings) == 2, warnings
        assert any("fp8 weight precision" in m for m in warnings)
        assert any("fp8 KV cache" in m for m in warnings)

        # Control: a known architecture (H800) must not trigger the unknown-model warning
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            generate_candidates(
                model,
                cluster,
                backends,
                workload,
                MemoryEstimator(model=model),
                slo,
            )
        assert not [r for r in caplog.records if "not verified" in r.getMessage()]

    def test_tp_divides_kv_heads(self, model, cluster, backends, workload, slo):
        """Verify: TP must divide num_kv_heads."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        for c in candidates:
            assert model.num_kv_heads % c.tensor_parallel == 0

    def test_gpu_count_constraint(self, model, cluster, backends, workload, slo):
        """Verify: total GPU count does not exceed the constraint."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        for c in candidates:
            total_gpus = c.replicas * c.tensor_parallel * c.pipeline_parallel
            assert total_gpus <= slo.constraints.maximum_gpu_count

    def test_infeasible_memory_excluded(self, model, cluster, backends, workload, slo):
        """Verify: configurations that do not fit in memory are excluded."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        # bf16 tp=1 is infeasible on L40S-48GB
        for c in candidates:
            if (
                c.gpu_pool == "l40s"
                and c.precision == "bf16"
                and c.tensor_parallel == 1
            ):
                pytest.fail("Infeasible plan not filtered: L40S bf16 tp=1")

    def test_pp_divides_layers(self, model, cluster, backends, workload, slo):
        """Verify: PP must divide the layer count."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        for c in candidates:
            assert model.num_layers % c.pipeline_parallel == 0

    def test_prefix_cache_influenced_by_workload(self, model, cluster, backends, slo):
        """Verify: the prefix_cache decision is influenced by the workload."""
        estimator = MemoryEstimator(model=model)

        # High prefix reuse
        high_prefix = WorkloadSummary(
            input_tokens_p50=2000,
            input_tokens_p90=4000,
            input_tokens_p99=6000,
            output_tokens_p50=300,
            output_tokens_p90=600,
            output_tokens_p99=1000,
            avg_rps=10.0,
            peak_rps=20.0,
            burst_ratio=2.0,
            prefix_reuse_rate=0.8,
            total_requests=500,
            requests_with_prefix=400,
            estimated_concurrency=8.0,
            is_prefill_heavy=True,
            is_latency_sensitive=True,
            has_time_pattern=False,
        )
        candidates_high = generate_candidates(
            model, cluster, backends, high_prefix, estimator, slo
        )
        has_prefix_cache = any(c.enable_prefix_cache for c in candidates_high)
        assert has_prefix_cache, "high-reuse scenario should have plans with prefix cache enabled"

        # Low prefix reuse
        low_prefix = WorkloadSummary(
            input_tokens_p50=200,
            input_tokens_p90=500,
            input_tokens_p99=800,
            output_tokens_p50=1500,
            output_tokens_p90=2500,
            output_tokens_p99=3500,
            avg_rps=5.0,
            peak_rps=8.0,
            burst_ratio=1.6,
            prefix_reuse_rate=0.05,
            total_requests=300,
            requests_with_prefix=10,
            estimated_concurrency=5.0,
            is_prefill_heavy=False,
            is_latency_sensitive=False,
            has_time_pattern=False,
        )
        candidates_low = generate_candidates(
            model, cluster, backends, low_prefix, estimator, slo
        )
        all_no_cache = all(not c.enable_prefix_cache for c in candidates_low)
        assert all_no_cache, "low-reuse scenario should not enable prefix cache"

    def test_prefix_cache_exactly_thirty_percent_reuse_stays_disabled(
        self, workload
    ):
        """Regression: a reuse rate mathematically exactly 30% (1 - 7/10 = 0.30000000000000004) was
        once judged compliant by a strict ``>`` and enabled Prefix Cache, violating "must be >30%";
        coverage of exactly 30% under the same interpretation was correctly disabled. Both metrics
        must agree at the same threshold boundary.
        """
        boundary_reuse = workload.model_copy(
            update={
                "total_requests": 20,
                "requests_with_prefix": 10,
                "prefix_reuse_rate": 1.0 - 7 / 10,
            }
        )
        assert not _decide_prefix_cache(boundary_reuse)

        above_reuse = workload.model_copy(
            update={
                "total_requests": 20,
                "requests_with_prefix": 10,
                "prefix_reuse_rate": 1.0 - 6 / 10,
            }
        )
        assert _decide_prefix_cache(above_reuse)

        boundary_coverage = workload.model_copy(
            update={
                "total_requests": 10,
                "requests_with_prefix": 3,
                "prefix_reuse_rate": 0.9,
            }
        )
        assert not _decide_prefix_cache(boundary_coverage)

        above_coverage = workload.model_copy(
            update={
                "total_requests": 100,
                "requests_with_prefix": 31,
                "prefix_reuse_rate": 0.9,
            }
        )
        assert _decide_prefix_cache(above_coverage)

    def test_total_gpu_count(self, model, cluster, backends, workload, slo):
        """Verify: TP x PP x Replicas = the plan's total GPU count."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        for c in candidates:
            total_gpus = c.tensor_parallel * c.pipeline_parallel * c.replicas
            assert total_gpus >= 1
            # Total GPU count cannot exceed the owning pool's available cards
            pool = next(p for p in cluster.gpu_pools if p.id == c.gpu_pool)
            assert total_gpus <= pool.count

    def test_replicas_scale_with_load(self, model, cluster, backends, slo):
        """Verify: higher traffic requires more replicas."""
        estimator = MemoryEstimator(model=model)

        low_load = WorkloadSummary(
            input_tokens_p50=1000,
            input_tokens_p90=2000,
            input_tokens_p99=3000,
            output_tokens_p50=200,
            output_tokens_p90=400,
            output_tokens_p99=600,
            avg_rps=2.0,
            peak_rps=3.0,
            burst_ratio=1.5,
            prefix_reuse_rate=0.0,
            total_requests=100,
            requests_with_prefix=0,
            estimated_concurrency=2.0,
            is_prefill_heavy=True,
            is_latency_sensitive=True,
            has_time_pattern=False,
        )
        high_load = WorkloadSummary(
            input_tokens_p50=1000,
            input_tokens_p90=2000,
            input_tokens_p99=3000,
            output_tokens_p50=200,
            output_tokens_p90=400,
            output_tokens_p99=600,
            avg_rps=50.0,
            peak_rps=80.0,
            burst_ratio=1.6,
            prefix_reuse_rate=0.0,
            total_requests=3000,
            requests_with_prefix=0,
            estimated_concurrency=40.0,
            is_prefill_heavy=True,
            is_latency_sensitive=True,
            has_time_pattern=False,
        )
        candidates_low = generate_candidates(
            model, cluster, backends, low_load, estimator, slo
        )
        candidates_high = generate_candidates(
            model, cluster, backends, high_load, estimator, slo
        )

        max_replicas_low = (
            max(c.replicas for c in candidates_low) if candidates_low else 1
        )
        max_replicas_high = (
            max(c.replicas for c in candidates_high) if candidates_high else 1
        )
        assert max_replicas_high >= max_replicas_low


class TestReplicasSizedByCapacityDemand:
    """Replica count must satisfy both the "concurrency" and "capacity headroom" interpretations.

    Regression: ``_estimate_replicas`` only estimated by concurrency, while the
    scoring stage judges capacity headroom by throughput. For long-input,
    low-concurrency, short-output workloads, concurrency requires only 1
    replica, yet one replica's prefill throughput cannot reach
    ``minimum_capacity_headroom``; that combination was eliminated outright at
    scoring, ultimately reporting "cannot generate any feasible deployment
    plan" or falling back to a worse-scoring combination.
    """

    @pytest.fixture
    def long_input_low_concurrency(self):
        return WorkloadSummary(
            input_tokens_p50=4000,
            input_tokens_p90=4000,
            input_tokens_p99=4200,
            output_tokens_p50=25,
            output_tokens_p90=30,
            output_tokens_p99=30,
            avg_rps=6.0,
            peak_rps=6.0,
            burst_ratio=1.0,
            prefix_reuse_rate=0.0,
            total_requests=7200,
            requests_with_prefix=0,
            estimated_concurrency=8.0,
            is_prefill_heavy=True,
            is_latency_sensitive=True,
            has_time_pattern=False,
        )

    @pytest.fixture
    def measured_profiles(self):
        from autopilot.models import ProfilesConfig, RuntimeProfile

        return ProfilesConfig(
            profiles=[
                # prefill 24000 tok/s: a single replica just barely cannot hold 6 rps x 4000 tokens
                RuntimeProfile(
                    gpu_type="H800-80GB",
                    backend="vllm",
                    precision="bf16",
                    tp=4,
                    maximum_prefill_tokens_per_second=24000,
                    maximum_decode_tokens_per_second=3600,
                    base_ttft_ms=150,
                    base_itl_ms=18,
                    runtime_memory_overhead_gb=7,
                    communication_penalty={"nvlink": 1.0, "pcie": 1.35},
                )
            ]
        )

    def test_replicas_sized_to_satisfy_capacity_headroom(
        self,
        model,
        cluster,
        backends,
        slo,
        long_input_low_concurrency,
        measured_profiles,
    ):
        candidates = generate_candidates(
            model,
            cluster,
            backends,
            long_input_low_concurrency,
            MemoryEstimator(model=model),
            slo,
            ProfileLookup(profiles=measured_profiles),
        )
        targets = [
            c
            for c in candidates
            if c.gpu_pool == "h800"
            and c.backend == "vllm"
            and c.precision == "bf16"
            and c.tensor_parallel == 4
            and c.pipeline_parallel == 1
        ]
        assert targets, "TP=4 PP=1 should have candidates on 8xH800"
        # At most 2 TP=4 replicas in the pool; demand 6rps x 4000tok / (24000 x 0.8) = 1.25 -> 2 replicas
        for c in targets:
            assert c.replicas == 2, (
                f"the capacity interpretation requires 2 replicas, got {c.replicas}: "
                "a single replica's capacity headroom is negative and would be eliminated at scoring"
            )

    @pytest.mark.parametrize(("pool_size", "budget"), [(8, 8), (8, 7), (7, 8)])
    def test_default_profile_sizes_to_capacity_within_limits(
        self,
        model,
        cluster,
        backends,
        slo,
        long_input_low_concurrency,
        unmatched_profiles,
        pool_size,
        budget,
    ):
        """Two replicas can pass on default estimates, if both limits allow them."""
        cluster.gpu_pools[0].count = pool_size
        slo.constraints.maximum_gpu_count = budget
        slo.constraints.p95_ttft_ms = 2000
        workload = long_input_low_concurrency.model_copy(
            update={"avg_rps": 2.0, "peak_rps": 2.0}
        )
        lookup = ProfileLookup(profiles=unmatched_profiles)
        candidates = generate_candidates(
            model,
            cluster,
            backends,
            workload,
            MemoryEstimator(model=model),
            slo,
            lookup,
        )
        targets = [
            c
            for c in candidates
            if c.gpu_pool == "h800"
            and c.backend == "vllm"
            and c.precision == "bf16"
            and c.tensor_parallel == 4
            and c.pipeline_parallel == 1
            and c.kv_cache_dtype == "auto"
        ]
        (target,) = targets
        assert target.replicas == min(pool_size, budget) // 4
        ranked = score_and_rank(targets, workload, slo, lookup, cluster)
        if pool_size == budget == 8:
            assert ranked[0].confidence == 0.3
            assert ranked[0].estimated_capacity_headroom == pytest.approx(0.20)
            assert ranked[0].estimated_hourly_cost == pytest.approx(28.0)
        else:
            assert ranked == []

    def test_headroom_close_to_one_requires_proportional_replicas(
        self, long_input_low_concurrency, measured_profiles
    ):
        """The closer headroom is to 100%, the more replicas are back-derived from throughput (1.0 is already rejected at the SLO model layer)."""
        from autopilot.estimator.profile_lookup import ProfileLookupResult
        from autopilot.planner.candidate_generator import _required_replicas_by_capacity

        result = ProfileLookupResult(
            profile=measured_profiles.profiles[0], source="exact", confidence=1.0
        )
        # prefill demand 6 rps x 4000 tokens = 24000 tok/s, exactly equal to a single replica's capability
        assert (
            _required_replicas_by_capacity(result, long_input_low_concurrency, 0.2) == 2
        )
        assert (
            _required_replicas_by_capacity(result, long_input_low_concurrency, 0.75)
            == 4
        )

    def test_integer_capacity_boundary_does_not_add_extra_replica(
        self, model, cluster, backends
    ):
        """Regression: when the capacity-derived replica count is exactly an integer, float error must not buy an extra replica.

        decode demand 25.2 rps x 300 tokens = 7560 tok/s, single-replica
        capability 3600, min_headroom=0.3; mathematically 2.1 / 0.7 = 3 replicas
        exactly meets it, but the float computation gives 3.0000000000000004
        and the old implementation ceil'ed to 4 replicas (cost +33%).
        """
        from autopilot.models import ProfilesConfig, RuntimeProfile

        profiles = ProfilesConfig(
            profiles=[
                RuntimeProfile(
                    gpu_type="H800-80GB",
                    backend="vllm",
                    precision="bf16",
                    tp=2,
                    maximum_prefill_tokens_per_second=24000,
                    maximum_decode_tokens_per_second=3600,
                    base_ttft_ms=150,
                    base_itl_ms=18,
                )
            ]
        )
        base_workload = WorkloadSummary(
            input_tokens_p50=300,
            input_tokens_p90=300,
            input_tokens_p99=400,
            output_tokens_p50=300,
            output_tokens_p90=400,
            output_tokens_p99=500,
            avg_rps=25.2,
            peak_rps=25.2,
            burst_ratio=1.0,
            prefix_reuse_rate=0.7,
            total_requests=500,
            requests_with_prefix=400,
            estimated_concurrency=8.0,
            is_prefill_heavy=False,
            is_latency_sensitive=True,
            has_time_pattern=False,
        )
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=800,
                p95_itl_ms=45,
                minimum_capacity_headroom=0.3,
                maximum_gpu_count=8,
            ),
        )
        lookup = ProfileLookup(profiles=profiles)

        def target_replicas(workload: WorkloadSummary) -> int:
            candidates = generate_candidates(
                model,
                cluster,
                backends,
                workload,
                MemoryEstimator(model=model),
                slo,
                lookup,
            )
            targets = [
                c
                for c in candidates
                if c.gpu_pool == "h800"
                and c.backend == "vllm"
                and c.precision == "bf16"
                and c.tensor_parallel == 2
                and c.pipeline_parallel == 1
            ]
            assert targets
            return targets[0].replicas

        assert target_replicas(base_workload) == 3

        # Control: demand raised slightly to 25.3 rps; theoretically 3.012 replicas, must take 4
        above = base_workload.model_copy(
            update={"avg_rps": 25.3, "peak_rps": 25.3}
        )
        assert target_replicas(above) == 4

    def test_concurrency_estimate_exact_multiple_does_not_add_extra_replica(
        self, model, cluster, backends, measured_profiles, slo
    ):
        """Regression: when the concurrency-derived demand is an exact multiple of max_num_seqs, do not count an extra replica.

        Concurrency 20, headroom 0.2, burst 1.25 -> demand concurrency 30;
        max_num_seqs is decided as int(20 x 1.5) = 30; theoretically 1 replica
        exactly covers it and satisfies headroom. The old implementation's
        int(x)+1 turned 30/30=1 into 2 replicas, doubling cost for nothing.
        """
        workload = WorkloadSummary(
            input_tokens_p50=2000,
            input_tokens_p90=3000,
            input_tokens_p99=4000,
            output_tokens_p50=300,
            output_tokens_p90=400,
            output_tokens_p99=500,
            avg_rps=0.8,
            peak_rps=1.0,
            burst_ratio=1.25,
            prefix_reuse_rate=0.7,
            total_requests=500,
            requests_with_prefix=400,
            estimated_concurrency=20.0,
            is_prefill_heavy=True,
            is_latency_sensitive=True,
            has_time_pattern=False,
        )
        lookup = ProfileLookup(profiles=measured_profiles)
        candidates = generate_candidates(
            model,
            cluster,
            backends,
            workload,
            MemoryEstimator(model=model),
            slo,
            lookup,
        )
        targets = [
            c
            for c in candidates
            if c.gpu_pool == "h800"
            and c.backend == "vllm"
            and c.precision == "bf16"
            and c.tensor_parallel == 4
            and c.pipeline_parallel == 1
        ]
        assert targets
        assert all(c.replicas == 1 for c in targets)

        # Control: with burst 1.3, demand concurrency 31.2/30 = 1.04 -> must be 2 replicas
        above = workload.model_copy(
            update={"avg_rps": 0.8, "peak_rps": 1.04, "burst_ratio": 1.3}
        )
        candidates = generate_candidates(
            model,
            cluster,
            backends,
            above,
            MemoryEstimator(model=model),
            slo,
            lookup,
        )
        targets = [
            c
            for c in candidates
            if c.gpu_pool == "h800"
            and c.backend == "vllm"
            and c.precision == "bf16"
            and c.tensor_parallel == 4
            and c.pipeline_parallel == 1
        ]
        assert targets
        assert all(c.replicas == 2 for c in targets)


class TestProfileRuntimeOverhead:
    """Regression: runtime overhead should come from the profile's runtime_memory_overhead_gb, not the fixed default 7GB.

    Documentation once claimed "runtime overhead is a fixed 7 GB", which does
    not match the implementation - the candidate generation stage queries the
    profile by GPU/backend/precision/TP and passes it to the estimator,
    directly affecting memory feasibility and peak estimation.
    """

    def _model(self):
        return ModelSpec(
            name="qwen3-32b",
            parameter_count="32B",
            num_layers=64,
            hidden_size=5120,
            num_attention_heads=40,
            num_kv_heads=8,
            supported_precisions=["fp8"],
            max_model_len=32768,
        )

    def _backends(self):
        return BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": ["fp8"],
                        "supported_kv_cache_dtypes": ["auto"],
                        "tp_values": [4],
                        "pp_values": [1],
                    }
                }
            }
        )

    def _cluster(self):
        return ClusterSpec(
            gpu_pools=[
                GpuPool(
                    id="h800",
                    gpu_type="H800-80GB",
                    count=8,
                    memory_gb=80,
                    topology="nvlink",
                    hourly_cost_per_gpu=3.5,
                )
            ]
        )

    def _wl(self):
        return WorkloadSummary(
            input_tokens_p50=1000,
            input_tokens_p90=2000,
            input_tokens_p99=3000,
            output_tokens_p50=200,
            output_tokens_p90=300,
            output_tokens_p99=400,
            avg_rps=5.0,
            peak_rps=8.0,
            burst_ratio=1.6,
            prefix_reuse_rate=0.0,
            total_requests=100,
            requests_with_prefix=0,
            estimated_concurrency=4.0,
            is_prefill_heavy=False,
            is_latency_sensitive=False,
            has_time_pattern=False,
        )

    def _slo(self):
        return SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                maximum_gpu_count=8, minimum_capacity_headroom=0.0
            ),
        )

    def test_profile_overhead_used_not_default(self):
        """The profile's overhead (6.0) should be adopted, with peak memory computed accordingly."""
        from autopilot.models.profile import ProfilesConfig, RuntimeProfile

        overhead = 6.0
        profiles = ProfilesConfig(
            profiles=[
                RuntimeProfile(
                    gpu_type="H800-80GB",
                    backend="vllm",
                    precision="fp8",
                    tp=4,
                    maximum_prefill_tokens_per_second=20000.0,
                    maximum_decode_tokens_per_second=5000.0,
                    base_ttft_ms=100.0,
                    base_itl_ms=10.0,
                    runtime_memory_overhead_gb=overhead,
                )
            ]
        )
        estimator = MemoryEstimator(self._model())
        cands = generate_candidates(
            self._model(),
            self._cluster(),
            self._backends(),
            self._wl(),
            estimator,
            self._slo(),
            profile_lookup=ProfileLookup(profiles),
        )
        assert cands, "candidates should be generated"
        # Recompute the expected peak with 6.0 / 7.0 respectively to confirm the profile value is used
        plan = cands[0]
        kv = estimator.kv_cache_per_token("auto", 4, 1, "fp8")
        ctx = min(3000 + 400, 32768)
        kv_mem = kv * plan.max_num_seqs * ctx / 1024**3
        weight = estimator.model_weight_memory("fp8", 4, 1)
        expected_used = (weight + kv_mem + overhead) * 1.10
        expected_default = (weight + kv_mem + 7.0) * 1.10
        assert abs(plan.estimated_peak_memory_per_gpu_gb - expected_used) < 1e-6
        assert abs(plan.estimated_peak_memory_per_gpu_gb - expected_default) > 0.5


class TestQualityRetentionPruning:
    """The quality retention constraint must cover int8/int4 and other quantized precisions.

    Regression: previously only fp8 incurred a quality penalty, treating
    int8/int4 as lossless and rendering the quality constraint a no-op.
    """

    def _model(self, precisions):
        return ModelSpec(
            name="qwen3-32b",
            parameter_count="32B",
            num_layers=64,
            hidden_size=5120,
            num_attention_heads=40,
            num_kv_heads=8,
            supported_precisions=precisions,
            max_model_len=8192,
        )

    def _backends(self, precisions):
        return BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": precisions,
                        "supported_kv_cache_dtypes": ["auto"],
                        "tp_values": [4],
                        "pp_values": [1],
                    }
                }
            }
        )

    def _cluster(self):
        return ClusterSpec(
            gpu_pools=[
                GpuPool(
                    id="h800",
                    gpu_type="H800-80GB",
                    count=8,
                    memory_gb=80,
                    topology="nvlink",
                    hourly_cost_per_gpu=3.5,
                )
            ]
        )

    def _wl(self):
        return WorkloadSummary(
            input_tokens_p50=1000,
            input_tokens_p90=2000,
            input_tokens_p99=3000,
            output_tokens_p50=200,
            output_tokens_p90=300,
            output_tokens_p99=400,
            avg_rps=5.0,
            peak_rps=8.0,
            burst_ratio=1.6,
            prefix_reuse_rate=0.0,
            total_requests=100,
            requests_with_prefix=0,
            estimated_concurrency=4.0,
            is_prefill_heavy=False,
            is_latency_sensitive=False,
            has_time_pattern=False,
        )

    def _precisions_for(self, precisions, min_retention):
        model = self._model(precisions)
        backends = self._backends(precisions)
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                maximum_gpu_count=8,
                minimum_capacity_headroom=0.0,
                minimum_quality_retention=min_retention,
            ),
        )
        cands = generate_candidates(
            model,
            self._cluster(),
            backends,
            self._wl(),
            MemoryEstimator(model),
            slo,
        )
        return sorted({c.precision for c in cands})

    def test_int4_rejected_when_quality_too_strict(self):
        """int4's quality retention is about 0.96 and should be rejected under a 0.99 threshold."""
        assert "int4" not in self._precisions_for(["bf16", "int4"], 0.99)

    def test_int8_rejected_when_quality_too_strict(self):
        """int8's quality retention is about 0.99 and should be rejected under a >0.995 threshold."""
        assert "int8" not in self._precisions_for(["bf16", "int8"], 0.995)

    def test_bf16_always_kept(self):
        assert self._precisions_for(["bf16"], 0.99) == ["bf16"]

    def test_int4_combined_retention_exact_threshold_kept(self):
        """Regression: int4 weights + auto(int4) KV have a combined theoretical retention of 0.96 x 0.995 = 0.9552.

        The float product 0.9551999999999999 would be misjudged by a strict
        ``<`` as below the 0.9552 threshold and pruned; equal values should be
        allowed. Against a threshold of 0.9553, strictly above the theoretical
        ceiling, it should still be rejected.
        """
        assert self._precisions_for(["int4"], 0.9552) == ["int4"]
        assert self._precisions_for(["int4"], 0.9553) == []

    def _candidates_for_kv_dtype(self, kv_dtypes, min_retention):
        model = self._model(["fp8"])
        backends = BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": ["fp8"],
                        "supported_kv_cache_dtypes": list(kv_dtypes),
                        "tp_values": [4],
                        "pp_values": [1],
                    }
                }
            }
        )
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                maximum_gpu_count=8,
                minimum_capacity_headroom=0.0,
                minimum_quality_retention=min_retention,
            ),
        )
        return generate_candidates(
            model,
            self._cluster(),
            backends,
            self._wl(),
            MemoryEstimator(model),
            slo,
        )

    def test_fp8_auto_kv_uses_same_quality_retention_as_explicit_fp8(self):
        """Regression: with fp8 weights, auto KV is fp8 KV, yet the quality retention only counted the weight penalty.

        0.995 x 0.998 = 0.99301: at a threshold of 0.994, explicit
        kv_cache_dtype=fp8 was pruned, but kv_cache_dtype=auto was judged by
        0.995 under the old implementation and kept instead - the same physical
        configuration got opposite conclusions based on spelling. Now that auto
        follows the weight precision, both paths agree.
        """
        assert self._candidates_for_kv_dtype(["auto"], 0.994) == []
        assert self._candidates_for_kv_dtype(["fp8"], 0.994) == []
        # Control: with the threshold relaxed to 0.993, both spellings should keep candidates
        assert self._candidates_for_kv_dtype(["auto"], 0.993)
        assert self._candidates_for_kv_dtype(["fp8"], 0.993)


class TestPrefillChunkSize:
    """Full branch coverage of _decide_prefill_chunk_size.

    Prefill-heavy uses smaller chunks to reduce TTFT blocking; decode-heavy
    uses larger chunks to improve throughput.
    """

    @staticmethod
    def _wl(p50: int, prefill_heavy: bool) -> WorkloadSummary:
        return WorkloadSummary(
            input_tokens_p50=p50,
            input_tokens_p90=p50,
            input_tokens_p99=p50,
            output_tokens_p50=300,
            output_tokens_p90=600,
            output_tokens_p99=1000,
            avg_rps=10.0,
            peak_rps=20.0,
            burst_ratio=2.0,
            prefix_reuse_rate=0.0,
            total_requests=100,
            requests_with_prefix=0,
            estimated_concurrency=8.0,
            is_prefill_heavy=prefill_heavy,
            is_latency_sensitive=True,
            has_time_pattern=False,
            peak_window_rps=0.0,
            valley_window_rps=0.0,
        )

    def test_prefill_heavy_large_input_uses_2048(self):
        assert _decide_prefill_chunk_size(self._wl(8192, True)) == 2048

    def test_prefill_heavy_small_input_uses_1024(self):
        assert _decide_prefill_chunk_size(self._wl(2000, True)) == 1024

    def test_decode_heavy_large_input_uses_4096(self):
        assert _decide_prefill_chunk_size(self._wl(8192, False)) == 4096

    def test_decode_heavy_mid_input_uses_2048(self):
        assert _decide_prefill_chunk_size(self._wl(3000, False)) == 2048

    def test_decode_heavy_small_input_uses_1024(self):
        assert _decide_prefill_chunk_size(self._wl(1000, False)) == 1024

    def test_prefill_heavy_boundary_p50_is_4096_uses_1024(self):
        """When p50 is exactly 4096 (not greater than the threshold), prefill-heavy still uses 1024."""
        assert _decide_prefill_chunk_size(self._wl(4096, True)) == 1024


class TestDivisibilityGuards:
    """Pruning guards: TP divides KV heads, PP divides layer count."""

    @staticmethod
    def _model() -> ModelSpec:
        # 7B scale, ensuring tp=1/pp=1 is memory-feasible
        return ModelSpec(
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

    @staticmethod
    def _backends(
        tp_values: list, pp_values: list, kv_dtypes: tuple[str, ...] = ("auto",)
    ) -> BackendsConfig:
        return BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": ["bf16"],
                        "supported_kv_cache_dtypes": list(kv_dtypes),
                        "tp_values": tp_values,
                        "pp_values": pp_values,
                        "features": {"prefix_cache": False, "chunked_prefill": False},
                    }
                }
            }
        )

    def test_tp_not_dividing_kv_heads_excluded(self, cluster, workload, slo):
        """With num_kv_heads=4, tp=3 does not divide; its combinations must not appear among candidates."""
        cands = generate_candidates(
            self._model(),
            cluster,
            self._backends([1, 3], [1]),
            workload,
            MemoryEstimator(self._model()),
            slo,
        )
        assert cands, "the tp=1 baseline candidates must not be empty"
        assert {c.tensor_parallel for c in cands} == {1}

    def test_divisibility_pruning_is_counted(self, cluster, workload, slo):
        """Regression: divisibility pruning must be counted in diagnostics; otherwise when there is no solution it is unclear which constraint blocked."""
        from autopilot.planner.diagnostics import CandidateDiagnostics

        diagnostics = CandidateDiagnostics()
        cands = generate_candidates(
            self._model(),
            cluster,
            self._backends([1, 3], [1]),
            workload,
            MemoryEstimator(self._model()),
            slo,
            diagnostics=diagnostics,
        )
        assert cands
        # tp=3 hits the divisibility guard once in each of the two GPU pools
        assert diagnostics.skipped_tp_indivisible == 2
        assert diagnostics.generated == len(cands)
        assert diagnostics.considered > diagnostics.generated
        assert "TP does not divide num_kv_heads" in diagnostics.describe()

    def test_pp_not_dividing_layers_excluded(self, cluster, workload, slo):
        """With num_layers=28, pp=3 does not divide; its combinations must not appear among candidates."""
        cands = generate_candidates(
            self._model(),
            cluster,
            self._backends([1], [1, 3]),
            workload,
            MemoryEstimator(self._model()),
            slo,
        )
        assert cands, "the pp=1 baseline candidates must not be empty"
        assert {c.pipeline_parallel for c in cands} == {1}

    def test_layers_indivisible_pruning_is_counted(self, cluster, workload, slo):
        """Regression: PP not dividing the layer count must also be counted in diagnostics (each reason individually traceable)."""
        from autopilot.planner.diagnostics import CandidateDiagnostics

        diagnostics = CandidateDiagnostics()
        cands = generate_candidates(
            self._model(),
            cluster,
            self._backends([1], [1, 3]),
            workload,
            MemoryEstimator(self._model()),
            slo,
            diagnostics=diagnostics,
        )
        assert cands
        # pp=3 hits the layer guard once in each of the two GPU pools
        assert diagnostics.skipped_layers_indivisible == 2
        assert "PP does not divide num_layers" in diagnostics.describe()

    def test_pool_capacity_pruning_is_counted(self, workload, slo):
        """Regression: a single replica exceeding the pool's available cards must be counted separately (the remedy is to change pool / add cards)."""
        from autopilot.planner.diagnostics import CandidateDiagnostics

        small_pool = ClusterSpec(
            gpu_pools=[
                GpuPool(
                    id="tiny",
                    gpu_type="L40S-48GB",
                    count=2,
                    memory_gb=48,
                    topology="pcie",
                    hourly_cost_per_gpu=1.5,
                )
            ]
        )
        diagnostics = CandidateDiagnostics()
        cands = generate_candidates(
            self._model(),
            small_pool,
            self._backends([4], [1]),
            workload,
            MemoryEstimator(self._model()),
            slo,
            diagnostics=diagnostics,
        )
        assert cands == []
        assert diagnostics.skipped_pool_capacity == 1
        assert "TP×PP exceeding the pool's available GPUs" in diagnostics.describe()

    def test_quality_pruning_is_counted(self, cluster, workload):
        """Regression: insufficient quality retention must be counted separately (the remedy is to change precision or relax the floor)."""
        from autopilot.planner.diagnostics import CandidateDiagnostics

        strict_slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=800,
                p95_itl_ms=45,
                maximum_gpu_count=8,
                minimum_quality_retention=0.999,
            ),
        )
        diagnostics = CandidateDiagnostics()
        cands = generate_candidates(
            self._model(),
            cluster,
            self._backends([1], [1], kv_dtypes=("int4",)),
            workload,
            MemoryEstimator(self._model()),
            strict_slo,
            diagnostics=diagnostics,
        )
        assert cands == []
        # int4 KV retention 0.995 < 0.999; hits once in each of the two pools
        assert diagnostics.skipped_quality == 2
        assert "quality retention below the floor" in diagnostics.describe()


class _FakeMemoryEstimator:
    """A fake estimator that judges feasibility only by max_num_seqs (used to verify bisection convergence)."""

    def __init__(self, feasible_upto: int):
        self.feasible_upto = feasible_upto
        self.checked: list[int] = []

    def is_feasible(self, *, max_num_seqs, **_kwargs):
        self.checked.append(max_num_seqs)
        return max_num_seqs <= self.feasible_upto, float(max_num_seqs)


class TestMaxNumSeqsMemoryFit:
    """max_num_seqs converged by memory.

    Regression: the old implementation only kept the combination when the
    decided value was feasible; with high concurrency + long context it pruned
    the entire (pool, backend, precision, tp, pp, kv) combination, so lowering
    max_num_seqs would clearly run yet the tool reported "cannot generate any
    feasible deployment plan".
    """

    @staticmethod
    def _fit(estimator, decided: int = 128):
        return _fit_max_num_seqs(
            decided=decided,
            memory_estimator=estimator,
            precision="fp8",
            kv_dtype="fp8",
            tp=4,
            pp=1,
            context_length=9000,
            gpu_memory_gb=48,
            runtime_overhead_gb=5,
        )

    def test_keeps_decided_when_feasible(self):
        estimator = _FakeMemoryEstimator(feasible_upto=256)
        assert self._fit(estimator, decided=72) == (72, 72.0)
        # The common case probes the decided value once, without extra overhead
        assert estimator.checked == [72]

    def test_bisects_to_largest_feasible(self):
        estimator = _FakeMemoryEstimator(feasible_upto=37)
        assert self._fit(estimator, decided=128) == (37, 37.0)

    def test_returns_none_when_floor_infeasible(self):
        estimator = _FakeMemoryEstimator(feasible_upto=8)
        assert self._fit(estimator, decided=128) is None

    def test_floor_is_the_minimum(self):
        estimator = _FakeMemoryEstimator(feasible_upto=16)
        assert self._fit(estimator, decided=128) == (16, 16.0)

    def test_generator_clamps_instead_of_dropping(self, model, cluster, backends):
        """High concurrency + long context: after lowering the concurrency cap there should still be feasible candidates, without exceeding memory."""
        busy = WorkloadSummary(
            input_tokens_p50=4000,
            input_tokens_p90=6000,
            input_tokens_p99=8000,
            output_tokens_p50=500,
            output_tokens_p90=800,
            output_tokens_p99=1000,
            avg_rps=4.0,
            peak_rps=4.0,
            burst_ratio=1.0,
            prefix_reuse_rate=0.0,
            total_requests=300,
            requests_with_prefix=0,
            estimated_concurrency=60.0,
            is_prefill_heavy=True,
            is_latency_sensitive=False,
            has_time_pattern=False,
        )
        slo = SloConfig(
            objective=SloObjective(primary="minimize_hourly_cost"),
            constraints=SloConstraints(
                p95_ttft_ms=3000, p95_itl_ms=60, maximum_gpu_count=16
            ),
        )
        estimator = MemoryEstimator(model=model)
        cands = generate_candidates(
            model, cluster, backends, busy, estimator, slo
        )
        assert cands, "there should be candidates after lowering max_num_seqs"
        decided = _decide_max_num_seqs(busy, 48)
        l40s = [c for c in cands if c.gpu_pool == "l40s"]
        assert l40s, "the 48GB pool should have candidates after lowering concurrency"
        assert any(c.max_num_seqs < decided for c in l40s)
        for c in cands:
            assert c.max_num_seqs <= decided
        for c in l40s:
            assert c.estimated_peak_memory_per_gpu_gb <= 48 * 0.95


class TestChunkedPrefillServingWindow:
    """The recommended plan's chunked prefill must be self-consistent with the model window (otherwise vLLM refuses to start)."""

    @staticmethod
    def _short_input_long_output() -> WorkloadSummary:
        return WorkloadSummary(
            input_tokens_p50=300,
            input_tokens_p90=700,
            input_tokens_p99=900,
            output_tokens_p50=800,
            output_tokens_p90=2000,
            output_tokens_p99=3000,
            avg_rps=5.0,
            peak_rps=10.0,
            burst_ratio=2.0,
            prefix_reuse_rate=0.2,
            total_requests=400,
            requests_with_prefix=40,
            estimated_concurrency=4.0,
            is_prefill_heavy=False,
            is_latency_sensitive=True,
            has_time_pattern=True,
            peak_window_rps=9.0,
            valley_window_rps=2.0,
        )

    def test_long_window_model_gets_chunked_prefill_even_for_short_inputs(
        self, model, cluster, backends, slo
    ):
        """Short inputs + large window: the heuristic says "no chunking needed", but a 2048~16384 budget cannot fit 32768."""
        workload = self._short_input_long_output()
        candidates = generate_candidates(
            model, cluster, backends, workload, MemoryEstimator(model=model), slo
        )
        assert candidates
        for c in candidates:
            assert c.max_num_batched_tokens < model.max_model_len
            assert c.enable_chunked_prefill is True
            assert c.prefill_chunk_size <= c.max_num_batched_tokens

    def test_small_window_model_keeps_chunked_prefill_off(
        self, model, cluster, backends, slo
    ):
        """Control: when the window fits in a single batch budget, chunked prefill should not be turned on needlessly."""
        small = model.model_copy(update={"max_model_len": 2048})
        workload = self._short_input_long_output()
        candidates = generate_candidates(
            small, cluster, backends, workload, MemoryEstimator(model=small), slo
        )
        assert candidates
        assert all(c.enable_chunked_prefill is False for c in candidates)

    def test_backend_without_chunked_prefill_lifts_budget_to_window(
        self, model, cluster, slo
    ):
        """When the backend does not declare chunking support, the budget must be lifted to cover the whole model window.

        With chunked prefill off, one forward pass must fit the entire prompt;
        vLLM rejects startup outright when "budget < max_model_len". Such a
        backend (e.g. TensorRT-LLM) would previously get a 6104 / 32768 config
        as usual - the recommended plan could not start itself. The generator
        now lifts the budget to the window length: the budget is a lower bound
        sized by the window, and it does not participate in latency/throughput
        estimation, so raising it changes neither scores nor capacity
        conclusions.
        """
        no_chunk = _backends_without_chunked_prefill()
        candidates = generate_candidates(
            model,
            cluster,
            no_chunk,
            self._short_input_long_output(),
            MemoryEstimator(model=model),
            slo,
        )
        assert candidates
        for c in candidates:
            assert c.enable_chunked_prefill is False
            assert c.max_num_batched_tokens >= model.max_model_len
            assert c.max_num_batched_tokens >= c.max_num_seqs

    def test_backend_without_chunked_prefill_ok_when_window_fits(self, model, cluster, slo):
        """Control: when the window fits in a single batch budget, the same non-chunking backend is still usable."""
        no_chunk = _backends_without_chunked_prefill()
        small = model.model_copy(update={"max_model_len": 2048})
        candidates = generate_candidates(
            small,
            cluster,
            no_chunk,
            self._short_input_long_output(),
            MemoryEstimator(model=small),
            slo,
        )
        assert candidates
        assert all(c.enable_chunked_prefill is False for c in candidates)

    @pytest.mark.parametrize("max_model_len", [2048, 8192, 32768])
    @pytest.mark.parametrize("long_inputs", [True, False])
    @pytest.mark.parametrize("no_chunk_backend", [False, True])
    def test_every_candidate_is_startable(
        self,
        model,
        cluster,
        backends,
        slo,
        workload,
        max_model_len,
        long_inputs,
        no_chunk_backend,
    ):
        """Invariant: candidates with chunked prefill off must have a budget >= the model window (otherwise vLLM refuses to start)."""
        spec = model.model_copy(update={"max_model_len": max_model_len})
        wl = workload if long_inputs else self._short_input_long_output()
        chosen = (
            _backends_without_chunked_prefill() if no_chunk_backend else backends
        )
        candidates = generate_candidates(
            spec, cluster, chosen, wl, MemoryEstimator(model=spec), slo
        )
        assert candidates
        for c in candidates:
            assert c.enable_chunked_prefill or (
                c.max_num_batched_tokens >= max_model_len
            ), (
                f"{c.gpu_pool}/TP={c.tensor_parallel} has chunked prefill off but only "
                f"{c.max_num_batched_tokens} of budget to serve the {max_model_len} window"
            )
