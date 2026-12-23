"""disaggregation: P/D disaggregation advisory tests."""

from autopilot.models.cluster import ClusterSpec, GpuPool
from autopilot.models.plan import DeploymentPlan
from autopilot.models.traffic import WorkloadSummary
from autopilot.planner.disaggregation import assess_disaggregation


def _workload(io_ratio=2.0):
    input_p50 = 200.0
    output_p50 = input_p50 / io_ratio
    return WorkloadSummary(
        input_tokens_p50=input_p50,
        input_tokens_p90=input_p50 * 1.5,
        input_tokens_p99=input_p50 * 2,
        output_tokens_p50=output_p50,
        output_tokens_p90=output_p50 * 1.5,
        output_tokens_p99=output_p50 * 2,
        avg_rps=10.0,
        peak_rps=15.0,
        burst_ratio=1.5,
        prefix_reuse_rate=0.0,
        total_requests=1000,
        requests_with_prefix=500,
        estimated_concurrency=5.0,
        peak_concurrency=7.5,
        is_prefill_heavy=io_ratio > 3.0,
        is_latency_sensitive=True,
        has_time_pattern=False,
    )


def _cluster(pools):
    return ClusterSpec(gpu_pools=pools)


def _pool(id, memory_gb=80, cost=2.0, pricing_model="on_demand"):
    return GpuPool(
        id=id,
        gpu_type="H800-80GB",
        count=8,
        memory_gb=memory_gb,
        topology="nvlink",
        hourly_cost_per_gpu=cost,
        pricing_model=pricing_model,
    )


def _plan():
    return DeploymentPlan(
        gpu_pool="pool-a",
        gpu_type="H800-80GB",
        backend="vllm",
        replicas=1,
        tensor_parallel=2,
        pipeline_parallel=1,
        precision="bf16",
        kv_cache_dtype="auto",
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
    )


class TestAssessDisaggregation:
    def test_prefill_dominated_two_pools_advises_split(self):
        workload = _workload(io_ratio=4.0)
        cluster = _cluster(
            [_pool("pool-a", memory_gb=80, cost=3.0), _pool("pool-b", memory_gb=48, cost=1.5)]
        )
        advisory = assess_disaggregation(workload, cluster)
        assert advisory is not None
        assert advisory.trigger == "prefill_dominated"
        assert advisory.prefill_pool_id == "pool-a"  # the highest-memory pool takes prefill
        assert advisory.decode_pool_id == "pool-b"  # the cheapest pool takes decode
        assert "not modeled" in advisory.caveat

    def test_decode_dominated_two_pools_advises_split(self):
        workload = _workload(io_ratio=0.2)  # output/input = 5 >= 4
        cluster = _cluster(
            [_pool("pool-a", memory_gb=80, cost=3.0), _pool("pool-b", memory_gb=48, cost=1.5)]
        )
        advisory = assess_disaggregation(workload, cluster)
        assert advisory is not None
        assert advisory.trigger == "decode_dominated"
        assert advisory.prefill_pool_id == "pool-b"  # the cheapest pool takes prefill
        assert advisory.decode_pool_id == "pool-a"  # the largest-memory pool takes decode

    def test_single_pool_no_advisory(self):
        workload = _workload(io_ratio=4.0)
        cluster = _cluster([_pool("pool-a")])
        assert assess_disaggregation(workload, cluster) is None

    def test_balanced_workload_no_advisory(self):
        workload = _workload(io_ratio=2.0)
        cluster = _cluster(
            [_pool("pool-a"), _pool("pool-b", memory_gb=48, cost=1.5)]
        )
        assert assess_disaggregation(workload, cluster) is None

    def test_identical_pools_collapse_to_one_pool_no_advisory(self):
        workload = _workload(io_ratio=4.0)
        cluster = _cluster([_pool("pool-a"), _pool("pool-b")])
        # When the specs are completely identical, the max/min criteria
        # converge to the same pool: a "split" over a single pool is not a split.
        assert assess_disaggregation(workload, cluster) is None

    def test_boundary_ratio_exact_three_is_not_prefill_dominated(self):
        # The is_prefill_heavy criterion is input/output > 3; exactly 3 does not
        # trigger; the control case 3.5 triggers (see 4.0 in
        # test_prefill_dominated_two_pools_advises_split).
        workload = _workload(io_ratio=3.0)
        cluster = _cluster(
            [_pool("pool-a"), _pool("pool-b", memory_gb=48, cost=1.5)]
        )
        assert assess_disaggregation(workload, cluster) is None

    def test_boundary_decode_ratio_exactly_four_triggers(self):
        # output/input >= 4 triggers decode_dominated; the control case 0.2
        # (=5) is already verified as True.
        workload = _workload(io_ratio=0.25)
        cluster = _cluster(
            [_pool("pool-a"), _pool("pool-b", memory_gb=48, cost=1.5)]
        )
        advisory = assess_disaggregation(workload, cluster)
        assert advisory is not None
        assert advisory.trigger == "decode_dominated"

    def test_decode_pool_prefers_on_demand_within_spot_band(self):
        """Decode is long-running: a spot pool only marginally cheaper than the
        on-demand option (within the 10% band) must not be picked for decode."""
        workload = _workload(io_ratio=4.0)
        cluster = _cluster(
            [
                _pool("spot", memory_gb=48, cost=1.0, pricing_model="spot"),
                _pool("on-demand", memory_gb=48, cost=1.05),
            ]
        )
        advisory = assess_disaggregation(workload, cluster)
        assert advisory is not None
        assert advisory.decode_pool_id == "on-demand"

    def test_decode_pool_takes_spot_when_discount_exceeds_band(self):
        """A >10% discount is real money: the spot pool wins for decode and the
        reclamation risk is disclosed in the report instead of avoided."""
        workload = _workload(io_ratio=4.0)
        cluster = _cluster(
            [
                _pool("spot", memory_gb=48, cost=0.5, pricing_model="spot"),
                _pool("on-demand", memory_gb=80, cost=1.05),
            ]
        )
        advisory = assess_disaggregation(workload, cluster)
        assert advisory is not None
        assert advisory.decode_pool_id == "spot"

    def test_decode_dominated_prefers_on_demand_on_memory_tie(self):
        """When spot and on-demand pools tie on per-GPU memory, the decode pool
        must be the on-demand one (a reclamation would drop the KV state)."""
        workload = _workload(io_ratio=0.2)
        cluster = _cluster(
            [
                _pool("spot", memory_gb=80, cost=3.0, pricing_model="spot"),
                _pool("on-demand", memory_gb=80, cost=3.0),
                _pool("small", memory_gb=48, cost=1.5),
            ]
        )
        advisory = assess_disaggregation(workload, cluster)
        assert advisory is not None
        assert advisory.decode_pool_id == "on-demand"
        # Prefill churns and is interrupt-tolerant: the raw cheapest pool
        # (spot included) is acceptable there.
        assert advisory.prefill_pool_id == "small"

    def test_decode_dominated_spot_wins_when_memory_is_unique_max(self):
        """A spot pool with a strictly larger memory is still the decode pool:
        KV capacity is the binding constraint and must not be traded away."""
        workload = _workload(io_ratio=0.2)
        cluster = _cluster(
            [
                _pool("spot", memory_gb=141, cost=3.0, pricing_model="spot"),
                _pool("on-demand", memory_gb=80, cost=2.0),
            ]
        )
        advisory = assess_disaggregation(workload, cluster)
        assert advisory is not None
        assert advisory.decode_pool_id == "spot"

    def test_all_spot_pools_behave_like_the_old_cheapest_rule(self):
        """With no on-demand pool available the preference rules degrade to the
        historical cheapest/largest selections (no silent behavior change for
        spot-only clusters)."""
        workload = _workload(io_ratio=4.0)
        cluster = _cluster(
            [
                _pool("s1", memory_gb=80, cost=3.0, pricing_model="spot"),
                _pool("s2", memory_gb=48, cost=1.5, pricing_model="spot"),
            ]
        )
        advisory = assess_disaggregation(workload, cluster)
        assert advisory is not None
        assert advisory.prefill_pool_id == "s1"
        assert advisory.decode_pool_id == "s2"
