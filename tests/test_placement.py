"""placement: multi-pool placement advisory tests."""

from autopilot.models.cluster import ClusterSpec, GpuPool
from autopilot.models.plan import DeploymentPlan
from autopilot.models.traffic import WorkloadSummary
from autopilot.planner.placement import assess_multi_pool_placement


def _workload(concurrency=40.0, burst=1.0):
    return WorkloadSummary(
        input_tokens_p50=200.0,
        input_tokens_p90=300.0,
        input_tokens_p99=400.0,
        output_tokens_p50=100.0,
        output_tokens_p90=150.0,
        output_tokens_p99=200.0,
        avg_rps=10.0,
        peak_rps=15.0,
        burst_ratio=burst,
        prefix_reuse_rate=0.0,
        total_requests=1000,
        requests_with_prefix=500,
        estimated_concurrency=concurrency,
        peak_concurrency=concurrency * 1.5,
        is_prefill_heavy=False,
        is_latency_sensitive=True,
        has_time_pattern=False,
    )


def _pool(id, count, gpu_type="H800-80GB", cost=2.0):
    return GpuPool(
        id=id,
        gpu_type=gpu_type,
        count=count,
        memory_gb=80.0,
        topology="nvlink",
        hourly_cost_per_gpu=cost,
    )


def _plan(pool_id="pool-a", tp=2, replicas=3):
    return DeploymentPlan(
        gpu_pool=pool_id,
        gpu_type="H800-80GB",
        backend="vllm",
        replicas=replicas,
        tensor_parallel=tp,
        pipeline_parallel=1,
        precision="bf16",
        kv_cache_dtype="auto",
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        enable_prefix_cache=True,
        enable_chunked_prefill=True,
        prefill_chunk_size=2048,
    )


class TestAssessMultiPoolPlacement:
    def test_overflow_splits_across_same_type_pools_cheapest_first(self):
        # pool-a: 8 GPUs / tp2 = 4-replica capacity; concurrency 400×1.1/64 ≈ 6.9
        # → needs 7, overflow of 3. pool-b ($1.5/GPU·h) is cheaper than pool-c
        # ($3.0), so it takes the overflow first.
        cluster = ClusterSpec(
            gpu_pools=[
                _pool("pool-a", 8, cost=2.0),
                _pool("pool-b", 8, cost=1.5),
                _pool("pool-c", 8, cost=3.0),
            ]
        )
        workload = _workload(concurrency=400.0)
        recommended = _plan(replicas=4)
        placement = assess_multi_pool_placement(workload, cluster, recommended, 0.1)
        assert placement is not None
        ids = [p["pool_id"] for p in placement["placements"]]
        assert ids[0] == "pool-a"  # primary pool comes first
        assert "pool-b" in ids  # overflow goes into the cheapest same-type pool
        assert "shortfall" not in placement
        assert "not modeled" in placement["caveat"]

    def test_pool_with_slack_no_advisory(self):
        # 8 GPUs / tp2 = 4-replica capacity, needs 3 → the pool has slack, no
        # split needed.
        cluster = ClusterSpec(
            gpu_pools=[_pool("pool-a", 8), _pool("pool-b", 8, cost=1.5)]
        )
        workload = _workload(concurrency=20.0)
        recommended = _plan(replicas=3)
        assert (
            assess_multi_pool_placement(workload, cluster, recommended, 0.1)
            is None
        )

    def test_no_same_type_pool_no_advisory(self):
        # The only other pool is a different GPU type: it cannot be placed in
        # the same serving tier.
        cluster = ClusterSpec(
            gpu_pools=[
                _pool("pool-a", 8),
                _pool("pool-b", 8, gpu_type="L40S-48GB", cost=1.5),
            ]
        )
        workload = _workload(concurrency=60.0)
        recommended = _plan(replicas=4)
        assert (
            assess_multi_pool_placement(workload, cluster, recommended, 0.1)
            is None
        )

    def test_pool_at_capacity_with_overflow_and_no_same_type_pool(self):
        # At capacity with real overflow, but no same-type pool exists to
        # absorb any of it — the advisory must be None, not a split plan.
        cluster = ClusterSpec(
            gpu_pools=[_pool("pool-a", 8)]
        )
        workload = _workload(concurrency=400.0)
        recommended = _plan(replicas=4)
        assert (
            assess_multi_pool_placement(workload, cluster, recommended, 0.1)
            is None
        )

    def test_single_pool_no_advisory(self):
        cluster = ClusterSpec(gpu_pools=[_pool("pool-a", 8)])
        workload = _workload(concurrency=60.0)
        recommended = _plan(replicas=4)
        assert (
            assess_multi_pool_placement(workload, cluster, recommended, 0.1)
            is None
        )

    def test_partial_absorbable_overflow_discloses_shortfall(self):
        # pool-a: 8 GPUs / tp2 = 4 capacity; needs 7 → overflow of 3; pool-b has
        # only 1 replica capacity (3 GPUs // tp2 = 1) → 2 remaining replicas
        # have nowhere to go, so the shortfall must be disclosed, not hidden.
        cluster = ClusterSpec(
            gpu_pools=[_pool("pool-a", 8), _pool("pool-b", 3, cost=1.5)]
        )
        workload = _workload(concurrency=400.0)
        recommended = _plan(replicas=4)
        placement = assess_multi_pool_placement(workload, cluster, recommended, 0.1)
        assert placement is not None
        assert placement["shortfall"] == 2

    def test_needed_exactly_at_capacity_no_advisory(self):
        # needs 4 = capacity 4: fully utilized but no overflow, no advisory.
        cluster = ClusterSpec(
            gpu_pools=[_pool("pool-a", 8), _pool("pool-b", 8, cost=1.5)]
        )
        workload = _workload(concurrency=40.0)
        recommended = _plan(replicas=4)
        assert (
            assess_multi_pool_placement(workload, cluster, recommended, 0.1)
            is None
        )

    def test_plan_pool_not_in_cluster_no_advisory(self):
        # The recommended plan references a pool id the cluster doesn't define:
        # no placement can be assessed (legacy/foreign plan artifact).
        cluster = ClusterSpec(gpu_pools=[_pool("pool-a", 8)])
        workload = _workload(concurrency=400.0)
        recommended = _plan(pool_id="ghost-pool", replicas=4)
        assert (
            assess_multi_pool_placement(workload, cluster, recommended, 0.1)
            is None
        )

    def test_too_small_candidate_pool_is_skipped(self):
        # pool-b holds a single GPU: with tp=2 it cannot absorb even one
        # replica, so it must not appear in the placements (a fractional
        # "replica" there would be unexecutable).
        cluster = ClusterSpec(
            gpu_pools=[_pool("pool-a", 8), _pool("pool-b", 1, cost=1.5),
                       _pool("pool-c", 8, cost=2.5)]
        )
        workload = _workload(concurrency=400.0)
        recommended = _plan(replicas=4)
        placement = assess_multi_pool_placement(workload, cluster, recommended, 0.1)
        assert placement is not None
        ids = [p["pool_id"] for p in placement["placements"]]
        assert "pool-b" not in ids
        assert "pool-c" in ids  # overflow skips the unusable pool
