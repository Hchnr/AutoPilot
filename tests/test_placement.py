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
        # pool-a: 8 卡 / tp2 = 4 副本容量；concurrency 400×1.1/64 ≈ 6.9 → needs 7，
        # 溢出 3。pool-b（$1.5/GPU·h）比 pool-c（$3.0）便宜，优先承接。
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
        assert ids[0] == "pool-a"  # 主池在首位
        assert "pool-b" in ids  # 溢出进入最便宜的同类池
        assert "shortfall" not in placement
        assert "not modeled" in placement["caveat"]

    def test_pool_with_slack_no_advisory(self):
        # 8 卡 / tp2 = 4 副本容量，needs 3 → 池没打满，无需拆分。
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
        # 唯一的其他池是不同 GPU 类型：不能放进同一个 serving tier。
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

    def test_single_pool_no_advisory(self):
        cluster = ClusterSpec(gpu_pools=[_pool("pool-a", 8)])
        workload = _workload(concurrency=60.0)
        recommended = _plan(replicas=4)
        assert (
            assess_multi_pool_placement(workload, cluster, recommended, 0.1)
            is None
        )

    def test_partial_absorbable_overflow_discloses_shortfall(self):
        # pool-a: 8 卡 / tp2 = 4 容量；needs 7 → 溢出 3；pool-b 只有 1 副本容量
        # （3 卡 // tp2 = 1）→ 剩余 2 副本无处可放，必须披露 shortfall 而非静默。
        cluster = ClusterSpec(
            gpu_pools=[_pool("pool-a", 8), _pool("pool-b", 3, cost=1.5)]
        )
        workload = _workload(concurrency=400.0)
        recommended = _plan(replicas=4)
        placement = assess_multi_pool_placement(workload, cluster, recommended, 0.1)
        assert placement is not None
        assert placement["shortfall"] == 2

    def test_needed_exactly_at_capacity_no_advisory(self):
        # needs 4 = 容量 4：打满但无溢出，不产出建议。
        cluster = ClusterSpec(
            gpu_pools=[_pool("pool-a", 8), _pool("pool-b", 8, cost=1.5)]
        )
        workload = _workload(concurrency=40.0)
        recommended = _plan(replicas=4)
        assert (
            assess_multi_pool_placement(workload, cluster, recommended, 0.1)
            is None
        )
