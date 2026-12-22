"""候选方案生成器测试."""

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


def _backends_without_chunked_prefill() -> BackendsConfig:
    """TensorRT-LLM 一类后端：不支持 chunked prefill."""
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
    """候选方案生成器测试集."""

    def test_generates_candidates(self, model, cluster, backends, workload, slo):
        """验证: 能生成候选方案."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        assert len(candidates) > 0

    def test_gpu_pool_capacity_recorded(self, model, cluster, backends, workload, slo):
        """验证: 候选方案记录所属 GPU 池的可用卡数（reconcile 扩容的物理上限）."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        pools = {pool.id: pool.count for pool in cluster.gpu_pools}
        assert candidates
        for c in candidates:
            assert c.gpu_pool_capacity == pools[c.gpu_pool]

    def test_kv_sizing_context_recorded(self, model, cluster, backends, workload, slo):
        """验证: 方案记录 KV/峰值显存估算所用的单序列上下文长度.

        显存是按 trace 的 P99 上下文（input_p99 + output_p99 = 7000）而不是
        max_model_len 预留的。方案里不写这个数字，产物就只能给出「每 token 多少
        字节」，读者无法判断「峰值显存 X GB」对应多长的请求，也就看不出长请求
        会把这部分余量吃掉。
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
        """验证: P99 上下文超过 max_model_len 时按窗口长度记录（不会写出超窗口值）."""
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
        """回归: 未知 GPU 只对 fp8 权重告警，bf16 权重 + fp8 KV 静默放行.

        fp8 KV cache 与 fp8 权重同样要求 sm_89：已知 sm_80 会被剪掉，型号未收录时
        策略是「不猜，告警一次后继续」。此前告警只在 precision == "fp8" 时触发，
        模型只声明 bf16 时终端没有任何提示，用户不知道 fp8 KV 支持性未校验。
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
        warnings = [r for r in caplog.records if "没有校验 fp8" in r.getMessage()]
        assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
        assert "fp8 KV cache" in warnings[0].getMessage()

        # 对照：已知架构（H800）不应触发未知型号告警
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
        assert not [r for r in caplog.records if "没有校验 fp8" in r.getMessage()]

    def test_unknown_gpu_warns_for_both_fp8_weight_and_kv_aspects(
        self, model, cluster, backends, workload, slo, caplog
    ):
        """回归: 未知 GPU 同时命中 fp8 权重与 fp8 KV 时两个方面都要告警.

        去重键此前只有 gpu_type：模型同时声明 bf16/fp8、后端支持 fp8 KV 时，
        先触发的告警会把另一个方面的告警压掉，用户以为只有一个方面未校验。
        按 (gpu_type, 方面) 去重后，每个方面各告警一次，同一方面在多个
        tp/pp/kv 组合下不会刷屏。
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
            r.getMessage() for r in caplog.records if "没有校验 fp8" in r.getMessage()
        ]
        assert len(warnings) == 2, warnings
        assert any("fp8 权重精度" in m for m in warnings)
        assert any("fp8 KV cache" in m for m in warnings)

        # 对照：已知架构（H800）不应触发未知型号告警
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
        assert not [r for r in caplog.records if "没有校验 fp8" in r.getMessage()]

    def test_tp_divides_kv_heads(self, model, cluster, backends, workload, slo):
        """验证: TP 必须整除 num_kv_heads."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        for c in candidates:
            assert model.num_kv_heads % c.tensor_parallel == 0

    def test_gpu_count_constraint(self, model, cluster, backends, workload, slo):
        """验证: 总 GPU 数不超过约束."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        for c in candidates:
            total_gpus = c.replicas * c.tensor_parallel * c.pipeline_parallel
            assert total_gpus <= slo.constraints.maximum_gpu_count

    def test_infeasible_memory_excluded(self, model, cluster, backends, workload, slo):
        """验证: 显存不足的配置被排除."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        # bf16 tp=1 在 L40S-48GB 上不可行
        for c in candidates:
            if (
                c.gpu_pool == "l40s"
                and c.precision == "bf16"
                and c.tensor_parallel == 1
            ):
                pytest.fail("不可行方案未被过滤: L40S bf16 tp=1")

    def test_pp_divides_layers(self, model, cluster, backends, workload, slo):
        """验证: PP 必须整除层数."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        for c in candidates:
            assert model.num_layers % c.pipeline_parallel == 0

    def test_prefix_cache_influenced_by_workload(self, model, cluster, backends, slo):
        """验证: prefix_cache 决策受 workload 影响."""
        estimator = MemoryEstimator(model=model)

        # 高 prefix 复用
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
        assert has_prefix_cache, "高复用场景应有启用 prefix cache 的方案"

        # 低 prefix 复用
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
        assert all_no_cache, "低复用场景不应启用 prefix cache"

    def test_prefix_cache_exactly_thirty_percent_reuse_stays_disabled(
        self, workload
    ):
        """回归: 复用率数学上恰为 30%（1 - 7/10 = 0.30000000000000004）曾被
        严格 ``>`` 判为达标而启用 Prefix Cache，违背「需 >30%」；同口径覆盖率
        恰为 30% 却被正确关闭。两个指标对同一阈值的边界结论必须一致。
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
        """验证: TP × PP × Replicas = 方案使用的总 GPU 数."""
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        for c in candidates:
            total_gpus = c.tensor_parallel * c.pipeline_parallel * c.replicas
            assert total_gpus >= 1
            # 总 GPU 数不能超过对应资源池可用数
            pool = next(p for p in cluster.gpu_pools if p.id == c.gpu_pool)
            assert total_gpus <= pool.count

    def test_replicas_scale_with_load(self, model, cluster, backends, slo):
        """验证: 更高流量需要更多副本."""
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
    """副本数必须同时满足「并发」与「容量余量」两个口径.

    回归：``_estimate_replicas`` 只按并发估算，而评分阶段用吞吐判定容量余量。
    长输入但并发低、输出短的负载按并发只要 1 个副本，1 个副本的 prefill 吞吐
    却达不到 ``minimum_capacity_headroom``，该组合会在评分阶段被整条淘汰，
    最终报「无法生成任何可行部署方案」或退而选择评分更差的组合。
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
                # prefill 24000 tok/s：单副本恰好撑不住 6 rps × 4000 token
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
        assert targets, "8×H800 上 TP=4 PP=1 应有候选"
        # 池内最多 2 个 TP=4 副本；需求 6rps×4000tok / (24000×0.8) = 1.25 → 2 副本
        for c in targets:
            assert c.replicas == 2, (
                f"capacity 口径要求 2 副本，实际 {c.replicas}："
                "单副本容量余量为负，会在评分阶段被整条淘汰"
            )

    def test_default_profile_fallback_keeps_concurrency_based_replicas(
        self,
        model,
        cluster,
        backends,
        slo,
        long_input_low_concurrency,
        unmatched_profiles,
    ):
        """无 profile 时不能用保守猜测值放大副本数（会让成本虚高）."""
        candidates = generate_candidates(
            model,
            cluster,
            backends,
            long_input_low_concurrency,
            MemoryEstimator(model=model),
            slo,
            ProfileLookup(profiles=unmatched_profiles),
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
        for c in targets:
            # 并发口径：int(8 × 1.2 × 1.0 / 16) + 1 = 1
            assert c.replicas == 1

    def test_headroom_close_to_one_requires_proportional_replicas(
        self, long_input_low_concurrency, measured_profiles
    ):
        """余量越接近 100%，按吞吐反推的副本数越多（1.0 已在 SLO 模型层被拒绝）."""
        from autopilot.estimator.profile_lookup import ProfileLookupResult
        from autopilot.planner.candidate_generator import _required_replicas_by_capacity

        result = ProfileLookupResult(
            profile=measured_profiles.profiles[0], source="exact", confidence=1.0
        )
        # prefill 需求 6 rps × 4000 token = 24000 tok/s，恰等于单副本能力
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
        """回归: 容量反推副本数恰为整数时，浮点误差不得多买一个副本.

        decode 需求 25.2 rps × 300 token = 7560 token/s、单副本能力 3600、
        min_headroom=0.3，数学上 2.1 / 0.7 = 3 副本恰好达标；浮点算出
        3.0000000000000004，旧实现 ceil 成 4 副本（成本 +33%）。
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

        # 对照：需求小幅抬高到 25.3 rps，理论 3.012 副本，必须取 4
        above = base_workload.model_copy(
            update={"avg_rps": 25.3, "peak_rps": 25.3}
        )
        assert target_replicas(above) == 4

    def test_concurrency_estimate_exact_multiple_does_not_add_extra_replica(
        self, model, cluster, backends, measured_profiles, slo
    ):
        """回归: 并发口径需求恰为 max_num_seqs 整数倍时，不得多算一个副本.

        并发 20、headroom 0.2、burst 1.25 → 需求并发 30；max_num_seqs 决策为
        int(20×1.5)=30，理论 1 个副本恰好覆盖并满足余量。旧实现用 int(x)+1
        把 30/30=1 算成 2 个副本，成本凭空翻倍。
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

        # 对照：burst 1.3 时需求并发 31.2/30=1.04 → 必须 2 副本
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
    """回归: 运行时开销应取 profile 的 runtime_memory_overhead_gb，而非固定默认 7GB.

    文档曾宣称「运行时开销固定 7 GB」，与实现不符——候选生成阶段会按
    GPU/后端/精度/TP 查询 profile 并传入估算器，直接影响显存可行性与峰值估算。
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
        """profile 中的 overhead（6.0）应被采用，峰值显存据此计算."""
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
        assert cands, "应生成候选"
        # 用同一参数分别以 6.0 / 7.0 重算期望峰值，确认采用 profile 值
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
    """质量保持率约束应覆盖 int8/int4 等量化精度.

    回归: 此前仅对 fp8 计质量惩罚，int8/int4 被当作无损，导致质量约束形同虚设。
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
        """int4 质量保持率约 0.96，在 0.99 阈值下应被剔除."""
        assert "int4" not in self._precisions_for(["bf16", "int4"], 0.99)

    def test_int8_rejected_when_quality_too_strict(self):
        """int8 质量保持率约 0.99，>0.995 阈值下应被剔除."""
        assert "int8" not in self._precisions_for(["bf16", "int8"], 0.995)

    def test_bf16_always_kept(self):
        assert self._precisions_for(["bf16"], 0.99) == ["bf16"]

    def test_int4_combined_retention_exact_threshold_kept(self):
        """回归: int4 权重 + auto(int4) KV 合并保持率理论 0.96×0.995=0.9552.

        浮点乘积 0.9551999999999999 会被严格 ``<`` 误判为低于 0.9552 阈值而剪掉
        候选；等值应放行。对照阈值 0.9553 严格高于理论上限仍应剔除。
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
        """回归: fp8 权重下 auto KV 就是 fp8 KV，质量保持率却只算权重惩罚.

        0.995×0.998=0.99301：阈值 0.994 时显式 kv_cache_dtype=fp8 被剪，
        但 kv_cache_dtype=auto 旧实现按 0.995 判定反而保留，同一份物理配置
        因写法不同得到相反结论。现 auto 跟随权重精度后两条路径一致。
        """
        assert self._candidates_for_kv_dtype(["auto"], 0.994) == []
        assert self._candidates_for_kv_dtype(["fp8"], 0.994) == []
        # 对照：阈值放宽到 0.993 时两种写法都应保留候选
        assert self._candidates_for_kv_dtype(["auto"], 0.993)
        assert self._candidates_for_kv_dtype(["fp8"], 0.993)


class TestPrefillChunkSize:
    """_decide_prefill_chunk_size 全分支覆盖.

    prefill-heavy 用更小分块降低 TTFT 阻塞，decode-heavy 用更大分块提吞吐。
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
        """p50 恰为 4096（不大于阈值）时 prefill-heavy 仍取 1024."""
        assert _decide_prefill_chunk_size(self._wl(4096, True)) == 1024


class TestDivisibilityGuards:
    """TP 整除 KV heads、PP 整除层数的剪枝守卫."""

    @staticmethod
    def _model() -> ModelSpec:
        # 7B 量级，保证 tp=1/pp=1 显存可行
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
        """num_kv_heads=4 时 tp=3 不整除，其组合不得出现在候选中."""
        cands = generate_candidates(
            self._model(),
            cluster,
            self._backends([1, 3], [1]),
            workload,
            MemoryEstimator(self._model()),
            slo,
        )
        assert cands, "tp=1 基线候选不应为空"
        assert {c.tensor_parallel for c in cands} == {1}

    def test_divisibility_pruning_is_counted(self, cluster, workload, slo):
        """回归: 整除剪枝要计入诊断，否则无解时说不清是卡在哪种约束上."""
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
        # tp=3 在两个 GPU 池各命中一次整除守卫
        assert diagnostics.skipped_tp_indivisible == 2
        assert diagnostics.generated == len(cands)
        assert diagnostics.considered > diagnostics.generated
        assert "TP 无法整除 num_kv_heads" in diagnostics.describe()

    def test_pp_not_dividing_layers_excluded(self, cluster, workload, slo):
        """num_layers=28 时 pp=3 不整除，其组合不得出现在候选中."""
        cands = generate_candidates(
            self._model(),
            cluster,
            self._backends([1], [1, 3]),
            workload,
            MemoryEstimator(self._model()),
            slo,
        )
        assert cands, "pp=1 基线候选不应为空"
        assert {c.pipeline_parallel for c in cands} == {1}

    def test_layers_indivisible_pruning_is_counted(self, cluster, workload, slo):
        """回归: PP 不整除层数的剪枝也要计入诊断（每种原因分别可追溯）."""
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
        # pp=3 在两个 GPU 池各命中一次层数守卫
        assert diagnostics.skipped_layers_indivisible == 2
        assert "PP 无法整除 num_layers" in diagnostics.describe()

    def test_pool_capacity_pruning_is_counted(self, workload, slo):
        """回归: 单副本卡数超过池可用卡数要单独计数（对应处置是换池/加卡）."""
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
        assert "超过池可用卡数" in diagnostics.describe()

    def test_quality_pruning_is_counted(self, cluster, workload):
        """回归: 质量保持率不足要单独计数（对应处置是换精度或放宽下限）."""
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
        # int4 KV 保持率 0.995 < 0.999，两个池各命中一次
        assert diagnostics.skipped_quality == 2
        assert "质量保持率低于下限" in diagnostics.describe()


class _FakeMemoryEstimator:
    """只按 max_num_seqs 判定可行性的假估算器（用于验证二分收敛）."""

    def __init__(self, feasible_upto: int):
        self.feasible_upto = feasible_upto
        self.checked: list[int] = []

    def is_feasible(self, *, max_num_seqs, **_kwargs):
        self.checked.append(max_num_seqs)
        return max_num_seqs <= self.feasible_upto, float(max_num_seqs)


class TestMaxNumSeqsMemoryFit:
    """max_num_seqs 按显存收敛.

    回归: 旧实现只在「决策值可行」时保留组合，高并发 + 长上下文时会把整个
    (pool, backend, precision, tp, pp, kv) 组合剪掉，于是压低 max_num_seqs 明明能跑
    却报「无法生成任何可行部署方案」。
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
        # 常见情形只探测决策值一次，不引入额外开销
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
        """高并发 + 长上下文：压低并发上限后仍应有可行候选，且显存不越界."""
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
        assert cands, "压低 max_num_seqs 后不应无候选"
        decided = _decide_max_num_seqs(busy, 48)
        l40s = [c for c in cands if c.gpu_pool == "l40s"]
        assert l40s, "48GB 池在压低并发后应有候选"
        assert any(c.max_num_seqs < decided for c in l40s)
        for c in cands:
            assert c.max_num_seqs <= decided
        for c in l40s:
            assert c.estimated_peak_memory_per_gpu_gb <= 48 * 0.95


class TestChunkedPrefillServingWindow:
    """推荐方案的 chunked prefill 必须与模型窗口自洽（否则 vLLM 拒绝启动）."""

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
        """短输入 + 大窗口：启发式判「不需要分块」，但 2048~16384 的预算装不下 32768."""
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
        """对照: 窗口小到能装进单批预算时，不该无谓地打开 chunked prefill."""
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
        """后端未声明分块支持时，预算必须被抬到覆盖整个模型窗口.

        关闭 chunked prefill 时一次前向要装下整条 prompt，vLLM 在「预算 <
        max_model_len」时直接拒绝启动。此前这种后端（如 TensorRT-LLM）会照常拿到
        6104 / 32768 的配置——推荐方案自己起不来。生成端现在把预算抬到窗口长度：
        预算是被窗口定容的下界，且它不参与延迟/吞吐估算，抬高不改变分数与容量结论。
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
        """对照: 窗口装得进单批预算时，同一个不支持分块的后端仍然可用."""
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
        """不变量: 关闭 chunked prefill 的候选必须预算 ≥ 模型窗口（否则 vLLM 拒启动）."""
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
                f"{c.gpu_pool}/TP={c.tensor_parallel} 关闭 chunked prefill 却只有 "
                f"{c.max_num_batched_tokens} 预算服务 {max_model_len} 窗口"
            )

