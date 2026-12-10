"""扩展性验证：新增 GPU / 推理后端仅需改配置，无需改代码.

对应 docs/plan.md §10.4「系统是否易于扩展到新的 GPU 和推理后端」与
background.md §8 评估重点。核心断言：候选生成器对
``gpu_pools × backends × precisions × TP × PP × KV_dtype`` 做笛卡尔积，
加入全新的后端名 / GPU 池后系统会自动探索包含它们的组合，且不依赖
``if backend == "vllm"`` 之类的硬编码分支。
"""

import pytest

from autopilot.estimator.memory import MemoryEstimator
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
from autopilot.planner.candidate_generator import generate_candidates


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


def _cluster() -> ClusterSpec:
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


class TestBackendExtensibility:
    """新增后端/GPU 仅靠配置即可进入搜索空间."""

    def test_brand_new_backend_name_is_explored(self, model, workload, slo):
        """回归: 加入一个全新的后端名（无任何代码分支），候选生成器应自动
        探索它并产出方案。若某处硬编码了后端名单，这里会得到空集合."""
        backends = BackendsConfig.from_dict(
            {
                "backends": {
                    "vendorx_engine": {
                        "supported_precisions": ["bf16", "fp8"],
                        "supported_kv_cache_dtypes": ["auto", "fp8"],
                        "tp_values": [1, 2, 4],
                        "pp_values": [1],
                        "features": {"prefix_cache": True, "chunked_prefill": True},
                    }
                }
            }
        )
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, _cluster(), backends, workload, estimator, slo
        )
        assert candidates, "全新后端未被探索，可能存在硬编码后端名单"
        assert {c.backend for c in candidates} == {"vendorx_engine"}

    def test_new_backend_coexists_with_existing(self, model, workload, slo):
        """新增后端与既有后端应并存，各自产出候选（笛卡尔积扩展）."""
        backends = BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": ["bf16"],
                        "tp_values": [1, 2],
                        "pp_values": [1],
                        "features": {"prefix_cache": True},
                    },
                    "vendorx_engine": {
                        "supported_precisions": ["bf16"],
                        "tp_values": [1, 2],
                        "pp_values": [1],
                        "features": {"prefix_cache": True},
                    },
                }
            }
        )
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, _cluster(), backends, workload, estimator, slo
        )
        assert {c.backend for c in candidates} == {"vllm", "vendorx_engine"}

    def test_new_gpu_pool_is_explored(self, model, workload, slo):
        """回归: 加入全新 GPU 池（无代码改动）应进入搜索空间并产出方案."""
        backends = BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": ["bf16", "fp8"],
                        "tp_values": [1, 2, 4],
                        "pp_values": [1],
                        "features": {"prefix_cache": True},
                    }
                }
            }
        )
        cluster = ClusterSpec(
            gpu_pools=[
                GpuPool(
                    id="vendorz-pool",
                    gpu_type="VendorZ-128GB",
                    count=8,
                    memory_gb=128,
                    topology="nvlink",
                    hourly_cost_per_gpu=2.0,
                ),
            ]
        )
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, cluster, backends, workload, estimator, slo
        )
        assert candidates
        assert {c.gpu_pool for c in candidates} == {"vendorz-pool"}

    def test_search_space_is_cartesian_product(self, model, workload, slo):
        """验证: 候选覆盖 gpu_pool × precision × tp 的全部合法组合.

        与硬编码规则相反，系统应穷举搜索空间（此处 pp=1、kv=auto）。
        """
        backends = BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": ["bf16", "fp8"],
                        "supported_kv_cache_dtypes": ["auto"],
                        "tp_values": [1, 2, 4],
                        "pp_values": [1],
                        "features": {"prefix_cache": True},
                    }
                }
            }
        )
        estimator = MemoryEstimator(model=model)
        candidates = generate_candidates(
            model, _cluster(), backends, workload, estimator, slo
        )
        combos = {(c.precision, c.tensor_parallel) for c in candidates}
        # 期望覆盖 2 精度 × 3 TP 中所有显存可行组合；这里只断言主要组合存在
        assert ("fp8", 1) in combos
        assert ("bf16", 2) in combos
