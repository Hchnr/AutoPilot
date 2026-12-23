"""Extensibility tests: adding a new GPU / inference backend requires only
configuration changes, no code changes.

Corresponds to docs/plan.md §10.4 "is the system easy to extend to new GPUs and
inference backends" and the background.md §8 evaluation focus. Core assertion:
the candidate generator takes the Cartesian product of
``gpu_pools × backends × precisions × TP × PP × KV_dtype``;
after adding a brand-new backend name / GPU pool, the system automatically
explores combinations containing them, without relying on hardcoded
branches like ``if backend == "vllm"``.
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
    """New backends/GPUs enter the search space via configuration alone."""

    def test_brand_new_backend_name_is_explored(self, model, workload, slo):
        """Regression: adding a brand-new backend name (with no code branch)
        should make the candidate generator explore it and produce plans.
        If a backend whitelist is hardcoded somewhere, this yields an empty
        set."""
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
        assert candidates, "brand-new backend was not explored; a hardcoded backend whitelist may exist"
        assert {c.backend for c in candidates} == {"vendorx_engine"}

    def test_new_backend_coexists_with_existing(self, model, workload, slo):
        """A new backend coexists with existing ones, each producing
        candidates (Cartesian product expansion)."""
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
        """Regression: adding a brand-new GPU pool (no code changes) should
        enter the search space and produce plans."""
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
        """Verify: candidates cover all legal gpu_pool × precision × tp
        combinations.

        Unlike hardcoded rules, the system should enumerate the search
        space (here pp=1, kv=auto).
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
        # Expect coverage of all memory-feasible combos of 2 precisions x 3 TPs;
        # here we only assert that the main combos exist
        assert ("fp8", 1) in combos
        assert ("bf16", 2) in combos
