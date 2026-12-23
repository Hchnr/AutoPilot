"""Memory estimator tests."""

import pytest

from autopilot.estimator.memory import MemoryEstimator
from autopilot.models.model_spec import ModelSpec


@pytest.fixture
def qwen3_32b():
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
def estimator(qwen3_32b):
    return MemoryEstimator(model=qwen3_32b)


class TestMemoryEstimator:
    """Memory estimator test suite."""

    def test_model_weight_bf16_tp4(self, estimator):
        """Verify: qwen3-32b, bf16, tp=4 -> ~16 GB per GPU."""
        result = estimator.model_weight_memory(precision="bf16", tp=4)
        # 32e9 * 2 bytes / 4 GPUs / 1024^3 = ~14.9 GB
        assert abs(result - 14.9) < 1.0

    def test_model_weight_fp8_tp4(self, estimator):
        """Verify: fp8 weights halve the memory."""
        bf16_mem = estimator.model_weight_memory(precision="bf16", tp=4)
        fp8_mem = estimator.model_weight_memory(precision="fp8", tp=4)
        assert abs(fp8_mem - bf16_mem / 2) < 0.5

    def test_model_weight_tp1_vs_tp4(self, estimator):
        """Verify: TP=1 uses 4x the memory of TP=4."""
        tp1 = estimator.model_weight_memory(precision="bf16", tp=1)
        tp4 = estimator.model_weight_memory(precision="bf16", tp=4)
        assert abs(tp1 / tp4 - 4.0) < 0.01

    def test_model_weight_pp2(self, estimator):
        """Verify: PP=2 halves the per-GPU memory."""
        pp1 = estimator.model_weight_memory(precision="bf16", tp=4, pp=1)
        pp2 = estimator.model_weight_memory(precision="bf16", tp=4, pp=2)
        assert abs(pp1 / pp2 - 2.0) < 0.01

    def test_kv_cache_per_token(self, estimator):
        """Verify the KV cache per token computation."""
        # 2 * 64 layers * 8 kv_heads * 128 head_dim * 2 bytes / tp=4
        # = 2 * 64 * 8 * 128 * 2 / 4 = 65536 bytes
        result = estimator.kv_cache_per_token(kv_dtype="auto", tp=4)
        assert result == 65536.0

    def test_kv_cache_fp8_halves(self, estimator):
        """Verify fp8 KV cache is half of auto (bf16)."""
        auto_kv = estimator.kv_cache_per_token(kv_dtype="auto", tp=4)
        fp8_kv = estimator.kv_cache_per_token(kv_dtype="fp8", tp=4)
        assert abs(fp8_kv - auto_kv / 2) < 1.0

    def test_kv_cache_int8_bytes(self, estimator):
        """Verify: int8 KV dtype uses 1 byte (a missing key previously silently fell back to 2 bytes)."""
        auto_kv = estimator.kv_cache_per_token(kv_dtype="auto", tp=4)
        int8_kv = estimator.kv_cache_per_token(kv_dtype="int8", tp=4)
        fp8_kv = estimator.kv_cache_per_token(kv_dtype="fp8", tp=4)
        assert abs(int8_kv - auto_kv / 2) < 1.0
        assert abs(int8_kv - fp8_kv) < 1.0

    def test_kv_cache_int4_bytes(self, estimator):
        """Verify: int4 KV dtype uses 0.5 byte."""
        auto_kv = estimator.kv_cache_per_token(kv_dtype="auto", tp=4)
        int4_kv = estimator.kv_cache_per_token(kv_dtype="int4", tp=4)
        assert abs(int4_kv - auto_kv / 4) < 1.0

    def test_kv_cache_auto_follows_model_precision(self, estimator):
        """Verify: kv_dtype=auto follows the model weight precision (fp8 weights -> 1 byte/token)."""
        auto_bf16 = estimator.kv_cache_per_token(
            kv_dtype="auto", tp=4, pp=1, precision="bf16"
        )
        auto_fp8 = estimator.kv_cache_per_token(
            kv_dtype="auto", tp=4, pp=1, precision="fp8"
        )
        assert abs(auto_bf16 - 2 * auto_fp8) < 1.0

    def test_kv_cache_pp_shards_layers(self, estimator):
        """Verify: after PP sharding, per-GPU KV cache is amortized by pp."""
        pp1 = estimator.kv_cache_per_token(kv_dtype="auto", tp=4, pp=1)
        pp2 = estimator.kv_cache_per_token(kv_dtype="auto", tp=4, pp=2)
        assert abs(pp1 / pp2 - 2.0) < 0.01

    def test_total_memory(self, estimator):
        """Verify the total memory estimate."""
        total = estimator.total_memory_per_gpu(
            precision="bf16",
            kv_dtype="auto",
            tp=4,
            pp=1,
            max_num_seqs=64,
            context_length=4096,
        )
        # model_weight(~14.9) + kv(64*4096*65536/1024^3 ~16.0) + runtime(7) + 10% safety
        assert total > 0
        assert total < 80  # should be smaller than a single H800

    def test_feasible_tp4_h800(self, estimator):
        """Verify: tp=4, H800 80GB, bf16 should be feasible."""
        feasible, mem = estimator.is_feasible(
            precision="bf16",
            kv_dtype="auto",
            tp=4,
            pp=1,
            max_num_seqs=32,
            context_length=4096,
            gpu_memory_gb=80,
        )
        assert feasible is True
        assert mem < 80

    def test_infeasible_tp1_bf16(self, estimator):
        """Verify: tp=1, bf16 is infeasible on a 48GB GPU."""
        feasible, mem = estimator.is_feasible(
            precision="bf16",
            kv_dtype="auto",
            tp=1,
            pp=1,
            max_num_seqs=64,
            context_length=4096,
            gpu_memory_gb=48,
        )
        assert feasible is False
        assert mem > 48

    def test_concurrency_affects_memory(self, estimator):
        """Verify: higher concurrency -> more memory."""
        mem_low = estimator.total_memory_per_gpu(
            precision="bf16",
            kv_dtype="auto",
            tp=4,
            pp=1,
            max_num_seqs=16,
            context_length=4096,
        )
        mem_high = estimator.total_memory_per_gpu(
            precision="bf16",
            kv_dtype="auto",
            tp=4,
            pp=1,
            max_num_seqs=128,
            context_length=4096,
        )
        assert mem_high > mem_low

    def test_context_length_affects_memory(self, estimator):
        """Verify: longer context length -> more memory."""
        mem_short = estimator.total_memory_per_gpu(
            precision="bf16",
            kv_dtype="auto",
            tp=4,
            pp=1,
            max_num_seqs=32,
            context_length=2048,
        )
        mem_long = estimator.total_memory_per_gpu(
            precision="bf16",
            kv_dtype="auto",
            tp=4,
            pp=1,
            max_num_seqs=32,
            context_length=16384,
        )
        assert mem_long > mem_short
