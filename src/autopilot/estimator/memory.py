"""Memory estimator."""

from autopilot.models.model_spec import ModelSpec

# bytes per parameter for each precision
PRECISION_BYTES: dict[str, float] = {
    "bf16": 2,
    "fp16": 2,
    "fp8": 1,
    "int8": 1,
    "int4": 0.5,
}

# bytes for each KV cache dtype (auto follows the model precision; handled at the call site)
KV_DTYPE_BYTES: dict[str, float] = {
    "bf16": 2,
    "fp16": 2,
    "fp8": 1,
    "int8": 1,
    "int4": 0.5,
}

# Default runtime overhead (GB): empirical value for H-series vLLM
DEFAULT_RUNTIME_OVERHEAD_GB = 7.0
MEMORY_MARGIN_FRACTION = 0.10
MEMORY_FIT_FRACTION = 0.95


class MemoryEstimator:
    """Memory estimator computing per-item memory usage from the model spec."""

    def __init__(self, model: ModelSpec):
        self.model = model

    def model_weight_memory(self, precision: str, tp: int, pp: int = 1) -> float:
        """Model weight memory (GB per GPU).

        Formula: param_count * bytes_per_param / tp / pp / 1024^3
        (GiB convention, consistent with the GPU memory capacity field)
        """
        bytes_per_param = PRECISION_BYTES.get(precision, 2)
        total_bytes = self.model.param_count * bytes_per_param
        per_gpu_bytes = total_bytes / tp / pp
        return per_gpu_bytes / (1024**3)

    def kv_cache_per_token(
        self, kv_dtype: str, tp: int, pp: int = 1, precision: str = "bf16"
    ) -> float:
        """KV cache memory per token (bytes per GPU).

        Formula: 2 * num_layers * num_kv_heads * head_dim * kv_dtype_bytes / tp / pp
        After PP sharding, each GPU holds only num_layers/pp layers of KV.
        """
        if kv_dtype == "auto":
            # In auto mode, follow the model weight precision
            kv_bytes = PRECISION_BYTES.get(precision, 2)
        else:
            kv_bytes = KV_DTYPE_BYTES.get(kv_dtype, 2)

        return (
            2  # K + V
            * self.model.num_layers
            * self.model.num_kv_heads
            * self.model.head_dim
            * kv_bytes
            / tp
            / pp
        )

    def kv_cache_memory(
        self,
        kv_dtype: str,
        tp: int,
        max_num_seqs: int,
        context_length: int,
        pp: int = 1,
        precision: str = "bf16",
    ) -> float:
        """Total KV cache memory (GB per GPU).

        Formula: kv_per_token * max_num_seqs * context_length / 1024^3
        """
        per_token = self.kv_cache_per_token(kv_dtype, tp, pp, precision)
        total_bytes = per_token * max_num_seqs * context_length
        return total_bytes / (1024**3)

    def total_memory_per_gpu(
        self,
        precision: str,
        kv_dtype: str,
        tp: int,
        pp: int,
        max_num_seqs: int,
        context_length: int,
        runtime_overhead_gb: float = DEFAULT_RUNTIME_OVERHEAD_GB,
    ) -> float:
        """Total memory estimate (GB per GPU).

        Formula: model_weight + kv_cache + runtime_overhead + safety_margin
        """
        weight_mem = self.model_weight_memory(precision, tp, pp)
        kv_mem = self.kv_cache_memory(
            kv_dtype, tp, max_num_seqs, context_length, pp, precision
        )
        subtotal = weight_mem + kv_mem + runtime_overhead_gb
        safety_margin = subtotal * MEMORY_MARGIN_FRACTION
        return subtotal + safety_margin

    def is_feasible(
        self,
        precision: str,
        kv_dtype: str,
        tp: int,
        pp: int,
        max_num_seqs: int,
        context_length: int,
        gpu_memory_gb: float,
        runtime_overhead_gb: float = DEFAULT_RUNTIME_OVERHEAD_GB,
    ) -> tuple[bool, float]:
        """Whether a configuration fits within GPU memory.

        Returns:
            (is_feasible, estimated_memory_gb)
        """
        estimated = self.total_memory_per_gpu(
            precision=precision,
            kv_dtype=kv_dtype,
            tp=tp,
            pp=pp,
            max_num_seqs=max_num_seqs,
            context_length=context_length,
            runtime_overhead_gb=runtime_overhead_gb,
        )
        # Use 95% of GPU memory as the upper limit
        return estimated <= gpu_memory_gb * MEMORY_FIT_FRACTION, estimated
