"""GPU compute capability (sm version) lookup.

backends.yaml contains constraints like "fp8 requires gpu_arch >= sm_89", but
constraints are free-form text and never parsed: on A100 (sm_80) fp8 precision /
fp8 KV was still recommended, yet vLLM has no fp8 kernels on sm_80, so such a
plan fails at engine initialization. This table maps "known GPU -> sm version"
so the generation stage can actually prune precisions unsupported by the
hardware.

Unknown models return None (no guessing): prefer passing through with a warning
over deciding on the user's behalf that their card is unsupported.
"""

# Match by name in descending length order, so "a10" doesn't greedily match "a100-80gb"
GPU_COMPUTE_CAPABILITY: dict[str, tuple[int, int]] = {
    "h200": (9, 0),
    "h100": (9, 0),
    "h800": (9, 0),
    "b200": (10, 0),
    "a100": (8, 0),
    "a800": (8, 0),
    "a30": (8, 0),
    "l40s": (8, 9),
    "l40": (8, 9),
    "l20": (8, 9),
    "l4": (8, 9),
    "a10g": (8, 6),
    "a10": (8, 6),
}

# Minimum requirement for fp8 (weights and KV cache): Ada / Hopper or newer
FP8_MIN_CAPABILITY = (8, 9)


def compute_capability(gpu_type: str) -> tuple[int, int] | None:
    """Infer the sm version from gpu_type (e.g. "A100-80GB"); unknown models return None."""
    name = gpu_type.lower()
    for key in sorted(GPU_COMPUTE_CAPABILITY, key=len, reverse=True):
        if key in name:
            return GPU_COMPUTE_CAPABILITY[key]
    return None


def supports_fp8(gpu_type: str) -> bool | None:
    """Whether the card supports fp8; unknown models return None (no verdict)."""
    capability = compute_capability(gpu_type)
    if capability is None:
        return None
    return capability >= FP8_MIN_CAPABILITY
