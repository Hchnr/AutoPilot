"""GPU 计算能力（sm 版本）查询.

backends.yaml 里写了「fp8 requires gpu_arch >= sm_89」这类约束，但 constraints 只是
自由文本、从未被解析：A100（sm_80）上照样推荐 fp8 精度 / fp8 KV，而 vLLM 在 sm_80
上根本没有 fp8 kernel，这份方案到引擎初始化就会失败。这里把「已知显卡 → sm 版本」
建成单表，让生成阶段真的能剪掉硬件不支持的精度。

未知型号返回 None（不猜）：宁可放行并告警，也不替用户判定他的卡不支持。
"""

# 按名称长度降序匹配，避免 "a10" 抢先吃掉 "a100-80gb"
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

# fp8（权重与 KV cache）的最低要求：Ada / Hopper 及以上
FP8_MIN_CAPABILITY = (8, 9)


def compute_capability(gpu_type: str) -> tuple[int, int] | None:
    """从 gpu_type（如 "A100-80GB"）推断 sm 版本；未知型号返回 None."""
    name = gpu_type.lower()
    for key in sorted(GPU_COMPUTE_CAPABILITY, key=len, reverse=True):
        if key in name:
            return GPU_COMPUTE_CAPABILITY[key]
    return None


def supports_fp8(gpu_type: str) -> bool | None:
    """该卡是否支持 fp8；型号未知时返回 None（不做判断）."""
    capability = compute_capability(gpu_type)
    if capability is None:
        return None
    return capability >= FP8_MIN_CAPABILITY
