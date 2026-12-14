"""跨测试文件共享的 fixture."""

import pytest

from autopilot.models.profile import ProfilesConfig, RuntimeProfile


@pytest.fixture
def unmatched_profiles() -> ProfilesConfig:
    """一份与任何被测集群都不匹配的画像.

    用于覆盖「查不到 profile → 保守默认」的降级路径：空画像列表在加载边界就被
    拒绝（``ProfilesConfig.validate_non_empty``），因此用一张不存在的 GPU 型号 +
    不存在的后端名来制造同样的降级。后端名取 ``ghost-runtime``：跨 GPU 缩放只
    比较 backend/precision，用 vllm/sglang 会命中缩放档（confidence 0.5）而不是
    默认档（0.3），测不到想测的分支。
    """
    return ProfilesConfig(
        profiles=[
            RuntimeProfile(
                gpu_type="Ghost-GPU-0GB",
                backend="ghost-runtime",
                precision="bf16",
                tp=4,
                maximum_prefill_tokens_per_second=1000,
                maximum_decode_tokens_per_second=100,
                base_ttft_ms=1000,
                base_itl_ms=100,
            )
        ]
    )
