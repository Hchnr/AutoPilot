"""Fixtures shared across test files."""

import pytest

from autopilot.models.profile import ProfilesConfig, RuntimeProfile


@pytest.fixture
def unmatched_profiles() -> ProfilesConfig:
    """A profile set that matches none of the clusters under test.

    Covers the "no profile found -> conservative default" degradation path:
    an empty profile list is rejected at the loading boundary
    (``ProfilesConfig.validate_non_empty``), so a nonexistent GPU model +
    nonexistent backend name is used to produce the same degradation. The
    backend name is ``ghost-runtime``: cross-GPU scaling only compares
    backend/precision, so vllm/sglang would hit the scaling tier
    (confidence 0.5) instead of the default tier (0.3), missing the branch
    under test.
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
