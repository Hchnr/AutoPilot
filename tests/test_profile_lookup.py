"""Profile lookup tests."""

import pytest

from autopilot.estimator.profile_lookup import ProfileLookup
from autopilot.models.profile import (
    DEFAULT_COMMUNICATION_PENALTY,
    ProfilesConfig,
    RuntimeProfile,
)


@pytest.fixture
def profiles():
    return ProfilesConfig(
        profiles=[
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="bf16",
                tp=2,
                maximum_prefill_tokens_per_second=13000,
                maximum_decode_tokens_per_second=2000,
                base_ttft_ms=200,
                base_itl_ms=22,
            ),
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="bf16",
                tp=8,
                maximum_prefill_tokens_per_second=40000,
                maximum_decode_tokens_per_second=5000,
                base_ttft_ms=180,
                base_itl_ms=20,
            ),
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="fp8",
                tp=4,
                maximum_prefill_tokens_per_second=30000,
                maximum_decode_tokens_per_second=4200,
                base_ttft_ms=130,
                base_itl_ms=16,
            ),
        ]
    )


class TestProfileLookup:
    """Profile lookup test suite."""

    def test_exact_match(self, profiles):
        """Verify: exact match."""
        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("H800-80GB", "vllm", "fp8", 4)
        assert result.source == "exact"
        assert result.confidence == 1.0
        assert result.profile.tp == 4

    def test_interpolation(self, profiles):
        """Verify: interpolation across TPs on the same GPU."""
        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("H800-80GB", "vllm", "bf16", 4)
        assert result.source == "interpolated"
        assert result.confidence < 1.0
        # Interpolated throughput must lie between tp=2 and tp=8
        assert result.profile.maximum_prefill_tokens_per_second > 13000
        assert result.profile.maximum_prefill_tokens_per_second < 40000

    def test_missing_falls_to_default(self, profiles):
        """Verify: completely missing combos fall back to conservative default."""
        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("UNKNOWN-GPU", "unknown_backend", "int4", 16)
        assert result.source == "default"
        assert result.confidence <= 0.3

    def test_low_confidence_on_scaled(self, profiles):
        """Verify: cross-GPU scaling yields low confidence."""
        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("L40S-48GB", "vllm", "bf16", 2)
        assert result.confidence < 0.8

    def test_repeated_lookup_hits_cache(self, profiles, caplog):
        """Regression: repeated lookups with the same arguments are counted/recorded
        once and return the same result.

        In the plan flow, the candidate generator and the scorer each look up the
        same (gpu, backend, precision, tp); without caching, the same combo would
        be double-counted as degraded and appear twice in the details.
        """
        import logging

        lookup = ProfileLookup(profiles=profiles)
        with caplog.at_level(logging.DEBUG):
            first = lookup.lookup("UNKNOWN-GPU", "unknown_backend", "int4", 16)
            second = lookup.lookup("UNKNOWN-GPU", "unknown_backend", "int4", 16)
        assert first is second
        assert lookup.source_counts["default"] == 1
        assert lookup.degraded_combos["default"] == [
            ("UNKNOWN-GPU", "unknown_backend", "int4", 16)
        ]
        # Per-combo detail is DEBUG: a single lookup must not emit WARNING
        # (otherwise the sample run would spam the console on first pass)
        details = [
            r
            for r in caplog.records
            if "conservative defaults" in r.getMessage() and r.levelno == logging.DEBUG
        ]
        assert len(details) == 1
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    def test_scaled_pick_is_conservative_on_tie(self):
        """Regression: the cross-GPU scaling baseline picks the **lowest-throughput**
        profile when TP distances tie.

        Ties previously resolved to the highest-throughput profile, equivalent to
        extrapolating a weaker card from the strongest GPU's measurements: querying
        L40S-48GB (weaker than both) would get H100 throughput x0.8, 3.3x more
        optimistic than the most conservative choice, making an SLO-infeasible
        configuration look feasible.
        """
        lookup = ProfileLookup(
            profiles=ProfilesConfig(
                profiles=[
                    RuntimeProfile(
                        gpu_type="H100-80GB",
                        backend="vllm",
                        precision="bf16",
                        tp=8,
                        maximum_prefill_tokens_per_second=60000.0,
                        maximum_decode_tokens_per_second=20000.0,
                        base_ttft_ms=200.0,
                        base_itl_ms=20.0,
                    ),
                    RuntimeProfile(
                        gpu_type="A100-40GB",
                        backend="vllm",
                        precision="bf16",
                        tp=8,
                        maximum_prefill_tokens_per_second=20000.0,
                        maximum_decode_tokens_per_second=6000.0,
                        base_ttft_ms=250.0,
                        base_itl_ms=25.0,
                    ),
                ]
            )
        )
        result = lookup.lookup("L40S-48GB", "vllm", "bf16", 8)
        assert result.source == "scaled"
        # Takes A100 (6000), not H100 (20000), plus the 0.8 conservative penalty
        assert result.profile.maximum_decode_tokens_per_second == 6000.0 * 0.8
        assert result.profile.maximum_prefill_tokens_per_second == 20000.0 * 0.8

    def test_default_profile_uses_shared_penalty_constant(self, unmatched_profiles):
        """Regression: the communication penalty used by the "no matching
        profile" fallback must share the same source as the model default.

        This file previously hardcoded pcie=1.5 while the RuntimeProfile default
        and the docs (PCIe 1.3~1.4) both use 1.35; a third set of numbers for the same
        concept made default-tier latency estimates 11% slower than documented.
        """
        result = ProfileLookup(profiles=unmatched_profiles).lookup(
            "H800-80GB", "vllm", "bf16", 1
        )
        assert result.source == "default"
        assert result.profile.communication_penalty == DEFAULT_COMMUNICATION_PENALTY
        assert result.profile.communication_penalty["pcie"] == 1.35

    def test_interpolated_penalty_is_not_optimistic(self):
        """Regression: after TP interpolation, the communication penalty takes
        the larger of the two tiers and must not be more optimistic than either
        measured tier.

        Previously the whole bundle took the lower tier: when two profiles declared
        different pcie penalties (1.33 vs 1.4), the interpolated result was more
        optimistic than the upper tier and latency was systematically
        underestimated.
        """
        lookup = ProfileLookup(
            profiles=ProfilesConfig(
                profiles=[
                    RuntimeProfile(
                        gpu_type="H800-80GB",
                        backend="vllm",
                        precision="bf16",
                        tp=4,
                        maximum_prefill_tokens_per_second=10000.0,
                        maximum_decode_tokens_per_second=2000.0,
                        base_ttft_ms=200.0,
                        base_itl_ms=20.0,
                        communication_penalty={"nvlink": 1.0, "pcie": 1.33},
                    ),
                    RuntimeProfile(
                        gpu_type="H800-80GB",
                        backend="vllm",
                        precision="bf16",
                        tp=8,
                        maximum_prefill_tokens_per_second=18000.0,
                        maximum_decode_tokens_per_second=3600.0,
                        base_ttft_ms=180.0,
                        base_itl_ms=18.0,
                        communication_penalty={"nvlink": 1.0, "pcie": 1.4},
                    ),
                ]
            )
        )
        result = lookup.lookup("H800-80GB", "vllm", "bf16", 6)
        assert result.source == "interpolated"
        assert result.profile.communication_penalty["pcie"] == 1.4
        assert result.profile.communication_penalty["nvlink"] == 1.0

    def test_no_matching_profiles(self, unmatched_profiles):
        """Verify: profiles exist but none matches — no crash, degrade to
        conservative default."""
        lookup = ProfileLookup(profiles=unmatched_profiles)
        result = lookup.lookup("H800-80GB", "vllm", "bf16", 4)
        assert result.source == "default"
        assert result.confidence <= 0.3
        assert result.profile is not None
        assert lookup.default_hits == 1

    def test_source_counts_dedup_repeated_lookup(self, unmatched_profiles):
        """Regression: repeated lookups of the same combo are counted once.

        The candidate generator and the scorer each look up the same combo;
        counting per call would double the "N combos lack a calibrated profile"
        figure in the no-solution hint.
        """
        lookup = ProfileLookup(unmatched_profiles)
        for _ in range(3):
            lookup.lookup("H800-80GB", "vllm", "bf16", 4)
        assert lookup.default_hits == 1
        assert sum(lookup.source_counts.values()) == 1

    def test_default_overhead_matches_shared_constant(self, profiles):
        """Regression: the default runtime overhead used by the "no matching
        profile" fallback must share the same source as the global default.

        Previously _default_profile hardcoded 8.0 while the candidate generator
        fell back to DEFAULT_RUNTIME_OVERHEAD_GB=7.0 when no profile_lookup was
        provided: the same "no data" scenario produced two different default
        overheads for memory feasibility/peak estimates depending on the call
        path.
        """
        from autopilot.estimator.memory import DEFAULT_RUNTIME_OVERHEAD_GB
        from autopilot.planner.candidate_generator import (
            _resolve_profile,
            _resolve_runtime_overhead,
        )

        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("UNKNOWN-GPU", "unknown_backend", "int4", 16)
        assert result.source == "default"
        assert result.profile.runtime_memory_overhead_gb == DEFAULT_RUNTIME_OVERHEAD_GB
        # The two fallback paths (with/without lookup) must yield the same default
        # overhead
        assert _resolve_runtime_overhead(
            _resolve_profile(lookup, "UNKNOWN-GPU", "unknown_backend", "int4", 16)
        ) == _resolve_runtime_overhead(_resolve_profile(None, "UNKNOWN-GPU", "unknown_backend", "int4", 16))

    def test_single_config_scales_tp_not_cross_gpu(self):
        """Verify: with a single profile for a GPU/backend/precision, scaling
        should be by TP (high confidence), not cross-GPU scaling (low confidence
        plus an incorrect 0.8 factor)."""
        profiles = ProfilesConfig(
            profiles=[
                RuntimeProfile(
                    gpu_type="H800-80GB",
                    backend="vllm",
                    precision="bf16",
                    tp=2,
                    maximum_prefill_tokens_per_second=13000,
                    maximum_decode_tokens_per_second=2000,
                    base_ttft_ms=200,
                    base_itl_ms=22,
                ),
            ]
        )
        lookup = ProfileLookup(profiles=profiles)
        result = lookup.lookup("H800-80GB", "vllm", "bf16", 4)
        # Should be TP scaling (interpolated, conf=0.7), and prefill throughput
        # scaled up by the tp ratio, not down
        assert result.source == "interpolated"
        assert result.confidence == 0.7
        assert result.profile.tp == 4
        assert result.profile.maximum_prefill_tokens_per_second > 13000

    def test_scale_gpu_accounts_for_target_tp(self):
        """Verify: under cross-GPU scaling, different target TPs must yield
        different throughputs.

        Regression: _scale_gpu previously multiplied the nearest-TP baseline by
        0.8 directly, ignoring the target TP, so tp=4 and tp=8 returned identical
        throughput.
        """
        profiles = ProfilesConfig(
            profiles=[
                RuntimeProfile(
                    gpu_type="H800-80GB",
                    backend="vllm",
                    precision="fp8",
                    tp=4,
                    maximum_prefill_tokens_per_second=30000,
                    maximum_decode_tokens_per_second=4200,
                    base_ttft_ms=130,
                    base_itl_ms=16,
                ),
            ]
        )
        lookup = ProfileLookup(profiles=profiles)
        scaled_tp4 = lookup.lookup("L40S-48GB", "vllm", "fp8", 4)
        scaled_tp8 = lookup.lookup("L40S-48GB", "vllm", "fp8", 8)
        assert scaled_tp4.source == "scaled"
        assert scaled_tp8.source == "scaled"
        # Larger TP -> higher prefill throughput (TP scaling stacked on the
        # cross-GPU penalty)
        assert (
            scaled_tp8.profile.maximum_prefill_tokens_per_second
            > scaled_tp4.profile.maximum_prefill_tokens_per_second
        )

    def test_invalid_profile_tp_rejected(self):
        """Verify: profiles with tp<1 are rejected at construction time
        (avoiding division by zero in _scale_tp)."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            RuntimeProfile(
                gpu_type="g",
                backend="b",
                precision="fp8",
                tp=0,
                maximum_prefill_tokens_per_second=1000,
                maximum_decode_tokens_per_second=100,
                base_ttft_ms=1,
                base_itl_ms=1,
            )

    def test_source_confidence_mapping_matches_docs(self, profiles):
        """Regression: the source→confidence mapping must match docs/plan.md §4.6.

        The docs once wrote the labels as fact/estimated/assumed/unverified,
        which did not match the code's actual
        exact/interpolated/scaled/default. This test pins the four-tier mapping
        to prevent the docs or the code from drifting again.
        """
        lookup = ProfileLookup(profiles=profiles)
        assert lookup.lookup("H800-80GB", "vllm", "fp8", 4).confidence == 1.0
        assert lookup.lookup("H800-80GB", "vllm", "bf16", 4).confidence == 0.7
        assert lookup.lookup("L40S-48GB", "vllm", "bf16", 2).confidence == 0.5
        assert lookup.lookup("UNKNOWN", "unknown", "int4", 16).confidence == 0.3

        expected = {
            "exact": 1.0,
            "interpolated": 0.7,
            "scaled": 0.5,
            "default": 0.3,
        }
        for gpu, backend, precision, tp in [
            ("H800-80GB", "vllm", "fp8", 4),
            ("H800-80GB", "vllm", "bf16", 4),
            ("L40S-48GB", "vllm", "bf16", 2),
            ("UNKNOWN", "unknown", "int4", 16),
        ]:
            r = lookup.lookup(gpu, backend, precision, tp)
            assert expected[r.source] == r.confidence


class TestCommunicationPenalty:
    """communication_penalty validation.

    Regression: the scorer looks up this dict by pool.topology; unknown keys
    (typos) were silently ignored, missing keys fell back to a hardcoded 1.2,
    and non-positive penalties produced physically meaningless non-positive
    latencies.
    """

    def _make(self, penalty):
        return RuntimeProfile(
            gpu_type="H800-80GB",
            backend="vllm",
            precision="bf16",
            tp=4,
            maximum_prefill_tokens_per_second=24000,
            maximum_decode_tokens_per_second=3600,
            base_ttft_ms=150,
            base_itl_ms=18,
            communication_penalty=penalty,
        )

    def test_valid_penalty_accepted(self):
        p = self._make({"nvlink": 1.0, "pcie": 1.35})
        assert p.communication_penalty["pcie"] == 1.35

    def test_default_accepted(self):
        assert RuntimeProfile(
            gpu_type="g",
            backend="vllm",
            precision="bf16",
            tp=4,
            maximum_prefill_tokens_per_second=100,
            maximum_decode_tokens_per_second=100,
            base_ttft_ms=10,
            base_itl_ms=1,
        ).communication_penalty == {"nvlink": 1.0, "pcie": 1.35}

    @pytest.mark.parametrize("bad_key", ["pci-e", "PCIe", "nvlnk", "ib", ""])
    def test_unknown_topology_key_rejected(self, bad_key):
        """Regression: an extra unknown key on top of all known topologies must
        be rejected by the "unknown key" branch.

        Note that both nvlink and pcie must be given; otherwise the "missing
        key" branch fires first and the unknown-key detection is never tested.
        """
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="unknown topology keys"):
            self._make({"nvlink": 1.0, "pcie": 1.35, bad_key: 1.0})

    @pytest.mark.parametrize("partial", [{"nvlink": 1.0}, {"pcie": 1.35}])
    def test_incomplete_topology_mapping_rejected(self, partial):
        """Regression: omitting a topology would silently fall back to the
        scorer's hardcoded 1.2 penalty."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            self._make(partial)

    @pytest.mark.parametrize("factor", [0.0, -1.0, -0.5])
    def test_non_positive_factor_rejected(self, factor):
        """Regression: non-positive penalties must be rejected (physically
        they yield non-positive TTFT/ITL).

        All known topologies must be covered so the "non-positive value"
        branch fires instead of the missing-key branch.
        """
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="must be positive"):
            self._make({"nvlink": factor, "pcie": 1.35})


class TestProfilePrecision:
    """profile.precision value validation.

    Regression: ProfileLookup matches precision exactly; a typo (e.g. ``FP8``)
    would silently fail the exact match and degrade to the conservative
    default (confidence 1.0→0.3, throughput severely underestimated).
    """

    def _make(self, precision):
        return RuntimeProfile(
            gpu_type="H800-80GB",
            backend="vllm",
            precision=precision,
            tp=4,
            maximum_prefill_tokens_per_second=24000,
            maximum_decode_tokens_per_second=3600,
            base_ttft_ms=150,
            base_itl_ms=18,
        )

    @pytest.mark.parametrize("ok", ["bf16", "fp16", "fp8", "int8", "int4"])
    def test_known_precision_accepted(self, ok):
        assert self._make(ok).precision == ok

    @pytest.mark.parametrize("bad", ["FP8", "bf-16", "fp8 ", "f16", ""])
    def test_unknown_precision_rejected(self, bad):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            self._make(bad)


class TestCrossGpuCap:
    """Cross-GPU scaling results are capped at the best measured tier of the
    same card.

    Regression: the scaling baseline comes from another card, and a uniform
    x0.8/x1.2 discount cannot know whether the target card is stronger or
    weaker. Querying L40S-48GB/vllm/bf16 used the H800 bf16 measurement as the
    baseline; after discounting, the throughput exceeded the measured fp8
    tier on the same L40S and the latency was lower (bf16 faster than fp8 is
    physically impossible), letting bf16 win the ranking and consume more
    memory.
    """

    @pytest.fixture
    def profiles(self):
        return ProfilesConfig(
            profiles=[
                # Baseline card (stronger): bf16 measured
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
                ),
                # Target card (weaker): only fp8 measured
                RuntimeProfile(
                    gpu_type="L40S-48GB",
                    backend="vllm",
                    precision="fp8",
                    tp=4,
                    maximum_prefill_tokens_per_second=15000,
                    maximum_decode_tokens_per_second=2200,
                    base_ttft_ms=250,
                    base_itl_ms=28,
                    runtime_memory_overhead_gb=5,
                ),
            ]
        )

    def test_estimate_never_beats_same_card_measured(self, profiles):
        lookup = ProfileLookup(profiles=profiles)
        measured = lookup.lookup("L40S-48GB", "vllm", "fp8", 4)
        estimate = lookup.lookup("L40S-48GB", "vllm", "bf16", 4)
        assert estimate.source == "scaled"
        assert (
            estimate.profile.maximum_prefill_tokens_per_second
            <= measured.profile.maximum_prefill_tokens_per_second
        )
        assert (
            estimate.profile.maximum_decode_tokens_per_second
            <= measured.profile.maximum_decode_tokens_per_second
        )
        assert estimate.profile.base_ttft_ms >= measured.profile.base_ttft_ms
        assert estimate.profile.base_itl_ms >= measured.profile.base_itl_ms

    @pytest.mark.parametrize("tp", [1, 2, 8])
    def test_cap_applies_beyond_measured_tp(self, profiles, tp):
        """Only tp=4 is measured: other TPs are TP-scaled to the target tp before
        capping, to avoid distorted cross-TP comparisons."""
        lookup = ProfileLookup(profiles=profiles)
        measured = lookup.lookup("L40S-48GB", "vllm", "fp8", tp)
        estimate = lookup.lookup("L40S-48GB", "vllm", "bf16", tp)
        assert (
            estimate.profile.maximum_prefill_tokens_per_second
            <= measured.profile.maximum_prefill_tokens_per_second
        )
        assert estimate.profile.base_ttft_ms >= measured.profile.base_ttft_ms

    def test_overhead_not_lower_than_measured(self, profiles):
        """Runtime overhead is a "card + backend" property: the estimate must
        not be lower than the measured value on the same card."""
        lookup = ProfileLookup(profiles=profiles)
        estimate = lookup.lookup("L40S-48GB", "vllm", "bf16", 4)
        assert estimate.profile.runtime_memory_overhead_gb >= 5

    def test_cap_skipped_without_same_card_measurement(self, profiles):
        """When the target card has no measured tier, skip the cap and keep the
        original cross-GPU scaling behavior."""
        lookup = ProfileLookup(profiles=profiles)
        estimate = lookup.lookup("A100-40GB", "vllm", "bf16", 4)
        assert estimate.source == "scaled"
        # Baseline H800 bf16 24000 x 0.8; no same-card measurement to cap against
        assert estimate.profile.maximum_prefill_tokens_per_second == pytest.approx(
            24000 * 0.8
        )


def test_lookup_with_no_matching_profile_falls_back_to_conservative_default(
    unmatched_profiles,
):
    """Regression: when no profile matches, fall back to the conservative
    default (source=default) without raising."""
    lookup = ProfileLookup(unmatched_profiles)
    result = lookup.lookup(
        gpu_type="H800-80GB", backend="vllm", precision="bf16", tp=4
    )
    assert result.source == "default"
    assert result.confidence == 0.3


def test_empty_profiles_rejected():
    """Regression: an empty profile list is rejected at the model boundary.

    An empty list does not error, but silently degrades every lookup to the
    conservative default, surfacing only as "no feasible plan" — the user
    would switch pools/add cards instead of completing the profiles.
    """
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="profiles must not be empty"):
        ProfilesConfig(profiles=[])


def test_degradation_warning_none_when_every_lookup_is_exact(profiles):
    """Regression: no aggregate warning when every lookup is an exact hit
    (the happy path stays quiet)."""
    lookup = ProfileLookup(profiles=profiles)
    lookup.lookup("H800-80GB", "vllm", "fp8", 4)
    lookup.lookup("H800-80GB", "vllm", "bf16", 2)
    assert lookup.degraded_hits == 0
    assert lookup.degradation_warning() is None


def test_degradation_warning_aggregates_combinations(profiles):
    """Regression: multiple degraded combos are aggregated into one message,
    stating the gap size and examples to fill.

    Emitting one WARNING per combo would print a dozen lines on the sample
    scenario's first run, with no clue which profiles to add; the summary
    must state the combo count, the gpu/backend/precision kinds involved,
    and examples.
    """
    lookup = ProfileLookup(profiles=profiles)
    for tp in (1, 2, 4, 8):
        # 4 tp values of the same config: no sglang profiles at all -> conservative default
        lookup.lookup("H800-80GB", "sglang", "fp8", tp)
    # A different config degraded for a different reason: cross-GPU scaling
    lookup.lookup("L40S-48GB", "vllm", "bf16", 4)

    message = lookup.degradation_warning()
    assert message is not None
    assert "4 combos" in message  # 4 conservative defaults
    assert "1 combos" in message  # 1 cross-GPU scaling
    assert "involving 2 gpu/backend/precision kinds" in message
    assert "H800-80GB/sglang/fp8" in message
    assert "L40S-48GB/vllm/bf16" in message


def test_degradation_warning_caps_samples(profiles):
    """Regression: the number of examples in the summary is capped so a large
    number of missing profiles does not turn it back into a long log."""
    lookup = ProfileLookup(profiles=profiles)
    for precision in ("fp8", "bf16", "int8", "int4"):
        lookup.lookup("H800-80GB", "sglang", precision, 4)

    message = lookup.degradation_warning()
    assert message is not None
    assert message.count("H800-80GB/sglang/") <= 3
