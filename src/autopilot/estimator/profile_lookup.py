"""Profile lookup and missing-profile handling."""

import logging
from collections import Counter

from autopilot.estimator.memory import DEFAULT_RUNTIME_OVERHEAD_GB
from autopilot.models.profile import (
    DEFAULT_COMMUNICATION_PENALTY,
    ProfilesConfig,
    RuntimeProfile,
)

logger = logging.getLogger(__name__)

#: Degraded sources that carry "insufficient calibration data" semantics -> labels in the summary warning.
#: TP interpolation is not among them: TP extrapolation on the same GPU/backend/precision
#: is a normal path (confidence 0.7 is already visible in the report's Confidence
#: section); listing it in the warning would only add noise.
DEGRADED_SOURCES = {"scaled": "cross-GPU scaling", "default": "conservative defaults"}

#: Maximum number of example combos listed in the summary warning (full list goes to DEBUG logs).
MAX_DEGRADED_SAMPLES = 3


class ProfileLookupResult:
    """Profile lookup result, including confidence."""

    def __init__(
        self,
        profile: RuntimeProfile,
        source: str,  # "exact" | "interpolated" | "scaled" | "default"
        confidence: float,
    ):
        self.profile = profile
        self.source = source
        self.confidence = confidence


class ProfileLookup:
    """Profile lookup engine with multi-level fallback.

    Lookup results are cached by ``(gpu_type, backend, precision, tp)``: the same
    parameter set is queried twice in the Plan flow — once by the candidate
    generator (runtime overhead/throughput) and once by the scorer (latency/
    headroom). Without caching, the same degradation warning would be printed
    twice — looking like two independent problems in the logs — and the
    interpolation/scaling math would be redone.
    """

    def __init__(self, profiles: ProfilesConfig):
        self.profiles = profiles.profiles
        self._cache: dict[tuple[str, str, str, int], ProfileLookupResult] = {}
        # Per-source match counts (exact/interpolated/scaled/default), deduplicated
        # by query combo: when there is no solution we need to answer "was this
        # conclusion built on default profiles with no calibration data?"
        self.source_counts: Counter[str] = Counter()
        # Details of degraded combos: warning per combo made a single warmup
        # of 3 sample scenarios print a dozen lines about the same thing;
        # aggregating into one summary (see degradation_warning) is the only
        # actionable form.
        self.degraded_combos: dict[str, list[tuple[str, str, str, int]]] = {}

    @property
    def default_hits(self) -> int:
        """Number of query combos with no calibration data at all (conservative default profiles)."""
        return self.source_counts["default"]

    @property
    def degraded_hits(self) -> int:
        """Number of query combos missing calibration data (cross-GPU scaling + conservative defaults)."""
        return sum(len(v) for v in self.degraded_combos.values())

    def degradation_warning(self) -> str | None:
        """Aggregate per-combo degradations into one summary; returns ``None`` when there are none.

        Problems like "no profile for sglang/fp8 on either H800 or L40S" trigger a
        degradation for every tp; warning per combo floods the log without
        showing which profiles to add. The summary states "how many combos /
        how many gpu+backend+precision / which samples" so the user knows
        exactly one profiling round to run.
        """
        if not self.degraded_combos:
            return None

        parts: list[str] = []
        samples: list[str] = []
        seen_configs: set[tuple[str, str, str]] = set()
        for source, label in DEGRADED_SOURCES.items():
            combos = self.degraded_combos.get(source, [])
            if not combos:
                continue
            configs = {(g, b, p) for g, b, p, _ in combos}
            seen_configs |= configs
            parts.append(f"{label} {len(combos)} combos")
            for gpu, backend, precision, _ in combos:
                if len(samples) >= MAX_DEGRADED_SAMPLES:
                    break
                name = f"{gpu}/{backend}/{precision}"
                if name not in samples:
                    samples.append(name)

        message = (
            f"insufficient profile coverage: {self.degraded_hits} "
            "(gpu_type, backend, precision, tp) combos have no calibrated profile"
            f" ({'; '.join(parts)}; involving {len(seen_configs)} gpu/backend/precision kinds), "
            "estimated confidence for these combos drops to 0.5 or 0.3"
        )
        if samples:
            message += f"; please add runtime_profiles.yaml entries, e.g. {', '.join(samples)}"
        return message + " (per-combo details in DEBUG logs)"

    def _remember(
        self, source: str, gpu_type: str, backend: str, precision: str, tp: int
    ) -> None:
        """Record the source per query combo: drives the summary warning and the "is the no-solution case missing profiles" judgment."""
        self.source_counts[source] += 1
        if source in DEGRADED_SOURCES:
            self.degraded_combos.setdefault(source, []).append(
                (gpu_type, backend, precision, tp)
            )

    def lookup(
        self,
        gpu_type: str,
        backend: str,
        precision: str,
        tp: int,
    ) -> ProfileLookupResult:
        """Look up the best-matching profile.

        Lookup strategy:
        1. Exact match
        2. Same GPU + backend, different TP -> linear interpolation
        3. Same-generation GPU scaling
        4. Conservative default
        """
        key = (gpu_type, backend, precision, tp)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        result = self._lookup_uncached(gpu_type, backend, precision, tp)
        self._cache[key] = result
        return result

    def _lookup_uncached(
        self,
        gpu_type: str,
        backend: str,
        precision: str,
        tp: int,
    ) -> ProfileLookupResult:
        result = self._resolve(gpu_type, backend, precision, tp)
        self._remember(result.source, gpu_type, backend, precision, tp)
        return result

    def _resolve(
        self,
        gpu_type: str,
        backend: str,
        precision: str,
        tp: int,
    ) -> ProfileLookupResult:
        # 1. Exact match
        exact = self._exact_match(gpu_type, backend, precision, tp)
        if exact:
            return ProfileLookupResult(exact, source="exact", confidence=1.0)

        # 2. Same GPU + backend + precision, different TP -> interpolation
        interpolated = self._interpolate_tp(gpu_type, backend, precision, tp)
        if interpolated:
            logger.debug(
                "profile degraded to TP interpolation: %s/%s/%s tp=%d (confidence=0.7)",
                gpu_type,
                backend,
                precision,
                tp,
            )
            return ProfileLookupResult(
                interpolated, source="interpolated", confidence=0.7
            )

        # 3. Same-generation GPU scaling (simplified: take any GPU profile with
        #    the same backend+precision+tp, scaled by conservative factors:
        #    throughput x0.8, latency x1.2)
        scaled = self._scale_gpu(gpu_type, backend, precision, tp)
        if scaled:
            logger.debug(
                "profile degraded to cross-GPU scaling: %s/%s/%s tp=%d (confidence=0.5)",
                gpu_type,
                backend,
                precision,
                tp,
            )
            return ProfileLookupResult(scaled, source="scaled", confidence=0.5)

        # 4. Conservative default
        logger.debug(
            "no matching profile, using conservative defaults: %s/%s/%s tp=%d (confidence=0.3)",
            gpu_type,
            backend,
            precision,
            tp,
        )
        default = self._default_profile(gpu_type, backend, precision, tp)
        return ProfileLookupResult(default, source="default", confidence=0.3)

    def _exact_match(
        self, gpu_type: str, backend: str, precision: str, tp: int
    ) -> RuntimeProfile | None:
        for p in self.profiles:
            if (
                p.gpu_type == gpu_type
                and p.backend == backend
                and p.precision == precision
                and p.tp == tp
            ):
                return p
        return None

    def _interpolate_tp(
        self, gpu_type: str, backend: str, precision: str, tp: int
    ) -> RuntimeProfile | None:
        """Linearly interpolate between profiles with different TP under the same GPU/backend/precision."""
        same_config = [
            p
            for p in self.profiles
            if p.gpu_type == gpu_type
            and p.backend == backend
            and p.precision == precision
        ]
        if len(same_config) < 1:
            return None

        # Only one profile tier: scale by TP (same GPU/backend/precision, more
        # trustworthy than cross-GPU scaling)
        if len(same_config) == 1:
            return self._scale_tp(same_config[0], tp)

        # Find the nearest lower and upper bounds
        sorted_profiles = sorted(same_config, key=lambda p: p.tp)
        lower = None
        upper = None
        for p in sorted_profiles:
            if p.tp <= tp:
                lower = p
            if p.tp >= tp and upper is None:
                upper = p

        if lower is None or upper is None or lower.tp == upper.tp:
            # Only one side; take the nearest (same_config is non-empty, so they
            # are not both None)
            nearest = lower or upper
            assert nearest is not None
            return self._scale_tp(nearest, tp)

        # Linear interpolation
        ratio = (tp - lower.tp) / (upper.tp - lower.tp)
        return RuntimeProfile(
            gpu_type=gpu_type,
            backend=backend,
            precision=precision,
            tp=tp,
            maximum_prefill_tokens_per_second=(
                lower.maximum_prefill_tokens_per_second
                + ratio
                * (
                    upper.maximum_prefill_tokens_per_second
                    - lower.maximum_prefill_tokens_per_second
                )
            ),
            maximum_decode_tokens_per_second=(
                lower.maximum_decode_tokens_per_second
                + ratio
                * (
                    upper.maximum_decode_tokens_per_second
                    - lower.maximum_decode_tokens_per_second
                )
            ),
            base_ttft_ms=(
                lower.base_ttft_ms + ratio * (upper.base_ttft_ms - lower.base_ttft_ms)
            ),
            base_itl_ms=(
                lower.base_itl_ms + ratio * (upper.base_itl_ms - lower.base_itl_ms)
            ),
            runtime_memory_overhead_gb=(
                lower.runtime_memory_overhead_gb
                + ratio
                * (upper.runtime_memory_overhead_gb - lower.runtime_memory_overhead_gb)
            ),
            # Merge communication penalties by "take the larger of the two tiers":
            # previously the lower tier was taken wholesale; when the two tiers
            # declared different penalties (e.g. pcie 1.33 vs 1.4), the interpolated
            # result was more optimistic than the upper tier and latency was
            # systematically underestimated. Interpolation must not beat either
            # measured tier.
            communication_penalty={
                key: max(
                    lower.communication_penalty.get(key, 0.0),
                    upper.communication_penalty.get(key, 0.0),
                )
                for key in lower.communication_penalty.keys()
                | upper.communication_penalty.keys()
            },
        )

    def _scale_tp(self, base: RuntimeProfile, target_tp: int) -> RuntimeProfile:
        """Linearly scale a profile for a TP change."""
        tp_ratio = target_tp / base.tp
        # Latency increases monotonically with TP deviation from the baseline
        # (whether growing or shrinking; a single rank's workload drifts further
        # from optimal either way)
        tp_delta = abs(target_tp - base.tp)
        return RuntimeProfile(
            gpu_type=base.gpu_type,
            backend=base.backend,
            precision=base.precision,
            tp=target_tp,
            # Larger TP -> prefill throughput grows roughly linearly
            maximum_prefill_tokens_per_second=base.maximum_prefill_tokens_per_second
            * tp_ratio,
            # Larger TP -> decode throughput grows but is limited by
            # communication overhead; use the 0.8 exponent
            maximum_decode_tokens_per_second=base.maximum_decode_tokens_per_second
            * (tp_ratio**0.8),
            # The further TP deviates from the baseline -> slightly higher
            # latency (communication / load imbalance)
            base_ttft_ms=base.base_ttft_ms * (1 + 0.05 * tp_delta),
            base_itl_ms=base.base_itl_ms * (1 + 0.03 * tp_delta),
            runtime_memory_overhead_gb=base.runtime_memory_overhead_gb,
            communication_penalty=base.communication_penalty,
        )

    def _scale_gpu(
        self, gpu_type: str, backend: str, precision: str, tp: int
    ) -> RuntimeProfile | None:
        """Scale across GPU types (simplified: find a profile with the same backend+precision+tp)."""
        candidates = [
            p
            for p in self.profiles
            if p.backend == backend and p.precision == precision and p.tp == tp
        ]
        if not candidates:
            # Relax the tp constraint, then pick by closeness to the original tp
            candidates = [
                p
                for p in self.profiles
                if p.backend == backend and p.precision == precision
            ]
        if not candidates:
            return None

        # Deterministic and conservative anchor: prefer the profile whose TP
        # is closest; on ties pick the one with the **lowest** throughput.
        # Previously the highest-throughput profile was chosen, which
        # extrapolates from the strongest GPU onto weaker cards: querying
        # L40S-48GB while profiles contain both H100-80GB (20000 tok/s) and
        # A100-40GB (6000 tok/s) yielded H100 x 0.8 = 16000 decode throughput,
        # 3.3x above the most conservative pick, making SLO-infeasible
        # configs look feasible.
        base = min(
            candidates,
            key=lambda p: (abs(p.tp - tp), p.maximum_decode_tokens_per_second),
        )
        # The base profile's TP may differ from the target TP (the tp constraint
        # was relaxed above): scale by TP first, then apply the cross-GPU
        # conservative penalty, so different target TPs don't get the same
        # throughput.
        tp_scaled = self._scale_tp(base, tp)
        scaled = RuntimeProfile(
            gpu_type=gpu_type,
            backend=backend,
            precision=precision,
            tp=tp,
            maximum_prefill_tokens_per_second=(
                tp_scaled.maximum_prefill_tokens_per_second * 0.8
            ),
            maximum_decode_tokens_per_second=(
                tp_scaled.maximum_decode_tokens_per_second * 0.8
            ),
            base_ttft_ms=tp_scaled.base_ttft_ms * 1.2,
            base_itl_ms=tp_scaled.base_itl_ms * 1.2,
            runtime_memory_overhead_gb=base.runtime_memory_overhead_gb,
            communication_penalty=base.communication_penalty,
        )
        return self._cap_by_measured(scaled)

    def _cap_by_measured(self, estimate: RuntimeProfile) -> RuntimeProfile:
        """Cap the cross-GPU scaled result at the best tier actually measured on the target GPU.

        The scaling baseline comes from a **different card**; the uniform
        x0.8 / x1.2 discounts cannot know whether the target card is stronger
        or weaker than the baseline. Querying L40S-48GB/vllm/bf16 used H800's
        bf16 measurement (24000 tok/s) as baseline; after discounting, that
        gave 19200 tok/s and TTFT 180ms, better than the fp8 tier actually
        measured on the same L40S (15000 tok/s, TTFT 250ms): bf16 beating fp8
        on both throughput and latency is physically impossible, yet it
        made bf16 win the ranking (while also using more memory). So each
        metric takes the more conservative of "the estimate vs. what was
        measured on the same card"; measured tiers are first scaled by TP
        to the target TP before comparison (throughput varies with TP;
        comparing across TPs directly introduces new distortion).
        """
        measured = [
            p
            for p in self.profiles
            if p.gpu_type == estimate.gpu_type and p.backend == estimate.backend
        ]
        if not measured:
            return estimate
        at_tp = [
            p if p.tp == estimate.tp else self._scale_tp(p, estimate.tp)
            for p in measured
        ]
        return RuntimeProfile(
            gpu_type=estimate.gpu_type,
            backend=estimate.backend,
            precision=estimate.precision,
            tp=estimate.tp,
            maximum_prefill_tokens_per_second=min(
                estimate.maximum_prefill_tokens_per_second,
                max(p.maximum_prefill_tokens_per_second for p in at_tp),
            ),
            maximum_decode_tokens_per_second=min(
                estimate.maximum_decode_tokens_per_second,
                max(p.maximum_decode_tokens_per_second for p in at_tp),
            ),
            base_ttft_ms=max(
                estimate.base_ttft_ms, min(p.base_ttft_ms for p in at_tp)
            ),
            base_itl_ms=max(estimate.base_itl_ms, min(p.base_itl_ms for p in at_tp)),
            # Runtime overhead is a property of "card + backend": the estimate
            # must not fall below the overhead actually measured on the same
            # card, otherwise cross-GPU scaling systematically underestimates
            # memory usage.
            runtime_memory_overhead_gb=max(
                estimate.runtime_memory_overhead_gb,
                max(p.runtime_memory_overhead_gb for p in at_tp),
            ),
            communication_penalty=estimate.communication_penalty,
        )

    def _default_profile(
        self, gpu_type: str, backend: str, precision: str, tp: int
    ) -> RuntimeProfile:
        """Conservative defaults when there is no data at all.

        Runtime overhead reuses ``DEFAULT_RUNTIME_OVERHEAD_GB`` (same source as
        the fallback when no profile_lookup is provided): previously this
        hardcoded 8.0 while the candidate generator fell back to 7.0 without a
        profile_lookup, so the same "no data" scenario produced two different
        default memory overheads, making memory feasibility and peak
        estimates drift depending on the call path.
        """
        return RuntimeProfile(
            gpu_type=gpu_type,
            backend=backend,
            precision=precision,
            tp=tp,
            maximum_prefill_tokens_per_second=5000.0,  # conservative estimate
            maximum_decode_tokens_per_second=1000.0,
            base_ttft_ms=300.0,
            base_itl_ms=30.0,
            runtime_memory_overhead_gb=DEFAULT_RUNTIME_OVERHEAD_GB,
            # Same source as RuntimeProfile's default penalties
            # (NVLink 1.0 / PCIe 1.35): previously 1.5 was hardcoded here,
            # inconsistent with both the docs (PCIe 1.3~1.4) and the model default.
            communication_penalty=dict(DEFAULT_COMMUNICATION_PENALTY),
        )
