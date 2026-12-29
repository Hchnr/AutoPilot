"""Describe declared profile coverage without implying measured accuracy."""

from datetime import datetime, timedelta

from autopilot.models.profile import ProfilesConfig

_REQUIRED_MEASUREMENT_FIELDS = (
    "measured_at",
    "sample_count",
    "concurrency",
    "input_tokens",
    "output_tokens",
    "pipeline_parallel",
    "kv_cache_dtype",
    "dataset_id",
)


def profile_coverage_report(
    profiles: ProfilesConfig, as_of: datetime, max_age_days: int = 90
) -> dict:
    """Return coverage and freshness using author-supplied metadata.

    Coverage reflects declared observations only. It is not a statistical
    confidence measure, and an estimated profile is never counted as measured.
    """
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must include a timezone")
    if max_age_days <= 0:
        raise ValueError("max_age_days must be positive")

    rows = []
    counts = {"measured": 0, "estimated": 0, "undeclared": 0}
    for profile in profiles.profiles:
        measurement = profile.measurement
        source = measurement.source if measurement is not None else "undeclared"
        counts[source] += 1
        missing = [
            name
            for name in _REQUIRED_MEASUREMENT_FIELDS
            if measurement is None or getattr(measurement, name) is None
        ]
        observed_at = measurement.measured_at if measurement is not None else None
        if source != "measured" or observed_at is None:
            freshness = "unknown"
        elif observed_at > as_of:
            freshness = "future"
        elif as_of - observed_at > timedelta(days=max_age_days):
            freshness = "stale"
        else:
            freshness = "current"
        rows.append(
            {
                "gpu_type": profile.gpu_type,
                "backend": profile.backend,
                "precision": profile.precision,
                "tp": profile.tp,
                "source": source,
                "freshness": freshness,
                "missing_measurement_fields": missing,
                "measurement": (
                    measurement.model_dump(mode="json") if measurement else None
                ),
            }
        )

    calibration = profiles.calibration
    return {
        "as_of": as_of.isoformat(),
        "max_age_days": max_age_days,
        "profile_count": len(rows),
        "sources": counts,
        "calibration_scope": (
            calibration.model_dump(mode="json") if calibration is not None else None
        ),
        "profiles": rows,
        "interpretation": (
            "Coverage reflects declared metadata, not measured error or "
            "a statistical confidence interval."
        ),
    }
