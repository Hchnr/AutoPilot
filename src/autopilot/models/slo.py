"""SLO constraint definitions."""

from typing import Literal

from pydantic import ConfigDict, Field, field_validator

from autopilot.models.base import StrictInputModel

#: Built-in default SLO thresholds. **Single source of truth**: the field
#: defaults of ``SloConstraints``, reconcile's fallback when there is neither
#: a ``--slo`` nor a plan snapshot, and the "built-in default thresholds"
#: shown in the terminal/reports all read from here. Previously all three
#: places hardcoded 800/45 and 1000/50 independently: a slo.yaml that only
#: wrote ``objective`` would silently get 1000/50, while reconcile with no
#: SLO at all used 800/45 — two different "defaults".
DEFAULT_P95_TTFT_MS = 800.0
DEFAULT_P95_ITL_MS = 45.0


class SloConstraints(StrictInputModel):
    """Latency and resource constraints.

    Non-finite numbers are forbidden: both YAML/JSON accept
    ``.inf``/``Infinity`` literals, and ``gt``/``ge`` bounds cannot catch
    ``+Inf`` (``inf > 0`` holds). ``p95_ttft_ms: .inf`` would make the TTFT
    hard constraint always true (every plan "satisfies" the SLO), silently
    disabling the constraint.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    p95_ttft_ms: float = Field(default=DEFAULT_P95_TTFT_MS, gt=0)
    p95_itl_ms: float = Field(default=DEFAULT_P95_ITL_MS, gt=0)
    # Not a hard constraint or scoring term (the scorer only eliminates
    # candidates whose P95 TTFT / P95 ITL miss the targets), but once declared
    # explicitly it is checked one by one against the computed P99 end-to-end
    # latency in the decision report and the plan terminal summary, with a
    # warning on overrun: the computed values for the three built-in scenarios
    # (8.2s / 64s / 48s) all exceed their declared budgets, and merely
    # "passing it through" would make readers believe this SLO was checked.
    p99_e2e_ms: float = Field(default=10000.0, gt=0)

    minimum_quality_retention: float = Field(default=0.99, ge=0, le=1)
    minimum_capacity_headroom: float = Field(default=0.20, ge=0)
    maximum_gpu_count: int = Field(default=16, ge=1)
    # Scale-down floor for reconcile. ``None`` keeps the historical behavior
    # (never scale below one replica) and is NOT included in the assumed-
    # constraints disclosure: an undeclared floor of 1 is unambiguous, not a
    # silently-assumed threshold. Declaring 0 enables scale-to-zero: once
    # utilization stays low, reconcile may drop the last replica entirely
    # (cost model of KServe-style scale-to-zero); the action reason must
    # disclose that serving stops and resuming requires a cold start.
    # Values above the current replica count are harmless: scale-down simply
    # never fires.
    minimum_replicas: int | None = Field(default=None, ge=0)

    @field_validator("minimum_capacity_headroom")
    @classmethod
    def validate_capacity_headroom(cls, value: float) -> float:
        """Reject 1.0: capacity headroom = 1 − utilization, so 1.0 demands a
        target utilization of 0.

        This value is never satisfiable: as long as there is traffic,
        ``(capacity - demand) / capacity`` is strictly less than 1. Allowing
        it would make every candidate combination be judged "capacity
        headroom below the floor" during scoring, eventually only reporting
        "no feasible deployment plan can be generated" — the user would add
        cards or switch pools, while what really needs changing is this
        reservation ratio in the SLO.
        """
        if value >= 1.0:
            raise ValueError(
                "cannot be 1.0 (100% headroom): capacity headroom = 1 - utilization, so"
                " 1.0 demands a target utilization of 0; any trace with traffic is"
                " unsolvable. Use a reachable reservation ratio like 0.2~0.5 instead"
            )
        return value


class SloObjective(StrictInputModel):
    """Optimization objective.

    `primary` determines the scoring weight vector; `secondary` does not
    participate in weighting and only serves as a secondary ranking
    preference (tie-breaker) when two plans have the same total score.

    Unknown fields are forbidden: otherwise a typo (e.g. ``primry``) would
    be silently ignored and fall back to the default
    ``minimize_hourly_cost``, quietly inverting the user's optimization
    objective.
    """

    model_config = ConfigDict(extra="forbid")

    primary: Literal["minimize_hourly_cost", "maximize_goodput"] = (
        "minimize_hourly_cost"
    )
    secondary: Literal["minimize_hourly_cost", "maximize_goodput"] = (
        "maximize_goodput"
    )


class SloConfig(StrictInputModel):
    """Complete SLO configuration."""

    model_config = ConfigDict(extra="forbid")

    objective: SloObjective
    constraints: SloConstraints


def assumed_constraint_fields(slo: SloConfig) -> list[str]:
    """List constraint field names not explicitly declared in slo.yaml and
    therefore using built-in defaults (in definition order).

    Field defaults make "not written" and "written as the default" look
    identical in memory: after ``model_dump()`` both output the same number.
    Anywhere this distinction must be carried downstream (plan artifacts →
    reconcile decisions) must use the field names returned here, not value
    comparison.
    """
    declared = slo.constraints.model_fields_set
    return [
        name
        for name in type(slo.constraints).model_fields
        if name not in declared
        # An undeclared minimum_replicas (None) is unambiguous: it means the
        # historical floor of 1, not a silently-assumed threshold. Only an
        # explicitly declared value carries decision weight, so the None
        # default must not pollute the assumed-constraints disclosure
        # (otherwise every existing artifact would newly flag it).
        and not (name == "minimum_replicas" and getattr(slo.constraints, name) is None)
    ]
