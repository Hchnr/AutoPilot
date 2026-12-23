"""Inference backend capability definitions."""

from pydantic import ConfigDict, field_validator

from autopilot.models.base import StrictInputModel

# Valid values for weight precision and KV cache dtype (single source of truth,
# shared by model/backend/deployment plan). Unknown values (e.g. typos like
# "f8", "int-4") would silently fall back to 2-byte estimates and distort
# quality penalties and KV cache switching decisions, so they are uniformly
# rejected at the load boundary to avoid drift from duplicated definitions.
VALID_PRECISIONS = {"bf16", "fp16", "fp8", "int8", "int4"}
# "auto" means follow the weight precision, hence one more value than precision
VALID_KV_CACHE_DTYPES = {"auto", "bf16", "fp16", "fp8", "int8", "int4"}
# Keys inside `features` that the candidate generator actually reads (single
# source of truth). A typo (e.g. "prefix_cach") would make .get(key, False)
# silently return False, i.e. "the user thought it was enabled but the plan
# has it off"; declared-but-never-read keys (e.g. cuda_graph) are empty
# promises too, so both are rejected at load time.
SUPPORTED_BACKEND_FEATURES = {"prefix_cache", "chunked_prefill"}


class BackendSpec(StrictInputModel):
    """Capability declaration for a single inference backend.

    Unknown fields are forbidden: a field-name typo (e.g. ``tp_value``) would
    be silently ignored and fall back to the default (e.g.
    ``supported_kv_cache_dtypes`` falling back to ``["auto"]``), quietly
    narrowing the candidate search space without any error.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    # The version lower bound is declarative only: AutoPilot does not check the
    # actual deployed backend version, so there is no default value (it used
    # to default to ">=0.1.0", which effectively invented a version on the
    # user's behalf). Once declared, it is disclosed honestly as "unverified"
    # in the plan report's Unverified Assumptions section.
    version: str | None = None
    supported_precisions: list[str]
    supported_kv_cache_dtypes: list[str] = ["auto"]
    tp_values: list[int]
    pp_values: list[int]
    features: dict[str, bool] = {}
    # Reserved field: documentation only; the current code does not parse
    # the concrete expression (e.g. "tp * pp <= gpu_count" is actually
    # hardcoded in the candidate generator)
    constraints: list[str] = []

    @field_validator("tp_values", "pp_values")
    @classmethod
    def validate_positive_parallelism(cls, v: list[int]) -> list[int]:
        """TP/PP values must be positive integers: the candidate generator
        divides/modulos with them, and 0 would cause division by zero."""
        if not v:
            raise ValueError("TP/PP value list must not be empty")
        for x in v:
            if x < 1:
                raise ValueError(f"TP/PP values must be >= 1, got: {x}")
        dupes = sorted({x for x in v if v.count(x) > 1})
        if dupes:
            raise ValueError(
                f"TP/PP value list must not contain duplicates, duplicates: {dupes}"
                " (duplicates generate identical candidates, crowding out the plan slots)"
            )
        return v

    @field_validator("supported_precisions")
    @classmethod
    def validate_non_empty_precisions(cls, v: list[str]) -> list[str]:
        """Precisions must be known values.

        The candidate generator computes "model precision ∩ backend
        precision": a typo in a backend precision (e.g. ``FP8``) makes the
        intersection empty, silently dropping all corresponding
        candidates (possibly leaving no plan at all), so unknown values
        are rejected at the load boundary.
        """
        if not v:
            raise ValueError("supported_precisions must not be empty")
        for p in v:
            if p not in VALID_PRECISIONS:
                raise ValueError(
                    f"unsupported precision: {p}, allowed: {VALID_PRECISIONS}"
                )
        dupes = sorted({p for p in v if v.count(p) > 1})
        if dupes:
            raise ValueError(
                f"supported_precisions must not contain duplicates, duplicates: {dupes}"
                " (duplicates generate identical candidates, crowding out the plan slots)"
            )
        return v

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: dict[str, bool]) -> dict[str, bool]:
        """`features` only accepts keys the candidate generator actually reads.

        The candidate generator uses ``features.get("prefix_cache", False)``
        to decide capability, so a typo (``prefix_cach``) would silently be
        treated as "unsupported", removing prefix caching from the plan
        out of thin air; keys that are never read (``cuda_graph``,
        ``in_flight_batching``) give the false impression those
        capabilities were factored into the estimates. Both cases must
        error at load time to avoid misleading users.
        """
        unknown = sorted(set(v) - SUPPORTED_BACKEND_FEATURES)
        if unknown:
            raise ValueError(
                f"unsupported feature: {unknown}, allowed: {sorted(SUPPORTED_BACKEND_FEATURES)}"
                " (features only allows keys the candidate generator reads; a typo"
                " silently disables the capability, and unread keys are empty promises)"
            )
        return v

    @field_validator("supported_kv_cache_dtypes")
    @classmethod
    def validate_kv_cache_dtypes(cls, v: list[str]) -> list[str]:
        """KV dtype must be a known value, otherwise memory estimation and
        quality penalties silently misbehave."""
        if not v:
            raise ValueError("supported_kv_cache_dtypes must not be empty")
        for d in v:
            if d not in VALID_KV_CACHE_DTYPES:
                raise ValueError(
                    f"unsupported KV cache dtype: {d}, allowed: {VALID_KV_CACHE_DTYPES}"
                )
        dupes = sorted({d for d in v if v.count(d) > 1})
        if dupes:
            raise ValueError(
                f"supported_kv_cache_dtypes must not contain duplicates, duplicates: {dupes}"
                " (duplicates generate identical candidates, crowding out the plan slots)"
            )
        return v


class BackendsConfig(StrictInputModel):
    """All backend configurations.

    Unknown top-level fields are forbidden: a top-level key typo (e.g.
    writing ``backends`` as ``backend``) would leave the config silently
    ignored, yielding an empty backend set and eventually producing
    misleading errors like "no feasible deployment plan can be
    generated". Rejected directly at the load boundary here.
    """

    model_config = ConfigDict(extra="forbid")

    backends: dict[str, BackendSpec]

    @classmethod
    def from_dict(cls, data: dict) -> "BackendsConfig":
        """Build from a YAML dict, automatically injecting `name` for each backend.

        Raises a clear ``ValueError`` for structurally invalid input:

        - unknown top-level keys (e.g. the typo ``backend``) or missing ``backends``
        - ``backends`` is not a mapping, or a backend config is not a
          mapping (e.g. ``vllm:`` left empty)
        - ``backends`` is empty (no backends to choose from; downstream
          would inevitably fail to generate a plan)
        - a backend config explicitly declares ``name`` inconsistent
          with its mapping key (the name comes from the mapping key;
          an explicit ``name`` would be silently ignored)

        Previously these cases crashed with a bare
        ``AttributeError``/``TypeError`` or silently produced an empty
        backend set, leaking tracebacks or unrelated errors in real use.
        """
        unknown = sorted(str(k) for k in set(data) - {"backends"})
        if unknown:
            raise ValueError(
                f"unknown top-level fields: {unknown}, only ['backends'] is supported"
                " (please check whether 'backends' is misspelled)"
            )
        raw = data.get("backends")
        if raw is None:
            raise ValueError("missing required field 'backends'")
        if not isinstance(raw, dict):
            raise ValueError(
                f"backends must be a mapping (name -> backend config), "
                f"got {type(raw).__name__}"
            )
        if not raw:
            raise ValueError("backends is empty; at least one inference backend must be declared")
        backends = {}
        for name, spec in raw.items():
            if not isinstance(spec, dict):
                raise ValueError(
                    f"config for backend {name!r} must be a mapping (dict), "
                    f"got {type(spec).__name__}"
                )
            # YAML's ``1:`` / ``true:`` are parsed as non-string keys;
            # ``BackendSpec(**spec)`` raises TypeError directly on
            # non-string keywords ("keywords must be strings"), and the
            # CLI only catches RuntimeError/ValueError, which would leak
            # a bare traceback to the user, hence the explicit rejection here.
            non_str_keys = [k for k in spec if not isinstance(k, str)]
            if non_str_keys:
                raise ValueError(
                    f"config for backend {name!r} contains non-string field names: "
                    f"{sorted(repr(k) for k in non_str_keys)}"
                    " (in YAML, values like 1: or true: parse as non-string keys;"
                    " check indentation or rewrite them as string keys)"
                )
            # The backend name in a plan comes from the mapping key; if the
            # spec also declares a different `name`, the old implementation
            # silently overwrote it via ``{**spec, "name": name}``. The backend
            # name the user thought was in effect would be silently ignored
            # (contradicting this file's "no silent fallback" philosophy), so
            # it is rejected at the load boundary.
            declared = spec.get("name")
            if declared is not None and declared != name:
                raise ValueError(
                    f"config for backend {name!r} declares name={declared!r}, "
                    "which is inconsistent with the mapping key; the backend name"
                    " in a deployment plan comes from the mapping key, and an"
                    " explicit name is ignored. Remove name or make it match the key"
                )
            backends[name] = BackendSpec(**{**spec, "name": name})
        return cls(backends=backends)
