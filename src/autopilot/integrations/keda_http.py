"""Generate KEDA HTTP Add-on v0.16 resources for a single Deployment.

Rendering is read-only. Applying the resources hands scaling ownership to KEDA.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import ValidationError

from autopilot.loader import load_deployment_plan_document
from autopilot.models.slo import SloConfig
from autopilot.reconciler.decision.signals import _scale_up_gpu_limit


class KedaHttpError(ValueError):
    """The supplied plan or KEDA resource options are inconsistent."""


_DNS_LABEL = re.compile(r"^[a-z0-9](?:[-a-z0-9]*[a-z0-9])?$")


def _name(value: str, label: str) -> str:
    if len(value) > 63 or not _DNS_LABEL.fullmatch(value):
        raise KedaHttpError(f"{label} must be a Kubernetes DNS label")
    return value


def _subdomain(value: str, label: str) -> str:
    if len(value) > 253 or not all(
        len(part) <= 63 and _DNS_LABEL.fullmatch(part) for part in value.split(".")
    ):
        raise KedaHttpError(f"{label} must be a Kubernetes DNS subdomain")
    return value


def render_zero_path(
    plan_path: str | Path,
    *,
    route: str,
    namespace: str,
    deployment: str,
    service: str,
    service_port: int,
    host: str,
    target_concurrency: int,
    max_replicas: int,
    max_pending_requests: int,
    readiness_seconds: int,
    request_seconds: int,
    response_header_seconds: int,
    cooldown_seconds: int,
    scaler_address: str,
    fallback_service: str | None = None,
    fallback_port: int | None = None,
) -> list[dict]:
    """Render an InterceptorRoute followed by its KEDA ScaledObject."""
    for value, label in ((route, "route"), (deployment, "deployment")):
        _subdomain(value, label)
    for value, label in ((namespace, "namespace"), (service, "service")):
        _name(value, label)
    if not host or not host.strip() or any(c.isspace() for c in host):
        raise KedaHttpError("host must be non-empty and contain no whitespace")
    try:
        scaler = urlsplit("//" + scaler_address)
        if (
            not scaler.hostname or scaler.port is None or not 1 <= scaler.port <= 65535
            or scaler.username is not None or scaler.password is not None
            or scaler.path or scaler.query or scaler.fragment
            or any(c.isspace() for c in scaler_address)
        ):
            raise ValueError("invalid scaler address")
    except ValueError as exc:
        raise KedaHttpError("scaler_address must be a host and port") from exc
    for count, label in (
        (service_port, "service_port"),
        (target_concurrency, "target_concurrency"),
        (max_replicas, "max_replicas"),
        (max_pending_requests, "max_pending_requests"),
        (readiness_seconds, "readiness_seconds"),
        (request_seconds, "request_seconds"),
        (response_header_seconds, "response_header_seconds"),
    ):
        if type(count) is not int or count < 1:
            raise KedaHttpError(f"{label} must be a positive integer")
    if service_port > 65535:
        raise KedaHttpError("service_port must be between 1 and 65535")
    if type(cooldown_seconds) is not int or cooldown_seconds < 0:
        raise KedaHttpError("cooldown_seconds must be a non-negative integer")
    if request_seconds < readiness_seconds:
        raise KedaHttpError("request timeout must cover the readiness timeout")
    if (fallback_service is None) != (fallback_port is None):
        raise KedaHttpError("fallback_service and fallback_port must be supplied together")
    if fallback_service is not None:
        _name(fallback_service, "fallback_service")
        if type(fallback_port) is not int or not 1 <= fallback_port <= 65535:
            raise KedaHttpError("fallback_port must be between 1 and 65535")

    plan, document, _ = load_deployment_plan_document(plan_path)
    snapshot = document.get("slo_snapshot")
    try:
        constraints = SloConfig.model_validate(snapshot).constraints if snapshot is not None else None
    except ValidationError as exc:
        raise KedaHttpError(f"invalid plan SLO snapshot: {exc}") from exc
    if constraints is None or constraints.minimum_replicas != 0:
        raise KedaHttpError(
            "the plan must explicitly declare minimum_replicas=0 in its SLO snapshot "
            "to render a scale-to-zero configuration"
        )
    limit = _scale_up_gpu_limit(plan, constraints)
    if limit is not None and max_replicas > limit.replicas:
        raise KedaHttpError(
            f"max_replicas {max_replicas} exceeds {limit.name} "
            f"({limit.replicas} replicas with {limit.gpus_per_replica} GPUs each)"
        )

    cold_start: dict = {"maxPendingRequests": max_pending_requests, "overflow": "Reject"}
    if fallback_service is not None:
        cold_start["fallback"] = {
            "service": {"name": fallback_service, "port": fallback_port}
        }
    interceptor_route = {
        "apiVersion": "http.keda.sh/v1beta1",
        "kind": "InterceptorRoute",
        "metadata": {"name": route, "namespace": namespace},
        "spec": {
            "target": {"service": service, "port": service_port},
            "rules": [{"hosts": [host]}],
            "scalingMetric": {"concurrency": {"targetValue": target_concurrency}},
            "coldStart": cold_start,
            "timeouts": {
                "readiness": f"{readiness_seconds}s",
                "request": f"{request_seconds}s",
                "responseHeader": f"{response_header_seconds}s",
            },
        },
    }
    scaled_object = {
        "apiVersion": "keda.sh/v1alpha1",
        "kind": "ScaledObject",
        "metadata": {"name": route, "namespace": namespace},
        "spec": {
            "scaleTargetRef": {"name": deployment},
            "minReplicaCount": 0,
            "maxReplicaCount": max_replicas,
            "cooldownPeriod": cooldown_seconds,
            "triggers": [{
                "type": "external-push",
                "metadata": {"scalerAddress": scaler_address, "interceptorRoute": route},
            }],
        },
    }
    return [interceptor_route, scaled_object]


def observe_demand(
    url: str, *, route: str, namespace: str, at: int,
    window_seconds: int = 300, max_source_age_seconds: int = 60,
    min_source_samples: int = 2, timeout_seconds: float = 10,
    bearer_token_env: str | None = None,
) -> dict:
    """Read route-level HTTP interceptor concurrency without modifying a cluster."""
    import json
    from datetime import UTC, datetime

    from pydantic import ValidationError

    from autopilot.telemetry.prometheus import (
        PrometheusClient,
        PrometheusConnection,
        PrometheusError,
    )

    _subdomain(route, "route")
    _name(namespace, "namespace")
    for value, label in (
        (at, "at"), (window_seconds, "window_seconds"),
        (max_source_age_seconds, "max_source_age_seconds"),
        (min_source_samples, "min_source_samples"),
    ):
        if type(value) is not int or value < 1:
            raise KedaHttpError(f"{label} must be a positive integer")
    try:
        connection = PrometheusConnection(
            url=url, timeout_seconds=timeout_seconds, bearer_token_env=bearer_token_env
        )
        client = PrometheusClient(connection)
        selector = (
            "interceptor_request_concurrency"
            f"{{route_name={json.dumps(route)},route_namespace={json.dumps(namespace)}}}"
        )
        oldest = client.query(f"min(timestamp({selector}))", at, field="source_timestamp")
        age = at - oldest
        if age < 0 or age > max_source_age_seconds:
            raise KedaHttpError(
                f"interceptor metric is stale or in the future (source age {age:g}s)"
            )
        samples = client.query(
            f"min(count_over_time({selector}[{window_seconds}s]))", at, field="source_samples"
        )
        if samples < min_source_samples:
            raise KedaHttpError(
                f"interceptor source scrape count {samples:g} below minimum {min_source_samples}"
            )
        in_flight = client.query(f"sum({selector})", at, field="in_flight")
    except (PrometheusError, ValidationError) as exc:
        raise KedaHttpError(str(exc)) from exc
    if in_flight < 0 or not in_flight.is_integer():
        raise KedaHttpError("interceptor concurrency must be a non-negative integer")
    return {
        "source": "keda-http-add-on-0.16",
        "route": route,
        "namespace": namespace,
        "observed_at": datetime.fromtimestamp(at, UTC).isoformat(),
        "in_flight_requests": int(in_flight),
        "source_age_seconds": age,
        "min_source_samples": samples,
        "window_seconds": window_seconds,
    }
