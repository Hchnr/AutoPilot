"""KEDA HTTP Add-on resource generation tests."""

import pytest
import yaml
from click.testing import CliRunner

from autopilot.cli import main
from autopilot.integrations.keda_http import KedaHttpError, render_zero_path
from tests.test_kubernetes_preview import _artifacts


def zero_plan(tmp_path):
    plan, actions = _artifacts(tmp_path)
    data = yaml.safe_load(plan.read_text())
    data["slo_snapshot"]["constraints"]["minimum_replicas"] = 0
    plan.write_text(yaml.safe_dump(data))
    return plan, actions


def options():
    return {
        "route": "llm",
        "namespace": "inference",
        "deployment": "model",
        "service": "model-service",
        "service_port": 8000,
        "host": "llm.example.com",
        "target_concurrency": 8,
        "max_replicas": 4,
        "max_pending_requests": 25,
        "readiness_seconds": 120,
        "request_seconds": 300,
        "response_header_seconds": 30,
        "cooldown_seconds": 300,
        "scaler_address": "keda-add-ons-http-external-scaler.keda:9090",
    }


def test_renders_complete_keda_resources_with_bounded_pending_requests(tmp_path):
    plan, _ = zero_plan(tmp_path)
    route, scaled = render_zero_path(plan, **options())
    assert route["apiVersion"] == "http.keda.sh/v1beta1"
    assert route["spec"]["target"] == {"service": "model-service", "port": 8000}
    assert route["spec"]["rules"] == [{"hosts": ["llm.example.com"]}]
    assert route["spec"]["coldStart"] == {"maxPendingRequests": 25, "overflow": "Reject"}
    assert route["spec"]["timeouts"] == {
        "readiness": "120s", "request": "300s", "responseHeader": "30s",
    }
    assert scaled["apiVersion"] == "keda.sh/v1alpha1"
    assert scaled["spec"]["scaleTargetRef"] == {"name": "model"}
    assert scaled["spec"]["minReplicaCount"] == 0
    assert scaled["spec"]["maxReplicaCount"] == 4
    assert scaled["spec"]["triggers"] == [{
        "type": "external-push",
        "metadata": {
            "scalerAddress": "keda-add-ons-http-external-scaler.keda:9090",
            "interceptorRoute": "llm",
        },
    }]


def test_optional_fallback_is_rendered_and_requires_port(tmp_path):
    plan, _ = zero_plan(tmp_path)
    route, _ = render_zero_path(plan, **options(), fallback_service="backup", fallback_port=8080)
    assert route["spec"]["coldStart"]["fallback"] == {"service": {"name": "backup", "port": 8080}}
    with pytest.raises(KedaHttpError, match="supplied together"):
        render_zero_path(plan, **options(), fallback_service="backup")


def test_rejects_budget_and_explicit_minimum_conflicts(tmp_path):
    plan, _ = zero_plan(tmp_path)
    with pytest.raises(KedaHttpError, match="GPU budget"):
        render_zero_path(plan, **(options() | {"max_replicas": 5}))
    data = yaml.safe_load(plan.read_text())
    data["slo_snapshot"]["constraints"]["minimum_replicas"] = 1
    plan.write_text(yaml.safe_dump(data))
    with pytest.raises(KedaHttpError, match="minimum_replicas=0"):
        render_zero_path(plan, **options())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"route": "-bad"}, "DNS subdomain"),
        ({"service_port": 65536}, "service_port"),
        ({"host": "a\nb"}, "host"),
        ({"max_pending_requests": 0}, "positive"),
        ({"request_seconds": 100}, "request timeout"),
        ({"scaler_address": ""}, "scaler_address"),
    ],
)
def test_invalid_options_are_rejected(tmp_path, change, message):
    plan, _ = zero_plan(tmp_path)
    with pytest.raises(KedaHttpError, match=message):
        render_zero_path(plan, **(options() | change))


def test_cli_renders_yaml_without_contacting_a_cluster(tmp_path):
    plan, _ = zero_plan(tmp_path)
    out = tmp_path / "keda.yaml"
    result = CliRunner().invoke(main, [
        "keda-http-render", "--plan", str(plan), "--route", "llm",
        "--namespace", "inference", "--deployment", "model",
        "--service", "model-service", "--service-port", "8000",
        "--host", "llm.example.com", "--target-concurrency", "8",
        "--max-replicas", "4", "--max-pending-requests", "25",
        "--readiness-seconds", "120", "--request-seconds", "300",
        "--response-header-seconds", "30",
        "--scaler-address", "keda-add-ons-http-external-scaler.keda:9090",
        "--output", str(out),
    ])
    assert result.exit_code == 0, result.output
    docs = list(yaml.safe_load_all(out.read_text()))
    assert [doc["kind"] for doc in docs] == ["InterceptorRoute", "ScaledObject"]


@pytest.mark.parametrize("missing_snapshot", [True, False])
def test_scale_to_zero_requires_explicit_slo_floor(tmp_path, missing_snapshot):
    plan, _ = zero_plan(tmp_path)
    data = yaml.safe_load(plan.read_text())
    if missing_snapshot:
        del data["slo_snapshot"]
    else:
        del data["slo_snapshot"]["constraints"]["minimum_replicas"]
    plan.write_text(yaml.safe_dump(data))
    with pytest.raises(KedaHttpError, match="explicitly declare minimum_replicas=0"):
        render_zero_path(plan, **options())
