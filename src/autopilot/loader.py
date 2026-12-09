"""数据加载工具."""

import json
from pathlib import Path

import yaml

from autopilot.models import (
    BackendsConfig,
    ClusterSpec,
    DeploymentPlan,
    ModelSpec,
    ProfilesConfig,
    SloConfig,
    TelemetryRecord,
    TrafficRecord,
)


class InputLoadError(ValueError):
    """输入文件解析错误，携带文件与行号上下文."""


def load_yaml(path: str | Path) -> dict:
    """加载 YAML 文件."""
    path = Path(path)
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise InputLoadError(f"解析 YAML 失败: {path}: {e}") from e
    return data


def load_jsonl(path: str | Path) -> list[dict]:
    """加载 JSONL 文件，坏行附带文件/行号报错."""
    path = Path(path)
    records = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise InputLoadError(
                    f"解析 JSONL 失败: {path}:{lineno}: {e.msg}"
                ) from e
    return records


def load_model_spec(path: str | Path) -> ModelSpec:
    """加载模型 spec."""
    data = load_yaml(path)
    return ModelSpec(**data)


def load_cluster(path: str | Path) -> ClusterSpec:
    """加载集群配置."""
    data = load_yaml(path)
    return ClusterSpec(**data)


def load_backends(path: str | Path) -> BackendsConfig:
    """加载后端配置."""
    data = load_yaml(path)
    return BackendsConfig.from_dict(data)


def load_traffic(path: str | Path) -> list[TrafficRecord]:
    """加载流量数据."""
    records = load_jsonl(path)
    return [TrafficRecord(**r) for r in records]


def load_profiles(path: str | Path) -> ProfilesConfig:
    """加载运行画像."""
    data = load_yaml(path)
    return ProfilesConfig(**data)


def load_slo(path: str | Path) -> SloConfig:
    """加载 SLO 配置."""
    data = load_yaml(path)
    return SloConfig(**data)


def load_telemetry(path: str | Path) -> list[TelemetryRecord]:
    """加载 Telemetry 数据."""
    records = load_jsonl(path)
    return [TelemetryRecord(**r) for r in records]


def load_deployment_plan(path: str | Path) -> DeploymentPlan:
    """加载已有部署方案（忽略未知的附加字段，如 slo_snapshot）."""
    data = load_yaml(path)
    data.pop("slo_snapshot", None)
    return DeploymentPlan(**data)
