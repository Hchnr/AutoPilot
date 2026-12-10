"""Loader 健壮性测试."""

import pytest
from pydantic import ValidationError

from autopilot.loader import (
    InputLoadError,
    load_jsonl,
    load_slo,
    load_telemetry,
    load_yaml,
)


class TestLoadYaml:
    """YAML 加载容错."""

    def test_empty_file_raises(self, tmp_path):
        p = tmp_path / "empty.yaml"
        p.write_text("", encoding="utf-8")
        with pytest.raises(InputLoadError, match="为空"):
            load_yaml(p)

    def test_null_file_raises(self, tmp_path):
        p = tmp_path / "null.yaml"
        p.write_text("null\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="为空"):
            load_yaml(p)

    def test_non_mapping_raises(self, tmp_path):
        p = tmp_path / "list.yaml"
        p.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="映射"):
            load_yaml(p)

    def test_bad_syntax_reports_path(self, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("a: [1, 2\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="解析 YAML 失败"):
            load_yaml(p)


class TestLoadJsonl:
    """JSONL 加载容错."""

    def test_bad_line_reports_lineno(self, tmp_path):
        p = tmp_path / "t.jsonl"
        p.write_text('{"a": 1}\n{not json}\n', encoding="utf-8")
        with pytest.raises(InputLoadError, match=r":2:"):
            load_jsonl(p)

    def test_blank_lines_skipped(self, tmp_path):
        p = tmp_path / "t.jsonl"
        p.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
        assert load_jsonl(p) == [{"a": 1}, {"a": 2}]


class TestTelemetryOrdering:
    """Telemetry 加载后按时间升序排序."""

    def test_sorted_by_timestamp(self, tmp_path):
        p = tmp_path / "telem.jsonl"
        rows = [
            '{"timestamp": "2026-01-01T00:10:00Z", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}',
            '{"timestamp": "2026-01-01T00:00:00Z", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}',
        ]
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")
        telemetry = load_telemetry(p)
        assert telemetry[0].timestamp < telemetry[1].timestamp


class TestSloValidation:
    """SLO 约束边界校验."""

    def test_zero_ttft_rejected(self, tmp_path):
        p = tmp_path / "slo.yaml"
        p.write_text(
            "objective:\n  primary: minimize_hourly_cost\n"
            "constraints:\n  p95_ttft_ms: 0\n",
            encoding="utf-8",
        )
        with pytest.raises(ValidationError):
            load_slo(p)


class TestModelSpecParameterCount:
    """参数量字符串解析与加载期校验."""

    def _make(self, **kw):
        from autopilot.models.model_spec import ModelSpec

        defaults = dict(
            name="qwen3-32b",
            parameter_count="32B",
            num_layers=64,
            hidden_size=5120,
            num_attention_heads=40,
            num_kv_heads=8,
            supported_precisions=["bf16", "fp8"],
            max_model_len=32768,
        )
        defaults.update(kw)
        return ModelSpec(**defaults)

    @pytest.mark.parametrize(
        "value,expected",
        [("32B", 32.0), ("0.5b", 0.5), ("32", 32.0), (" 7B ", 7.0)],
    )
    def test_valid_parsing(self, value, expected):
        assert self._make(parameter_count=value).param_count_billion == expected

    @pytest.mark.parametrize("bad", ["7B-instruct", "1,000B", "abc", ""])
    def test_invalid_rejected_at_load(self, bad):
        """非法参数量应加载期即报错，而非推迟到候选生成阶段."""
        with pytest.raises(ValidationError):
            self._make(parameter_count=bad)

