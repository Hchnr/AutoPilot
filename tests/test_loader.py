"""Loader 健壮性测试."""

import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from autopilot.loader import (
    InputLoadError,
    load_jsonl,
    load_slo,
    load_telemetry,
    load_yaml,
)
from autopilot.models import TelemetryRecord
from autopilot.models.slo import DEFAULT_P95_ITL_MS, DEFAULT_P95_TTFT_MS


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

    def test_yaml_set_root_rejected_as_non_mapping(self, tmp_path):
        """回归: ``!!set`` 的根节点也是 MappingNode，能通过 compose 阶段检查，
        但 safe_load 构造结果是 set。此前用 assert 收尾会泄漏裸 AssertionError，
        而不是带文件路径的 InputLoadError。"""
        p = tmp_path / "set.yaml"
        p.write_text("!!set\n? a\n? b\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="顶层应为映射") as exc_info:
            load_yaml(p)
        assert str(p) in str(exc_info.value)
        assert "set" in str(exc_info.value)

    def test_bad_syntax_reports_path(self, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("a: [1, 2\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="解析 YAML 失败"):
            load_yaml(p)

    def test_unsupported_yaml_tag_raises_input_load_error(self, tmp_path):
        """回归: 未知/自定义标签在 safe_load 构造阶段抛 ConstructorError，
        此前只包裹了 compose 阶段，会泄漏裸 traceback；应转为带路径的 InputLoadError."""
        p = tmp_path / "custom_tag.yaml"
        p.write_text("a: !custom value\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="解析 YAML 失败") as exc_info:
            load_yaml(p)
        assert str(p) in str(exc_info.value)

    def test_invalid_yaml_timestamp_value_reports_path(self, tmp_path):
        """回归: 非法日期标量在 safe_load 构造阶段抛 ValueError，而非 YAMLError.

        此前只捕获 yaml.YAMLError，CLI 最终只打印「month must be in 1..12」，
        既没有「解析 YAML 失败」也没有文件路径，用户无从定位是哪份配置写错了日期。
        """
        p = tmp_path / "bad_date.yaml"
        p.write_text("max_model_len: 2024-13-45\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="解析 YAML 失败") as exc_info:
            load_yaml(p)
        assert str(p) in str(exc_info.value)

    def test_invalid_yaml_timestamp_key_reports_path(self, tmp_path):
        """回归: 重复键检测阶段构造非法日期键同样抛 ValueError，须转为 InputLoadError."""
        p = tmp_path / "bad_date_key.yaml"
        p.write_text("2024-02-30: value\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="解析 YAML 失败") as exc_info:
            load_yaml(p)
        assert str(p) in str(exc_info.value)

    def test_invalid_explicit_int_scalar_reports_path(self, tmp_path):
        """回归: 显式 !!int 非法值在构造阶段抛 ValueError，须转为 InputLoadError."""
        p = tmp_path / "bad_int.yaml"
        p.write_text("a: !!int abc\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="解析 YAML 失败") as exc_info:
            load_yaml(p)
        assert str(p) in str(exc_info.value)

    def test_valid_yaml_timestamp_still_loads(self, tmp_path):
        """对照: 合法日期标量不应被上述包装误拒."""
        p = tmp_path / "good_date.yaml"
        p.write_text("release_date: 2024-02-29\n", encoding="utf-8")
        assert load_yaml(p)["release_date"].isoformat() == "2024-02-29"

    def test_self_referential_yaml_alias_does_not_crash(self, tmp_path):
        """回归: 自引用别名（``a: &x [*x]``）是合法 YAML，但 compose 会把别名
        解析成同一个 Node 对象，重复键遍历此前无限递归抛 RecursionError（CLI
        只捕获 RuntimeError/ValueError，直接泄漏裸 traceback）。"""
        p = tmp_path / "recursive_alias.yaml"
        p.write_text("a: &x [*x]\n", encoding="utf-8")
        data = load_yaml(p)
        assert data["a"][0] is data["a"]

    def test_duplicate_key_inside_anchored_mapping_still_detected(self, tmp_path):
        """对照: 给遍历加 visited 去重后，锚点映射内部的重复键仍必须报错."""
        p = tmp_path / "anchor_dup.yaml"
        p.write_text(
            "defaults: &d\n  replicas: 1\n  replicas: 2\ncopy: *d\n",
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError, match="重复键.*defaults.replicas"):
            load_yaml(p)

    def test_nested_alias_reuse_does_not_blow_up(self, tmp_path):
        """回归: 多层别名复用会让节点被重复遍历（无 visited 时呈指数级展开），
        现每个节点只检查一次；此配置按旧实现会遍历 2^22 个节点而卡死."""
        lines = ["a0: &a0 [1, 2]"]
        for i in range(1, 23):
            lines.append(f"a{i}: &a{i} [*a{i - 1}, *a{i - 1}]")
        p = tmp_path / "billion_laughs_lite.yaml"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        data = load_yaml(p)
        assert data["a22"][0] is data["a22"][1]

    @pytest.mark.parametrize(
        ("loader_fn_name", "source"),
        [
            ("load_model_spec", "examples/scenario_1_customer_service/model.yaml"),
            ("load_cluster", "examples/scenario_1_customer_service/cluster.yaml"),
            ("load_profiles", "examples/scenario_1_customer_service/runtime_profiles.yaml"),
            ("load_slo", "examples/scenario_1_customer_service/slo.yaml"),
            ("load_deployment_plan", "outputs/scenario_1/plan/deployment_plan.yaml"),
        ],
    )
    @pytest.mark.parametrize("non_str_line", ["1: typo\n", "true: typo\n"])
    def test_top_level_non_string_key_reports_clean_error(
        self, tmp_path, loader_fn_name, source, non_str_line
    ):
        """回归: YAML 顶层出现非字符串键时，``Model(**data)`` 会在 pydantic 之前
        抛 TypeError: keywords must be strings，CLI 只捕获 RuntimeError/ValueError
        会向用户泄漏裸 traceback。改走 model_validate 后应统一报带路径的 InputLoadError."""
        import autopilot.loader as loader_module

        loader_fn = getattr(loader_module, loader_fn_name)
        p = tmp_path / "config.yaml"
        text = Path(source).read_text(encoding="utf-8").rstrip("\n")
        p.write_text(f"{text}\n{non_str_line}", encoding="utf-8")
        with pytest.raises(InputLoadError, match="字段校验失败") as exc_info:
            loader_fn(p)
        assert str(p) in str(exc_info.value)
        assert "键必须是字符串" in str(exc_info.value)
        assert "1" in str(exc_info.value)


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

    @pytest.mark.parametrize("line", ["123", '"str"', "[1, 2]", "true", "null"])
    def test_non_object_line_rejected(self, tmp_path, line):
        """回归: 合法 JSON 但非对象(dict)的行应报清晰错误，而非 TypeError traceback."""
        p = tmp_path / "t.jsonl"
        p.write_text(line + "\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="应为对象"):
            load_jsonl(p)

    def test_non_object_line_in_traffic_reports_clean_error(self, tmp_path):
        """回归: traffic 含非对象行时，load_traffic 应报 InputLoadError 而非 TypeError."""
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text('{"timestamp_ms": 1, "input_tokens": 1, "output_tokens": 1}\n42\n')
        with pytest.raises(InputLoadError):
            load_traffic(p)

    def test_non_object_line_in_telemetry_reports_clean_error(self, tmp_path):
        """回归: telemetry 含非对象行时，load_telemetry 应报 InputLoadError."""
        from autopilot.loader import load_telemetry

        p = tmp_path / "telemetry.jsonl"
        p.write_text('"oops"\n')
        with pytest.raises(InputLoadError):
            load_telemetry(p)


class TestDirectoryInputRejected:
    """回归: 把目录当作输入文件传入时给出清晰错误，而非裸 OSError traceback.

    ``click.Path(exists=True)`` 允许目录通过校验，若 loader 不处理 OSError，
    用户会看到 ``IsADirectoryError`` traceback 而非友好的 Error 提示。
    """

    def test_load_jsonl_duplicate_key_rejected(self, tmp_path):
        """回归: JSONL 行内重复键不得静默 last-wins（与 YAML 重复键同源哲学）."""
        p = tmp_path / "dup.jsonl"
        p.write_text(
            '{"timestamp": "2026-01-01T00:00:00Z", "output_tokens": 100, "output_tokens": 999}\n',
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError, match="重复键: output_tokens"):
            load_jsonl(p)

    def test_load_yaml_directory_raises_input_load_error(self, tmp_path):
        with pytest.raises(InputLoadError, match="无法读取文件"):
            load_yaml(tmp_path)

    def test_load_jsonl_directory_raises_input_load_error(self, tmp_path):
        with pytest.raises(InputLoadError, match="无法读取文件"):
            load_jsonl(tmp_path)

    def test_load_yaml_non_utf8_raises_input_load_error(self, tmp_path):
        """回归: 非 UTF-8 文件（GBK/二进制垃圾）应给出清晰错误.

        此前读取阶段抛出的 UnicodeDecodeError 既不是 OSError 也不是 YAMLError，
        未被捕获，会以裸 traceback 泄漏给用户。
        """
        p = tmp_path / "gbk.yaml"
        p.write_bytes("约束: 中文".encode("gbk"))
        with pytest.raises(InputLoadError, match="不是合法 UTF-8 编码"):
            load_yaml(p)

    def test_load_jsonl_non_utf8_raises_input_load_error(self, tmp_path):
        p = tmp_path / "gbk.jsonl"
        p.write_bytes('{"时间": 1}'.encode("gbk"))
        with pytest.raises(InputLoadError, match="不是合法 UTF-8 编码"):
            load_jsonl(p)

    def test_load_jsonl_with_utf8_bom_tolerated(self, tmp_path):
        """回归: 带 UTF-8 BOM 的 JSONL 应正常加载.

        Windows 记事本/Excel 默认给 UTF-8 文件加 BOM；此前用 utf-8 读取会把 BOM
        留在首行，首行 JSON 解析失败并报「Unexpected UTF-8 BOM」，而同样文件作为
        YAML 却能读——同一个 BOM 两类输入行为不一致。
        """
        p = tmp_path / "bom.jsonl"
        content = '{"timestamp": "2026-01-01T00:00:00Z"}\n{"timestamp": "2026-01-01T00:05:00Z"}\n'
        p.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))
        assert load_jsonl(p) == [
            {"timestamp": "2026-01-01T00:00:00Z"},
            {"timestamp": "2026-01-01T00:05:00Z"},
        ]

    def test_load_yaml_duplicate_top_level_key_rejected(self, tmp_path):
        """回归: YAML 重复键不得静默 last-wins.

        PyYAML safe_load 对重复键静默取最后一个值——复制粘贴配置块时第一个值
        被无提示丢弃，与仓库「拒绝静默回退」哲学冲突。
        """
        p = tmp_path / "dup.yaml"
        p.write_text("gpu_pool: pool-a\ngpu_pool: pool-b\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="重复键"):
            load_yaml(p)

    def test_load_yaml_distinct_key_types_not_misreported_as_duplicate(
        self, tmp_path
    ):
        """回归: 1 与 "1" 在 safe_load 后是两个不同的键，不得误报重复键.

        此前去重用 ``str(key_node.value)``，不同标量类型折成同一文本后被拒绝，
        而错误文案还声称「PyYAML 会静默取最后一个值」——实际两个值都保留了。
        """
        p = tmp_path / "typed.yaml"
        p.write_text('1: a\n"1": b\n', encoding="utf-8")
        assert load_yaml(p) == {1: "a", "1": "b"}

    @pytest.mark.parametrize(
        ("text", "display"),
        [
            ("true: a\nTrue: b\n", "True"),
            ("null: a\n~: b\n", "~"),
            ("1: a\n1.0: b\n", "1.0"),
            ("false: a\n0: b\n", "0"),
        ],
    )
    def test_load_yaml_semantically_duplicate_keys_rejected(
        self, tmp_path, text, display
    ):
        """回归: 写法不同但 safe_load 后相等的键会静默覆盖，必须按解析值判重.

        此前只比较原始文本，true/True、null/~、1/1.0、false/0 这些键全部漏检，
        safe_load 静默取最后一个值。
        """
        p = tmp_path / "semantic_dup.yaml"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(InputLoadError, match=f"重复键.*{display}"):
            load_yaml(p)

    def test_load_yaml_duplicate_nested_key_rejected(self, tmp_path):
        p = tmp_path / "dup_nested.yaml"
        p.write_text(
            "params:\n  max_model_len: 32768\n  max_model_len: 16384\n",
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError, match="params.max_model_len"):
            load_yaml(p)

    def test_load_yaml_duplicate_key_inside_sequence_rejected(self, tmp_path):
        """回归: 序列项内嵌套映射的重复键也须被检测（第 599 轮修复的补漏）."""
        p = tmp_path / "seq_dup.yaml"
        p.write_text("pool:\n  - name: A\n    name: B\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="重复键"):
            load_yaml(p)

    def test_load_yaml_unique_keys_still_load(self, tmp_path):
        p = tmp_path / "ok.yaml"
        p.write_text("gpu_pool: pool-a\nparams:\n  max_model_len: 16384\n", encoding="utf-8")
        assert load_yaml(p) == {"gpu_pool": "pool-a", "params": {"max_model_len": 16384}}

    def test_load_yaml_with_utf8_bom_tolerated(self, tmp_path):
        p = tmp_path / "bom.yaml"
        p.write_bytes(b"\xef\xbb\xbfgpu_pool: pool-a\n")
        assert load_yaml(p) == {"gpu_pool": "pool-a"}

    def test_utf16_bom_error_names_the_encoding(self, tmp_path):
        """回归: Windows 记事本「Unicode」保存的文件应提示具体编码.

        此前只报 ``'utf-8' codec can't decode byte 0xff in position 0``，
        用户无法判断这是编码问题、也不知道该另存为 UTF-8。
        """
        p = tmp_path / "utf16.yaml"
        p.write_bytes('{"a": 1}\n'.encode("utf-16"))  # 自动带 UTF-16LE BOM
        for loader in (load_yaml, load_jsonl):
            with pytest.raises(InputLoadError, match="UTF-16 编码，请另存为 UTF-8"):
                loader(p)

    def test_utf32_bom_error_names_the_encoding(self, tmp_path):
        p = tmp_path / "utf32.yaml"
        p.write_bytes('{"a": 1}\n'.encode("utf-32"))
        with pytest.raises(InputLoadError, match="UTF-32 编码，请另存为 UTF-8"):
            load_yaml(p)

    def test_cr_only_line_endings_supported(self, tmp_path):
        """回归: 旧式 \\r 单换行（Classic Mac）应能按行切分."""
        p = tmp_path / "cr.jsonl"
        p.write_bytes(b'{"a": 1}\r{"a": 2}\r')
        assert load_jsonl(p) == [{"a": 1}, {"a": 2}]

    def test_cli_plan_non_utf8_input_no_traceback(self, tmp_path):
        """端到端: 非 UTF-8 的 --model 文件报友好错误而非 traceback."""
        from click.testing import CliRunner

        from autopilot.cli import main

        bad_model = tmp_path / "model_gbk.yaml"
        bad_model.write_bytes("模型: 中文".encode("gbk"))
        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "plan",
                "--model", str(bad_model),
                "--cluster", "examples/scenario_1_customer_service/cluster.yaml",
                "--backends", "examples/scenario_1_customer_service/backends.yaml",
                "--traffic", "examples/scenario_1_customer_service/traffic.jsonl",
                "--profiles",
                "examples/scenario_1_customer_service/runtime_profiles.yaml",
                "--slo", "examples/scenario_1_customer_service/slo.yaml",
                "--output", str(tmp_path / "out"),
            ],
        )
        assert result.exit_code != 0
        assert "不是合法 UTF-8 编码" in result.output
        assert "Traceback" not in result.output

    def test_cli_plan_directory_input_no_traceback(self, tmp_path):
        """端到端: 目录作为 --model 传入时 CLI 报友好错误而非 traceback."""
        from click.testing import CliRunner

        from autopilot.cli import main

        runner = CliRunner()
        result = runner.invoke(
            main,
            [
                "plan",
                "--model", str(tmp_path),
                "--cluster", "examples/scenario_1_customer_service/cluster.yaml",
                "--backends", "examples/scenario_1_customer_service/backends.yaml",
                "--traffic", "examples/scenario_1_customer_service/traffic.jsonl",
                "--profiles",
                "examples/scenario_1_customer_service/runtime_profiles.yaml",
                "--slo", "examples/scenario_1_customer_service/slo.yaml",
                "--output", str(tmp_path / "out"),
            ],
        )
        assert result.exit_code != 0
        assert "无法读取文件" in result.output
        assert "Traceback" not in result.output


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

    def test_mixed_timezone_offsets_ordered_chronologically(self, tmp_path):
        """验证: 混用不同时区偏移时按真实时刻排序，而非 ISO 字符串字典序.

        回归: 早期按字符串排序，'10:00+08:00'(=02:00Z) 会被排在 '03:00Z' 之后，
        导致窗口序号倒序，破坏「连续窗口」判定与 cooldown 回填。
        """
        p = tmp_path / "telem.jsonl"
        rows = [
            # 真实时刻 03:00Z（更晚）
            '{"timestamp": "2026-06-20T03:00:00Z", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}',
            # 真实时刻 02:00Z（更早），但字符串更大
            '{"timestamp": "2026-06-20T10:00:00+08:00", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}',
        ]
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")
        telemetry = load_telemetry(p)
        # 首个应为真实更早的 +08:00 记录
        assert telemetry[0].timestamp.endswith("+08:00")
        assert telemetry[1].timestamp.endswith("Z")

    def test_invalid_timestamp_reports_error(self, tmp_path):
        """验证: 非法时间戳给出带文件名与行号的清晰错误，而非裸 ValueError."""
        p = tmp_path / "telem.jsonl"
        p.write_text(
            '{"timestamp": "not-a-date", "request_rate": 1, "p95_ttft_ms": 100, '
            '"p95_itl_ms": 10, "gpu_utilization": 0.5, "kv_cache_utilization": 0.5}\n',
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError) as excinfo:
            load_telemetry(p)
        msg = str(excinfo.value)
        assert f"{p}:1" in msg
        assert "时间戳不是合法的 ISO 8601 时间" in msg

    def test_timestamp_error_points_to_offending_line(self, tmp_path):
        """回归: 坏时间戳在第 2 行时报错必须指向第 2 行，而不是只给文件名.

        此前时间戳格式错误要等到加载后的排序阶段才暴露，报错只有文件路径，
        上千行 telemetry 里无法定位是哪一条。
        """
        p = tmp_path / "telem.jsonl"
        good = (
            '{"timestamp": "2026-01-01T00:00:00Z", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}'
        )
        p.write_text(
            good + "\n" + good.replace("2026-01-01T00:00:00Z", "01/02/2026") + "\n",
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError) as excinfo:
            load_telemetry(p)
        assert f"{p}:2" in str(excinfo.value)

    def test_timestamp_validation_applies_to_model_construction(self):
        """校验器在模型边界生效：手工构造（非文件路径）同样拒绝坏时间戳."""
        with pytest.raises(ValidationError, match="时间戳不是合法的 ISO 8601 时间"):
            TelemetryRecord(
                timestamp="2026/01/01 00:00",
                request_rate=1,
                p95_ttft_ms=100,
                p95_itl_ms=10,
                gpu_utilization=0.5,
                kv_cache_utilization=0.5,
            )


class TestSloValidation:
    """SLO 约束边界校验."""

    def test_zero_ttft_rejected(self, tmp_path):
        p = tmp_path / "slo.yaml"
        p.write_text(
            "objective:\n  primary: minimize_hourly_cost\n"
            "constraints:\n  p95_ttft_ms: 0\n",
            encoding="utf-8",
        )
        with pytest.raises(
            InputLoadError, match="constraints.p95_ttft_ms: 应大于 0"
        ):
            load_slo(p)

    def test_capacity_headroom_of_one_rejected(self, tmp_path):
        """回归: headroom=1.0 要求「目标利用率 0」，任何有流量的 trace 都无解.

        该取值此前被放行，结果每个候选组合都在评分阶段被判「容量余量低于下限」，
        最终只报「无法生成任何可行部署方案」——用户会去加卡/换池，而真正要改的是
        SLO 里这个永远达不到的预留比例。
        """
        p = tmp_path / "slo.yaml"
        p.write_text(
            "objective:\n  primary: minimize_hourly_cost\n"
            "constraints:\n  minimum_capacity_headroom: 1.0\n",
            encoding="utf-8",
        )
        with pytest.raises(
            InputLoadError,
            match="constraints.minimum_capacity_headroom: 不能取 1.0（100% 余量）",
        ):
            load_slo(p)

    def test_partial_slo_uses_same_defaults_as_reconcile_fallback(self, tmp_path):
        """回归: 只写 objective 的 slo.yaml 与「完全没 SLO」必须用同一套默认阈值.

        此前是两套：SloConstraints 默认 1000/50，而 reconcile 无 SLO 时回退到
        800/45，终端与报告却统一宣称「内置默认阈值（TTFT 800ms / ITL 45ms）」。
        """
        p = tmp_path / "slo.yaml"
        p.write_text(
            "objective:\n  primary: minimize_hourly_cost\nconstraints: {}\n",
            encoding="utf-8",
        )
        constraints = load_slo(p).constraints
        assert constraints.p95_ttft_ms == DEFAULT_P95_TTFT_MS == 800.0
        assert constraints.p95_itl_ms == DEFAULT_P95_ITL_MS == 45.0

    def test_capacity_headroom_below_one_accepted(self, tmp_path):
        """0.99 这类「极保守但可达」的余量必须仍然可加载（只有 1.0 不可达）."""
        p = tmp_path / "slo.yaml"
        p.write_text(
            "objective:\n  primary: minimize_hourly_cost\n"
            "constraints:\n  minimum_capacity_headroom: 0.99\n",
            encoding="utf-8",
        )
        assert load_slo(p).constraints.minimum_capacity_headroom == 0.99


class TestNonFiniteValuesRejected:
    """回归: 输入边界必须拒绝 ±Inf/NaN，避免静默污染下游判断.

    JSON 允许 ``Infinity``、YAML 允许 ``.inf``/``.nan``，而 ``ge``/``gt`` 这类
    区间边界拦不住 ``+Inf``（``inf >= 0`` 恒真）。一条 ``p95_itl_ms=Infinity``
    会让分析摘要输出 ``avg=inf`` 并把上升趋势误报为 ``decreasing``；SLO 的
    ``p95_ttft_ms: .inf`` 则让 TTFT 硬约束恒成立，静默关闭约束。
    """

    def test_telemetry_infinity_rejected(self, tmp_path):
        p = tmp_path / "telem.jsonl"
        p.write_text(
            '{"timestamp": "2026-06-20T10:00:00Z", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": Infinity, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}\n',
            encoding="utf-8",
        )
        with pytest.raises(
            InputLoadError, match="p95_itl_ms: 应为有限数值（不接受 NaN/Inf）"
        ):
            load_telemetry(p)

    def test_telemetry_nan_rejected(self, tmp_path):
        p = tmp_path / "telem.jsonl"
        p.write_text(
            '{"timestamp": "2026-06-20T10:00:00Z", "request_rate": NaN, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}\n',
            encoding="utf-8",
        )
        with pytest.raises(
            InputLoadError, match="request_rate: 应为有限数值（不接受 NaN/Inf）"
        ):
            load_telemetry(p)

    def test_slo_infinite_ttft_rejected(self, tmp_path):
        p = tmp_path / "slo.yaml"
        p.write_text(
            "objective:\n  primary: minimize_hourly_cost\n"
            "constraints:\n  p95_ttft_ms: .inf\n",
            encoding="utf-8",
        )
        with pytest.raises(
            InputLoadError,
            match="constraints.p95_ttft_ms: 应为有限数值（不接受 NaN/Inf）",
        ):
            load_slo(p)

    def test_cluster_infinite_memory_rejected(self):
        """``memory_gb: .inf`` 会让显存可行性判断恒成立，必须加载期拒绝."""
        from autopilot.models import GpuPool

        with pytest.raises(ValidationError):
            GpuPool(
                id="p",
                gpu_type="H800-80GB",
                count=1,
                memory_gb=float("inf"),
                topology="nvlink",
                hourly_cost_per_gpu=1.0,
            )

    def test_profile_infinite_throughput_rejected(self):
        """``..._tokens_per_second: .inf`` 会让容量余量算成 nan 并绕过硬约束."""
        from autopilot.models import RuntimeProfile

        with pytest.raises(ValidationError):
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="bf16",
                tp=1,
                maximum_prefill_tokens_per_second=1.0,
                maximum_decode_tokens_per_second=float("inf"),
                base_ttft_ms=1.0,
                base_itl_ms=1.0,
            )


class TestClusterPoolIds:
    """GPU 池 id 唯一性校验."""

    def _cluster(self, ids):
        from autopilot.models import ClusterSpec, GpuPool

        return ClusterSpec(
            gpu_pools=[
                GpuPool(
                    id=i,
                    gpu_type="H800-80GB",
                    count=8,
                    memory_gb=80,
                    topology="nvlink",
                    hourly_cost_per_gpu=3.5,
                )
                for i in ids
            ]
        )

    def test_unique_ids_accepted(self):
        c = self._cluster(["a", "b"])
        assert len(c.gpu_pools) == 2

    def test_duplicate_ids_rejected(self):
        """回归: 重复池 id 会让 next() 反查静默只取第一个，应加载期拒绝."""
        with pytest.raises(ValidationError):
            self._cluster(["a", "a"])

    def test_empty_pools_rejected(self, tmp_path):
        """回归: 空 gpu_pools 会让候选空间为空，只报「无法生成任何可行部署方案」."""
        from autopilot.loader import load_cluster
        from autopilot.models import ClusterSpec

        with pytest.raises(ValidationError, match="gpu_pools 不能为空"):
            ClusterSpec(gpu_pools=[])

        p = tmp_path / "cluster.yaml"
        p.write_text("gpu_pools: []\n")
        with pytest.raises(InputLoadError, match="gpu_pools 不能为空"):
            load_cluster(p)


class TestGpuPoolTopology:
    """GPU 池互联拓扑取值校验."""

    def _pool(self, topology):
        from autopilot.models import GpuPool

        return GpuPool(
            id="a",
            gpu_type="H800-80GB",
            count=8,
            memory_gb=80,
            topology=topology,
            hourly_cost_per_gpu=3.5,
        )

    @pytest.mark.parametrize("ok", ["nvlink", "pcie"])
    def test_known_topology_accepted(self, ok):
        assert self._pool(ok).topology == ok

    @pytest.mark.parametrize("bad", ["NVLink", "nvlnk", "ib", ""])
    def test_unknown_topology_rejected(self, bad):
        """回归: 拼写偏差会静默回退到 1.2 通信惩罚，扭曲延迟估算，应加载期拒绝."""
        with pytest.raises(ValidationError):
            self._pool(bad)


class TestGpuPoolMemoryTypeConsistency:
    """型号名里的显存与 memory_gb 矛盾要能被识别出来.

    显存可行性 / max_num_seqs / 显存余量按 memory_gb 算，而吞吐与延迟画像按
    gpu_type 查：两者不是同一张卡时，产物里的「装得下」对应的是另一块卡。
    """

    def _pool(self, gpu_type, memory_gb):
        from autopilot.models import GpuPool

        return GpuPool(
            id="a",
            gpu_type=gpu_type,
            count=8,
            memory_gb=memory_gb,
            topology="nvlink",
            hourly_cost_per_gpu=3.5,
        )

    @pytest.mark.parametrize(
        ("gpu_type", "expected"),
        [
            ("H800-80GB", 80.0),
            ("l40s-48gb", 48.0),
            ("MI300X-192GB", 192.0),
            ("L4-24GB", 24.0),
            ("custom-accelerator", None),
            ("H100-SXM5", None),
        ],
    )
    def test_declared_memory_parsed_from_type_name(self, gpu_type, expected):
        from autopilot.models.cluster import declared_memory_gb

        assert declared_memory_gb(gpu_type) == expected

    @pytest.mark.parametrize(
        ("gpu_type", "memory_gb", "conflict"),
        [
            ("H800-80GB", 80, False),
            ("L40S-48GB", 48.0, False),
            ("L40S-48GB", 80, True),  # 复制 H800 池只改了型号名
            ("H800-80GB", 40, True),
            ("custom-accelerator", 80, False),  # 名字里没有容量，无从判断
        ],
    )
    def test_conflict_detection(self, gpu_type, memory_gb, conflict):
        pool = self._pool(gpu_type, memory_gb)
        assert pool.memory_gb_conflicts_with_type is conflict


class TestConfigUnknownFields:
    """配置模型禁止未知字段（拼写偏差不应被静默忽略并回退默认值）."""

    def test_gpu_pool_unknown_field_rejected(self):
        from autopilot.models import GpuPool

        with pytest.raises(ValidationError):
            GpuPool(
                id="a",
                gpu_type="H800-80GB",
                count=8,
                memory_g=80,  # 拼写偏差
                topology="nvlink",
                hourly_cost_per_gpu=3.5,
            )

    def test_backend_spec_unknown_field_rejected(self):
        from autopilot.models import BackendsConfig

        with pytest.raises(ValidationError):
            BackendsConfig.from_dict(
                {
                    "backends": {
                        "vllm": {
                            "supported_precisions": ["bf16"],
                            "tp_values": [1],
                            "pp_values": [1],
                            "features": {"prefix_cache": True},
                            "feature": {"chunked_prefill": True},  # 拼写偏差
                        }
                    }
                }
            )

    def test_runtime_profile_unknown_field_rejected(self):
        from autopilot.models import RuntimeProfile

        with pytest.raises(ValidationError):
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="bf16",
                tp=4,
                maximum_prefill_tokens_per_second=24000,
                maximum_decode_tokens_per_second=3600,
                base_ttft_ms=150,
                base_itl_ms=18,
                runtime_memory_overhead=7.0,  # 拼写偏差（缺 _gb）
            )

    def test_cluster_spec_unknown_field_rejected(self):
        """回归: cluster.yaml 顶层键拼写偏差（gpu_pool）会被静默忽略成空池列表，
        报出与原因无关的错误，应加载期拒绝."""
        from autopilot.models import ClusterSpec

        with pytest.raises(ValidationError):
            ClusterSpec(
                gpu_pool=[  # 拼写偏差（应为 gpu_pools）
                    {
                        "id": "a",
                        "gpu_type": "H800-80GB",
                        "count": 8,
                        "memory_gb": 80,
                        "topology": "nvlink",
                        "hourly_cost_per_gpu": 3.5,
                    }
                ]
            )

    def test_profiles_config_unknown_field_rejected(self):
        """回归: runtime_profiles.yaml 顶层键拼写偏差（profile）会被静默忽略成空
        列表，使全部查询降级为保守默认，应加载期拒绝."""
        from autopilot.models import ProfilesConfig

        with pytest.raises(ValidationError):
            ProfilesConfig(
                profile=[  # 拼写偏差（应为 profiles）
                    {
                        "gpu_type": "H800-80GB",
                        "backend": "vllm",
                        "precision": "bf16",
                        "tp": 4,
                        "maximum_prefill_tokens_per_second": 24000,
                        "maximum_decode_tokens_per_second": 3600,
                        "base_ttft_ms": 150,
                        "base_itl_ms": 18,
                    }
                ]
            )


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
        [("32B", 32.0), ("0.5b", 0.5), ("32", 32.0), (" 7B ", 7.0), ("405B", 405.0)],
    )
    def test_valid_parsing(self, value, expected):
        assert self._make(parameter_count=value).param_count_billion == expected

    @pytest.mark.parametrize("bad", ["7B-instruct", "1,000B", "abc", ""])
    def test_invalid_rejected_at_load(self, bad):
        """非法参数量应加载期即报错，而非推迟到候选生成阶段."""
        with pytest.raises(ValidationError):
            self._make(parameter_count=bad)

    @pytest.mark.parametrize("bad", ["0B", "0", "0.0B"])
    def test_zero_param_count_rejected(self, bad):
        """回归: 0 参数模型物理不存在，按 0 估算会让所有候选显存虚宽."""
        with pytest.raises(ValidationError):
            self._make(parameter_count=bad)

    @pytest.mark.parametrize(
        "bad", ["0.0000000001B", "0.0000000009", "0.0000000005b"]
    )
    def test_sub_one_param_count_rejected_after_truncation(self, bad):
        """回归: 正数十亿级参数量乘 1e9 后被 int() 截断成 0，仍能绕过 >0 校验.

        例如 0.0000000001B = 0.1 个参数，billion > 0 通过，但 param_count 取整
        为 0，与显式写 0B 的结果完全相同（权重显存按 0 算、所有候选显存虚宽）。
        现要求取整后的整数参数量至少为 1；恰好 1 个参数的边界仍可加载。
        """
        with pytest.raises(ValidationError):
            self._make(parameter_count=bad)

    def test_one_param_count_boundary_still_accepted(self):
        """对照: 0.000000001B 恰好换算为 1 个参数，不应被「不足 1」拒绝."""
        spec = self._make(parameter_count="0.000000001B")
        assert spec.param_count == 1

    @pytest.mark.parametrize("bad", ["9" * 400, "1" + "0" * 300])
    def test_overflowing_param_count_rejected_at_load(self, bad):
        """回归: 极长数字字符串能通过正则并加载, 直到 plan 才 OverflowError.

        ``"9"*400`` 被 float() 解析为 inf 仍通过 ``billion <= 0`` 校验；
        ``"1" + "0"*300`` 本身有限但与 1e9 相乘变 inf。两者在读取
        ``param_count`` 时都会以裸 ``OverflowError: cannot convert float
        infinity to integer`` 崩溃，而不是在加载边界给出参数数量错误。现要求
        解析结果与换算后的十亿倍都有限，加载期即拒绝；405B 超大但合法的对照
        仍可正常解析。
        """
        with pytest.raises(ValidationError):
            self._make(parameter_count=bad)

    def test_unknown_field_rejected(self):
        """回归: 字段名拼写偏差（num_layer）会被静默忽略并回退默认，应加载期拒绝."""
        with pytest.raises(ValidationError):
            self._make(num_layer=64)

    @pytest.mark.parametrize("bad", ["FP8", "bf-16", "fp8 ", "f16", ""])
    def test_unknown_precision_rejected(self, bad):
        """回归: 模型精度拼写偏差会让「模型精度 ∩ 后端精度」交集为空，
        静默丢弃所有对应候选（甚至完全无方案），应加载期拒绝.
        """
        with pytest.raises(ValidationError):
            self._make(supported_precisions=[bad])

    def test_empty_supported_precisions_rejected_at_load(self):
        """回归: 空精度列表曾静默通过加载，plan 阶段才报「无可行方案」.

        模型精度 ∩ 后端精度恒为空，真实原因是 model.yaml 没声明任何可用精度，
        却让用户去排查显存/SLO；现与其他非空列表校验一致在加载期拒绝。
        """
        with pytest.raises(ValidationError, match="supported_precisions 不能为空"):
            self._make(supported_precisions=[])
        # 正常非空列表仍通过
        assert self._make(supported_precisions=["bf16"]).supported_precisions == ["bf16"]

    def test_duplicate_model_precisions_rejected(self):
        """回归: 模型重复声明精度会让交集遍历重复产出相同候选."""
        with pytest.raises(ValidationError, match="supported_precisions 不能重复"):
            self._make(supported_precisions=["bf16", "bf16"])


class TestModelHeadDivisibility:
    """attention head / KV head 整除约束的加载期校验.

    回归: 若 head 关系不整除，head_dim 会静默向下取整，导致 KV 显存与 flash
    attention 假设被低估，且不会报错。这里验证加载期即拒绝。
    """

    def _make(self, **kw):
        from autopilot.models.model_spec import ModelSpec

        defaults = dict(
            name="qwen3-32b",
            parameter_count="32B",
            num_layers=64,
            hidden_size=5120,
            num_attention_heads=40,
            num_kv_heads=8,
            supported_precisions=["bf16"],
            max_model_len=32768,
        )
        defaults.update(kw)
        return ModelSpec(**defaults)

    def test_head_dim_computed(self):
        assert self._make().head_dim == 128

    def test_hidden_size_not_divisible_by_heads_rejected(self):
        with pytest.raises(ValidationError):
            self._make(hidden_size=5130)  # 5130 / 40 不整除

    def test_attention_heads_not_divisible_by_kv_heads_rejected(self):
        # 40 不能被 7 整除，但 hidden_size 仍能被 40 整除
        with pytest.raises(ValidationError):
            self._make(num_kv_heads=7)


class TestBackendParallelismValidation:
    """后端 TP/PP 取值的加载期校验."""

    def _load(self, tp_values, pp_values=None):
        from autopilot.models import BackendsConfig

        return BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": ["bf16"],
                        "tp_values": tp_values,
                        "pp_values": pp_values if pp_values is not None else [1],
                    }
                }
            }
        )

    def test_valid_values_accepted(self):
        cfg = self._load([1, 2, 4], [1, 2])
        assert cfg.backends["vllm"].tp_values == [1, 2, 4]

    @pytest.mark.parametrize("bad_tp", [[0], [1, 0], [], [-1]])
    def test_invalid_tp_rejected(self, bad_tp):
        """TP=0 会导致候选生成器取模除零，应在加载期拒绝."""
        with pytest.raises(ValidationError):
            self._load(bad_tp)

    @pytest.mark.parametrize("bad_pp", [[0], []])
    def test_invalid_pp_rejected(self, bad_pp):
        with pytest.raises(ValidationError):
            self._load([1, 2], bad_pp)

    @pytest.mark.parametrize(
        "tp, pp", [([1, 2, 2], [1]), ([1], [1, 1])]
    )
    def test_duplicate_parallelism_rejected(self, tp, pp):
        """回归: 重复的 TP/PP 取值会生成完全相同的候选并挤占备选方案."""
        with pytest.raises(ValidationError, match="不能重复"):
            self._load(tp, pp)


class TestBackendPrecisions:
    """后端 supported_precisions 取值校验.

    回归: 候选生成器取「模型精度 ∩ 后端精度」，后端精度拼写偏差（如 ``FP8``）
    会让交集为空，静默丢弃所有对应候选，故应在加载边界拒绝未知取值。
    """

    def _load(self, precisions):
        from autopilot.models import BackendsConfig

        return BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": precisions,
                        "tp_values": [1],
                        "pp_values": [1],
                    }
                }
            }
        )

    @pytest.mark.parametrize(
        "ok", [["bf16"], ["bf16", "fp8"], ["fp16", "int8", "int4"]]
    )
    def test_known_precisions_accepted(self, ok):
        assert self._load(ok).backends["vllm"].supported_precisions == ok

    @pytest.mark.parametrize("bad", [["FP8"], ["bf-16"], ["f8"], ["bf16", "fp8 "], [""]])
    def test_unknown_precisions_rejected(self, bad):
        with pytest.raises(ValidationError):
            self._load(bad)

    def test_empty_rejected(self):
        with pytest.raises(ValidationError):
            self._load([])

    def test_duplicate_precisions_rejected(self):
        """回归: 重复精度会让候选生成器对同一精度生成重复候选."""
        with pytest.raises(ValidationError, match="不能重复"):
            self._load(["bf16", "bf16"])


class TestTrafficRecordBounds:
    """流量记录数值边界（系统边界输入校验）."""

    def test_negative_tokens_rejected(self, tmp_path):
        """回归: 负数 token 会污染百分位/并发估算，应在加载期拒绝."""
        p = tmp_path / "traffic.jsonl"
        p.write_text('{"timestamp_ms": 1, "input_tokens": -1, "output_tokens": 5}\n')
        from autopilot.loader import load_traffic

        with pytest.raises(
            InputLoadError,
            match="input_tokens: 应大于等于 0",
        ):
            load_traffic(p)

    def test_zero_tokens_accepted(self, tmp_path):
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text('{"timestamp_ms": 1, "input_tokens": 0, "output_tokens": 0}\n')
        assert len(load_traffic(p)) == 1

    @pytest.mark.parametrize("bad", ["interactiv", "Interactive", "urgent", ""])
    def test_unknown_priority_rejected(self, tmp_path, bad):
        """回归: priority 拼写错误会静默丢失延迟敏感计数，应在加载期拒绝."""
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text(
            '{"timestamp_ms": 1, "input_tokens": 1, "output_tokens": 1, '
            f'"priority": "{bad}"}}\n'
        )
        with pytest.raises(
            InputLoadError,
            match="priority: 取值必须是 'interactive', 'batch' or 'background' 之一",
        ):
            load_traffic(p)

    @pytest.mark.parametrize("ok", ["interactive", "batch", "background"])
    def test_known_priority_accepted(self, tmp_path, ok):
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text(
            '{"timestamp_ms": 1, "input_tokens": 1, "output_tokens": 1, '
            f'"priority": "{ok}"}}\n'
        )
        assert load_traffic(p)[0].priority == ok

    def test_unknown_field_rejected(self, tmp_path):
        """回归: 字段名拼写偏差（prority）会被静默忽略并回退默认 interactive，
        把 batch 请求当作延迟敏感，应在加载期拒绝."""
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text(
            '{"timestamp_ms": 1, "input_tokens": 1, "output_tokens": 1, '
            '"prority": "batch"}\n'
        )
        with pytest.raises(InputLoadError, match="prority: 不支持的字段"):
            load_traffic(p)


class TestTelemetryRecordFields:
    """Telemetry 记录字段校验."""

    def _row(self, **kw):
        base = {
            "timestamp": "2026-01-01T00:00:00Z",
            "request_rate": 1,
            "p95_ttft_ms": 1,
            "p95_itl_ms": 1,
            "gpu_utilization": 0.5,
            "kv_cache_utilization": 0.5,
        }
        base.update(kw)
        import json

        return json.dumps(base)

    def test_unknown_field_rejected(self, tmp_path):
        """回归: 拼错 oom_count（omm_count）会被静默忽略并回退 0，
        悄悄丢弃真实 OOM 信号，应在加载期拒绝."""
        from autopilot.loader import load_telemetry

        p = tmp_path / "telemetry.jsonl"
        p.write_text(self._row(omm_count=99) + "\n")
        with pytest.raises(InputLoadError, match="omm_count: 不支持的字段"):
            load_telemetry(p)

    def test_known_fields_accepted(self, tmp_path):
        from autopilot.loader import load_telemetry

        p = tmp_path / "telemetry.jsonl"
        p.write_text(self._row(oom_count=3, error_rate=0.01) + "\n")
        assert load_telemetry(p)[0].oom_count == 3


class TestBackendKvCacheDtypes:
    """后端 KV cache dtype 取值校验."""
    def _load(self, dtypes):
        from autopilot.models import BackendsConfig

        return BackendsConfig.from_dict(
            {
                "backends": {
                    "vllm": {
                        "supported_precisions": ["bf16"],
                        "supported_kv_cache_dtypes": dtypes,
                        "tp_values": [1],
                        "pp_values": [1],
                    }
                }
            }
        )

    @pytest.mark.parametrize(
        "ok", [["auto"], ["auto", "fp8"], ["bf16", "fp16", "int8", "int4"]]
    )
    def test_known_dtypes_accepted(self, ok):
        assert self._load(ok).backends["vllm"].supported_kv_cache_dtypes == ok

    @pytest.mark.parametrize("bad", [["f8"], ["auto", "fp9"], ["INT8"], [""]])
    def test_unknown_dtype_rejected(self, bad):
        """回归: 未知 KV dtype 会让显存估算静默回退且质量惩罚被跳过，应加载期拒绝."""
        with pytest.raises(ValidationError):
            self._load(bad)

    def test_empty_rejected(self):
        with pytest.raises(ValidationError):
            self._load([])

    def test_duplicate_kv_cache_dtypes_rejected(self):
        """回归: 重复 KV dtype 会生成重复候选并挤占备选方案."""
        with pytest.raises(ValidationError, match="不能重复"):
            self._load(["auto", "auto"])


class TestBackendsConfigStructure:
    """backends.yaml 结构非法时应给出清晰 ValueError 而非裸 TypeError/AttributeError.

    回归: ``BackendsConfig.from_dict`` 此前假设 ``backends`` 是「名称 -> 映射」，
    遇到 ``vllm:``（值为 null）、``backends:`` 为列表或 null 时会以
    裸 ``TypeError``/``AttributeError`` 崩溃；CLI 只捕获 ``ValueError``，
    导致真实使用打印 traceback 而非友好错误。此外顶层键拼写偏差
    （``backend``）会被静默忽略成空后端集合，报出与原因无关的错误。
    """

    def test_null_backend_spec_rejected(self, tmp_path):
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text("backends:\n  vllm:\n")
        with pytest.raises(ValueError):
            load_backends(p)

    def test_list_backend_spec_rejected(self, tmp_path):
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text("backends:\n  vllm:\n    - a\n")
        with pytest.raises(ValueError):
            load_backends(p)

    def test_list_backends_rejected(self, tmp_path):
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text("backends:\n  - vllm\n")
        with pytest.raises(ValueError):
            load_backends(p)

    def test_null_backends_rejected(self, tmp_path):
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text("backends: null\n")
        with pytest.raises(ValueError):
            load_backends(p)

    def test_missing_backends_key_rejected(self, tmp_path):
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text("foo: 1\n")
        with pytest.raises(ValueError):
            load_backends(p)

    def test_top_level_key_typo_rejected(self, tmp_path):
        """回归: 把 backends 拼成 backend 会被静默忽略并得到空后端集合，
        最终报出「无法生成任何可行方案」这类与原因无关的错误，应加载期拒绝."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backend:\n  vllm:\n    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
        )
        with pytest.raises(ValueError, match="未知顶层字段"):
            load_backends(p)

    def test_mixed_type_unknown_top_level_keys_rejected_cleanly(self, tmp_path):
        """回归: 顶层同时出现字符串与整数未知键时 sorted() 抛 TypeError
        （'<' not supported between str and int），CLI 未捕获会泄漏裸 traceback."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n  vllm:\n    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
            "foo: 1\n2: 3\n"
        )
        with pytest.raises(ValueError, match="未知顶层字段") as exc_info:
            load_backends(p)
        assert str(p) in str(exc_info.value)
        assert "2" in str(exc_info.value)

    def test_non_string_key_in_backend_spec_rejected_cleanly(self, tmp_path):
        """回归: YAML 里的 ``1:`` 键会原样进入 ``BackendSpec(**spec)``，
        Python 抛 TypeError（keywords must be strings），此前直接裸 traceback."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n  vllm:\n    1: oops\n"
            "    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
        )
        with pytest.raises(ValueError, match="非字符串字段名") as exc_info:
            load_backends(p)
        assert str(p) in str(exc_info.value)
        assert "1" in str(exc_info.value)

    def test_string_keys_in_backend_spec_still_load(self, tmp_path):
        """对照: 合法字符串键（含嵌套 features）不应被上述校验误拒."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n  vllm:\n"
            "    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
            "    features: {prefix_cache: true}\n"
        )
        cfg = load_backends(p)
        assert cfg.backends["vllm"].features == {"prefix_cache": True}

    def test_empty_backends_rejected(self, tmp_path):
        """回归: 空后端集合下游必然无法生成方案，应在加载期给出明确错误."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text("backends: {}\n")
        with pytest.raises(ValueError, match="至少需要声明一个"):
            load_backends(p)

    def test_malformed_backends_via_cli_no_traceback(self, tmp_path):
        """回归: 真实 CLI 调用中结构非法应报清晰错误而非 traceback."""
        from click.testing import CliRunner

        from autopilot.cli import main

        ex = tmp_path
        (ex / "backends.yaml").write_text("backends:\n  vllm:\n")
        result = CliRunner().invoke(
            main,
            [
                "plan",
                "--model",
                "examples/scenario_1_customer_service/model.yaml",
                "--cluster",
                "examples/scenario_1_customer_service/cluster.yaml",
                "--backends",
                str(ex / "backends.yaml"),
                "--traffic",
                "examples/scenario_1_customer_service/traffic.jsonl",
                "--profiles",
                "examples/scenario_1_customer_service/runtime_profiles.yaml",
                "--slo",
                "examples/scenario_1_customer_service/slo.yaml",
                "--output",
                str(ex / "out"),
            ],
        )
        assert result.exit_code != 0
        assert "Traceback" not in result.output

    def test_structural_error_carries_actual_backends_path(self, tmp_path):
        """回归: 结构错误此前抛裸 ValueError，消息里没有真实 --backends 路径，
        且部分文案写死 "backends.yaml"，与其余 loader 携带路径的约定不一致."""
        from click.testing import CliRunner

        from autopilot.cli import main
        from autopilot.loader import load_backends

        p = tmp_path / "renamed_backends.yaml"
        p.write_text("backends:\n  vllm:\n")
        with pytest.raises(InputLoadError, match=re.escape(str(p))):
            load_backends(p)

        typo = tmp_path / "backend_typo.yaml"
        typo.write_text("backend:\n  vllm:\n    supported_precisions: [bf16]\n")
        with pytest.raises(InputLoadError) as exc:
            load_backends(typo)
        assert str(typo) in str(exc.value)
        assert "backends.yaml" not in str(exc.value)

        ex = tmp_path / "run"
        ex.mkdir()
        result = CliRunner().invoke(
            main,
            [
                "plan",
                "--model",
                "examples/scenario_1_customer_service/model.yaml",
                "--cluster",
                "examples/scenario_1_customer_service/cluster.yaml",
                "--backends",
                str(p),
                "--traffic",
                "examples/scenario_1_customer_service/traffic.jsonl",
                "--profiles",
                "examples/scenario_1_customer_service/runtime_profiles.yaml",
                "--slo",
                "examples/scenario_1_customer_service/slo.yaml",
                "--output",
                str(ex / "out"),
            ],
        )
        assert result.exit_code != 0
        assert str(p) in result.output

    def test_valid_backends_still_load_without_error(self, tmp_path):
        """负控: 包装结构错误不影响合法 backends.yaml 的正常加载."""
        from autopilot.loader import load_backends

        p = tmp_path / "renamed_backends.yaml"
        p.write_text(
            "backends:\n  vllm:\n    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
        )
        backends = load_backends(p)
        assert list(backends.backends) == ["vllm"]

    def test_explicit_backend_name_conflicting_with_key_rejected(self, tmp_path):
        """回归: spec 里显式写的 name 与映射键不一致时会被静默覆盖成映射键，
        用户以为生效的后端名无声失效；应在加载期给出清晰错误."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n  vllm:\n    name: sglang\n    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
        )
        with pytest.raises(ValueError, match="与映射键不一致"):
            load_backends(p)

    def test_explicit_backend_name_matching_key_accepted(self, tmp_path):
        """显式 name 与映射键一致属冗余写法，不应报错."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n  vllm:\n    name: vllm\n    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
        )
        backends = load_backends(p)
        assert list(backends.backends) == ["vllm"]
        assert backends.backends["vllm"].name == "vllm"


class TestProfilesUniqueKeys:
    """运行画像匹配键唯一性校验."""

    def _profile(self, decode: float, tp: int = 1):
        from autopilot.models.profile import RuntimeProfile

        return RuntimeProfile(
            gpu_type="H800-80GB",
            backend="vllm",
            precision="bf16",
            tp=tp,
            maximum_prefill_tokens_per_second=5000,
            maximum_decode_tokens_per_second=decode,
            base_ttft_ms=100,
            base_itl_ms=10,
        )

    def test_unique_keys_accepted(self):
        from autopilot.models.profile import ProfilesConfig

        cfg = ProfilesConfig(profiles=[self._profile(1000, 1), self._profile(2000, 2)])
        assert len(cfg.profiles) == 2

    def test_duplicate_keys_rejected(self):
        """回归: 重复匹配键会让后一条 profile 被查询静默忽略，应在加载期拒绝."""
        from autopilot.models.profile import ProfilesConfig

        with pytest.raises(ValidationError):
            ProfilesConfig(profiles=[self._profile(1000), self._profile(9999)])


class TestDeploymentPlanDtypes:
    """部署方案精度/KV dtype 取值校验（reconcile 的外部输入）."""

    def _plan(self, **kw):
        from autopilot.models import DeploymentPlan

        base = dict(
            gpu_pool="p",
            gpu_type="H800-80GB",
            backend="vllm",
            replicas=2,
            tensor_parallel=1,
            pipeline_parallel=1,
            precision="bf16",
            kv_cache_dtype="auto",
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            enable_prefix_cache=False,
            enable_chunked_prefill=False,
        )
        base.update(kw)
        return DeploymentPlan(**base)

    @pytest.mark.parametrize("ok", ["bf16", "fp16", "fp8", "int8", "int4"])
    def test_known_precision_accepted(self, ok):
        assert self._plan(precision=ok).precision == ok

    @pytest.mark.parametrize("bad", ["bf-16", "Fp8", "q8", ""])
    def test_unknown_precision_rejected(self, bad):
        """回归: 精度拼写错误会让显存估算静默回退到 2 字节，应加载期拒绝."""
        with pytest.raises(ValidationError):
            self._plan(precision=bad)

    @pytest.mark.parametrize("ok", ["auto", "bf16", "fp8", "int8", "int4"])
    def test_known_kv_dtype_accepted(self, ok):
        assert self._plan(kv_cache_dtype=ok).kv_cache_dtype == ok

    @pytest.mark.parametrize("bad", ["f8", "int-4", "bfloat16", ""])
    def test_unknown_kv_dtype_rejected(self, bad):
        """回归: KV dtype 拼写错误（如 int-4）会被按 2 字节处理，
        导致错误建议切换到 fp8，实际翻倍 KV 占用，应加载期拒绝."""
        with pytest.raises(ValidationError):
            self._plan(kv_cache_dtype=bad)

    def test_reconcile_load_rejects_typo_kv_dtype(self, tmp_path):
        """回归: reconcile 读取 plan 时的 KV dtype 拼写错误应给出清晰错误."""
        from autopilot.loader import load_deployment_plan

        p = tmp_path / "plan.yaml"
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: int-4\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
        )
        with pytest.raises(InputLoadError, match="不支持的 KV cache dtype: int-4"):
            load_deployment_plan(p)

    def test_plan_without_pool_capacity_loads(self, tmp_path):
        """验证: 旧 plan 文件没有 gpu_pool_capacity 时正常加载为 None.

        该字段是后加的（reconcile 扩容的物理上限），已入库的历史 plan 不应因为
        缺字段而拒绝加载，此时扩容退化为只看 SLO 的 GPU 预算。
        """
        from autopilot.loader import load_deployment_plan

        p = tmp_path / "plan.yaml"
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
        )
        plan = load_deployment_plan(p)
        assert plan.gpu_pool_capacity is None

    def test_plan_batch_budget_smaller_than_seqs_rejected(self, tmp_path):
        """回归: max_num_batched_tokens < max_num_seqs 的 plan 必须在加载期被拒.

        该组合下单批 token 预算装不下一个满批的序列数，vLLM/SGLang 启动时直接
        拒绝；此前可以被静默读入，reconcile 甚至会给出「当前部署在可接受范围内」，
        而 decision_log 连 max_num_batched_tokens 都不打印——运维看不出这份
        plan 根本起不来。
        """
        from autopilot.loader import InputLoadError, load_deployment_plan

        p = tmp_path / "plan.yaml"
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 32\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
        )
        with pytest.raises(InputLoadError, match="max_num_batched_tokens"):
            load_deployment_plan(p)
        # 边界: 恰好相等是合法配置（一个满批刚好塞满单批预算）
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 64\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
        )
        assert load_deployment_plan(p).max_num_seqs == 64

    def test_plan_unknown_field_rejected(self):
        """回归: DeploymentPlan 是唯一未设 extra=forbid 的外部输入模型.

        reconcile 读取的是外部提供的 deployment_plan.yaml，字段名拼写偏差此前会被
        静默忽略并回退到默认值（如 ``prefill_chunk`` → prefill_chunk_size 落回
        2048），运维以为改了配置实则用的是默认参数——与 SLO/cluster/profile/
        telemetry/backend 等所有兄弟模型的「加载期拒绝未知字段」口径不一致。
        """
        from autopilot.models import DeploymentPlan

        with pytest.raises(ValidationError):
            DeploymentPlan(
                gpu_pool="p",
                gpu_type="H800-80GB",
                backend="vllm",
                replicas=2,
                tensor_parallel=1,
                pipeline_parallel=1,
                precision="bf16",
                kv_cache_dtype="auto",
                max_num_seqs=64,
                max_num_batched_tokens=8192,
                enable_prefix_cache=False,
                enable_chunked_prefill=False,
                prefill_chunk=8192,  # 拼写偏差（应为 prefill_chunk_size）
            )

    @pytest.mark.parametrize(
        "field",
        [
            "score",
            "estimated_hourly_cost",
            "estimated_p95_ttft_ms",
            "estimated_capacity_headroom",
            "estimated_memory_headroom",
        ],
    )
    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_metric_rejected(self, field, bad):
        """回归: plan 的估算值出现 NaN/Inf 必须在加载期拒绝.

        reconcile 直接按这些字段做大小比较：estimated_capacity_headroom=.nan
        会让「> 0」恒为假，缩容时跳过容量余量塌陷投影（与 minimum_capacity_headroom
        约束相矛盾的沉默）；.inf 则会让成本/余量结论与报告数值全部失真。此前
        DeploymentPlan 是唯一未禁止非有限数值的输入模型，.nan 可从 YAML 静默读入。
        """
        with pytest.raises(ValidationError):
            self._plan(**{field: bad})

    @pytest.mark.parametrize(
        ("field", "bad"),
        [
            ("estimated_hourly_cost", -0.01),
            ("estimated_peak_memory_per_gpu_gb", -1.0),
            ("estimated_capacity_headroom", -0.01),
            ("estimated_capacity_headroom", 1.01),
            ("estimated_memory_headroom", -0.01),
            ("estimated_memory_headroom", 1.01),
            ("estimated_p95_ttft_ms", -1.0),
            ("estimated_p95_itl_ms", -1.0),
            ("score", -0.01),
            ("score", 1.01),
            ("confidence", -0.01),
            ("confidence", 1.01),
        ],
    )
    def test_out_of_range_metric_rejected(self, field, bad):
        """回归: 负成本/负延迟/越界余量/越界置信度必须在加载期拒绝.

        这些字段此前只禁止 NaN/Inf，仍接受物理上不可能的取值：
        ``estimated_hourly_cost: -500`` 让 plan 报告打印「$-500.00」「月成本
        $-360000」，且触发「成本未知（单价为 0）」的分支给出与负成本矛盾的说明；
        ``estimated_memory_headroom: 1.5`` 让 reconcile 的占用估算
        ``1 - headroom`` 变成负数（-50%），峰值显存超过单卡容量也判不出 TP
        减半会 OOM；``confidence: 1.5`` 让 CLI/报告显示「置信度 1.50（exact）」。
        与 TelemetryRecord 的利用率/错误率 [0,1] 边界保持同一口径。
        """
        with pytest.raises(ValidationError):
            self._plan(**{field: bad})

    @pytest.mark.parametrize(
        ("field", "ok"),
        [
            ("estimated_hourly_cost", 0.0),
            ("estimated_peak_memory_per_gpu_gb", 0.0),
            ("estimated_capacity_headroom", 0.0),
            ("estimated_capacity_headroom", 1.0),
            ("estimated_memory_headroom", 0.0),
            ("estimated_memory_headroom", 1.0),
            ("estimated_p95_ttft_ms", 0.0),
            ("estimated_p95_itl_ms", 0.0),
            ("score", 0.0),
            ("score", 1.0),
            ("confidence", 0.0),
            ("confidence", 1.0),
        ],
    )
    def test_metric_boundary_values_accepted(self, field, ok):
        """对照: 边界值（0、1）均为合法取值，不得误拒.

        旧 plan 文件缺省字段落回 0.0、精确匹配的置信度是 1.0、容量刚好打平的
        余量是 0.0，这些都是合法输入。
        """
        assert getattr(self._plan(**{field: ok}), field) == ok

    def test_reconcile_load_rejects_negative_cost_and_over_confident(self, tmp_path):
        """回归: plan 文件里的负成本 / 越界置信度应加载期报错."""
        from autopilot.loader import InputLoadError, load_deployment_plan

        base = (
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
        )
        p = tmp_path / "plan.yaml"
        p.write_text(base + "estimated_hourly_cost: -500.0\n")
        with pytest.raises(InputLoadError, match="estimated_hourly_cost"):
            load_deployment_plan(p)
        p.write_text(base + "confidence: 1.5\n")
        with pytest.raises(InputLoadError, match="confidence"):
            load_deployment_plan(p)
        # 对照: 合法范围内的成本与置信度正常加载
        p.write_text(
            base + "estimated_hourly_cost: 14.0\nconfidence: 1.0\n"
            "estimated_memory_headroom: 0.75\n"
        )
        plan = load_deployment_plan(p)
        assert plan.estimated_hourly_cost == 14.0
        assert plan.confidence == 1.0
        assert plan.estimated_memory_headroom == 0.75

    def test_reconcile_load_rejects_nan_headroom(self, tmp_path):
        """回归: plan 文件里的 estimated_capacity_headroom: .nan 应加载期报错."""
        from autopilot.loader import InputLoadError, load_deployment_plan

        p = tmp_path / "plan.yaml"
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
            "estimated_capacity_headroom: .nan\n"
        )
        with pytest.raises(InputLoadError, match="estimated_capacity_headroom"):
            load_deployment_plan(p)
        # 对照: 有限数值同样可正常加载
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
            "estimated_capacity_headroom: 0.25\n"
        )
        assert load_deployment_plan(p).estimated_capacity_headroom == 0.25

    def test_reconcile_load_rejects_typo_prefill_chunk(self, tmp_path):
        """回归: plan 文件里 prefill_chunk_size 写错不应静默回退到默认 2048."""
        from autopilot.loader import load_deployment_plan

        p = tmp_path / "plan.yaml"
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: true\n"
            "prefill_chunk: 8192\n"  # 拼写偏差（应为 prefill_chunk_size）
        )
        with pytest.raises(InputLoadError, match="prefill_chunk: 不支持的字段"):
            load_deployment_plan(p)

    def test_reconcile_load_accepts_slo_snapshot_extras(self, tmp_path):
        """对照: plan 文件携带 slo_snapshot 附加键时仍应正常加载（被显式剔除）."""
        from autopilot.loader import load_deployment_plan

        p = tmp_path / "plan.yaml"
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
            "slo_snapshot:\n  objective: {primary: minimize_hourly_cost}\n"
            "  constraints: {p95_ttft_ms: 800, p95_itl_ms: 45}\n"
        )
        plan = load_deployment_plan(p)
        assert plan.prefill_chunk_size == 2048  # 默认值，未受影响


class TestP99E2EReservedField:
    """p99_e2e_ms 保留字段：随 SLO 加载并透传到快照，但不参与硬约束.

    回归背景: 该字段被接受但评分器不使用，此前仅 slo.py 内联注释声明，
    README/docs 未披露（docs/key-considerations.md §6 现已声明）。
    本测试锁定「加载透传 + 快照携带」的行为，防止未来静默变更。
    """

    def _slo_with(self, constraints_yaml: str, tmp_path):
        from autopilot.loader import load_slo

        p = tmp_path / "slo.yaml"
        p.write_text(
            "objective: {primary: minimize_hourly_cost}\n"
            f"constraints: {constraints_yaml}\n"
        )
        return load_slo(p)

    def test_p99_e2e_ms_loaded_and_snapshotted(self, tmp_path):
        slo = self._slo_with("{p95_ttft_ms: 800, p95_itl_ms: 45, p99_e2e_ms: 8000}", tmp_path)
        assert slo.constraints.p99_e2e_ms == 8000.0
        assert slo.constraints.p95_ttft_ms == 800.0

    def test_p99_e2e_ms_default_when_absent(self, tmp_path):
        slo = self._slo_with("{p95_ttft_ms: 800, p95_itl_ms: 45}", tmp_path)
        assert slo.constraints.p99_e2e_ms == 10000.0


class TestTelemetryRecordBounds:
    """Telemetry 记录数值边界."""

    @pytest.mark.parametrize(
        "over",
        [
            {"gpu_utilization": 1.5},
            {"gpu_utilization": -0.1},
            {"kv_cache_utilization": 2.0},
            {"error_rate": 1.1},
            {"oom_count": -1},
            {"request_rate": -1},
            {"queue_depth": -1},
            {"p95_ttft_ms": -1},
        ],
    )
    def test_out_of_range_rejected(self, tmp_path, over):
        """回归: 越界遥测值会污染阈值判断，应在加载期拒绝."""
        import json

        base = {
            "timestamp": "2026-01-01T00:00:00Z",
            "request_rate": 1.0,
            "p95_ttft_ms": 100,
            "p95_itl_ms": 10,
            "gpu_utilization": 0.5,
            "kv_cache_utilization": 0.5,
        }
        base.update(over)
        p = tmp_path / "telemetry.jsonl"
        p.write_text(json.dumps(base) + "\n")
        field = next(iter(over))
        with pytest.raises(InputLoadError, match=f"{field}: 应"):
            load_telemetry(p)

    def test_valid_record_accepted(self, tmp_path):
        p = tmp_path / "telemetry.jsonl"
        p.write_text(
            '{"timestamp": "2026-01-01T00:00:00Z", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5, "oom_count": 0, "error_rate": 0.0}\n'
        )
        assert len(load_telemetry(p)) == 1

    def test_out_of_range_rejected_via_cli(self, tmp_path):
        """回归: CLI 收到越界遥测时应给出清晰错误而非 traceback."""
        from click.testing import CliRunner

        from autopilot.cli import main

        plan = tmp_path / "plan.yaml"
        plan.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 1\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: bf16\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
        )
        tele = tmp_path / "telemetry.jsonl"
        tele.write_text(
            '{"timestamp": "2026-01-01T00:00:00Z", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 9, '
            '"kv_cache_utilization": 0.5}\n'
        )
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan),
                "--telemetry",
                str(tele),
                "--output",
                str(tmp_path / "out"),
            ],
        )
        assert result.exit_code != 0
        assert "Traceback" not in result.output



class TestFieldValidationErrorMessage:
    """回归: 字段校验失败的报错要能定位（文件 + JSONL 行号）且不夹 pydantic 原文."""

    def test_telemetry_error_carries_path_and_lineno(self, tmp_path):
        """回归: 字段校验失败必须指出文件与第几条记录.

        此前 ``ValidationError`` 直接冒到 CLI，输出形如
        ``1 validation error for TelemetryRecord ... Field required
        [type=missing, input_value={...}] For further information visit
        https://errors.pydantic.dev/...``：没有文件名、没有行号，一份上千行的
        telemetry 里根本无从定位，还夹着对运维无意义的 pydantic 文档链接。
        """
        p = tmp_path / "telemetry.jsonl"
        p.write_text(
            '{"timestamp": "2026-01-01T00:00:00Z", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}\n'
            '{"timestamp": "2026-01-01T00:01:00Z", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}\n'
            '{"timestamp": "2026-01-01T00:02:00Z", "request_rate": 1}\n',
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError) as excinfo:
            load_telemetry(p)
        msg = str(excinfo.value)
        assert f"{p}:3:" in msg
        assert "缺少必填字段" in msg
        assert "errors.pydantic.dev" not in msg

    def test_traffic_error_carries_path_and_lineno(self, tmp_path):
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text(
            '{"timestamp_ms": 1, "input_tokens": 1, "output_tokens": 1}\n'
            '{"timestamp_ms": 2, "input_tokens": -1, "output_tokens": 1}\n',
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError) as excinfo:
            load_traffic(p)
        assert f"{p}:2:" in str(excinfo.value)

    def test_model_yaml_quality_retention_is_rejected_loudly(self, tmp_path):
        """回归: model.yaml 里的 minimum_quality_retention 曾被静默忽略.

        ModelSpec 曾保留一个同名但无人读取的字段（注释自称「保留字段」），三个示例
        model.yaml 也都写着它：用户在 model.yaml 里改 0.99 完全不生效，真正生效的是
        slo.yaml 的 constraints.minimum_quality_retention（scenario_3 是 0.98）。
        质量保持率属于业务约束，只能有一处配置；现在该字段已删除，写法会在加载期
        以「不支持的字段」报错，并指回 slo.yaml。
        """
        from autopilot.loader import load_model_spec

        p = tmp_path / "model.yaml"
        p.write_text(
            "name: x\n"
            "parameter_count: 7B\n"
            "num_layers: 32\n"
            "hidden_size: 4096\n"
            "num_attention_heads: 32\n"
            "num_kv_heads: 8\n"
            "supported_precisions: [bf16]\n"
            "max_model_len: 8192\n"
            "minimum_quality_retention: 0.99\n",
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError, match="minimum_quality_retention: 不支持的字段"):
            load_model_spec(p)

    def test_backends_yaml_default_args_is_rejected_loudly(self, tmp_path):
        """回归: backends.yaml 里的 default_args 曾被静默丢弃.

        BackendSpec 曾保留 default_args 字段（注释称「后端默认启动参数」），三个示例
        backends.yaml 与 docs 示例也都写着它：用户设置 disable-log-requests: true
        这类真实 flag 后，AutoPilot 既不生成启动命令、也不在产物里留痕、更不告警。
        配置项不能承诺一个永远不会被执行的行为；该字段已删除，写法会在加载期以
        「不支持的字段」报错。
        """
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n"
            "  vllm:\n"
            "    version: \">=0.6.0\"\n"
            "    supported_precisions: [bf16]\n"
            "    supported_kv_cache_dtypes: [auto]\n"
            "    tp_values: [1]\n"
            "    pp_values: [1]\n"
            "    default_args:\n"
            "      disable-log-requests: true\n",
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError, match="default_args: 不支持的字段"):
            load_backends(p)

    def test_model_yaml_unsupported_architecture_is_rejected(self, tmp_path):
        """回归: model.yaml 的 architecture 曾被静默忽略.

        ModelSpec.architecture 是自由字符串、无任何读取点：把它改成 moe 或
        encoder_decoder，plan 产物与 decoder_only 逐字节相同（零告警），因为
        KV cache 与权重估算全部按 decoder-only 公式硬编码。架构决定这两项估算
        是否成立，写了个自动化系统不认识的值必须报错，而不是给出一份看似正常的
        方案。现在只接受已建模的 decoder_only。
        """
        from autopilot.loader import load_model_spec

        p = tmp_path / "model.yaml"
        p.write_text(
            "name: x\n"
            "architecture: moe\n"
            "parameter_count: 7B\n"
            "num_layers: 32\n"
            "hidden_size: 4096\n"
            "num_attention_heads: 32\n"
            "num_kv_heads: 8\n"
            "supported_precisions: [bf16]\n"
            "max_model_len: 8192\n",
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError, match="不支持的架构: moe"):
            load_model_spec(p)

    def test_backends_yaml_unknown_feature_key_is_rejected(self, tmp_path):
        """回归: features 键拼写偏差会静默关闭对应能力.

        候选生成器用 features.get("prefix_cache", False) 判定能力，把键写成
        prefix_cach 既不报错也不告警，方案里直接少了前缀缓存（实测
        enable_prefix_cache 由 true 变 false，理由写成「当前后端未声明支持」）。
        因此 features 只允许候选生成器真正读取的键。
        """
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n"
            "  vllm:\n"
            "    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n"
            "    pp_values: [1]\n"
            "    features:\n"
            "      prefix_cach: true\n",
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError, match="不支持的 feature: \\['prefix_cach'\\]"):
            load_backends(p)

    def test_backends_yaml_unread_feature_key_is_rejected(self, tmp_path):
        """回归: cuda_graph 这类从未被读取的 feature 是空承诺.

        三个示例 backends.yaml 都写着 cuda_graph: true，但代码里没有任何读取点
        （估算无条件包含 CUDA graph 开销），写 false 也不会改变任何估算。
        这类键已从示例与文档中删除，写进 backends.yaml 会在加载期报错。
        """
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n"
            "  vllm:\n"
            "    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n"
            "    pp_values: [1]\n"
            "    features:\n"
            "      prefix_cache: true\n"
            "      cuda_graph: true\n",
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError, match="不支持的 feature: \\['cuda_graph'\\]"):
            load_backends(p)

    def test_docs_plan_backends_example_loads(self, tmp_path):
        """回归: docs/plan.md §7.1 的后端示例照抄进去会直接跑不起来.

        文档把这段 yaml 当作「能力配置驱动」的范例，但示例里写着
        speculative_decoding: false——features 只允许候选生成器真正读取的键，
        照抄示例会得到「不支持的 feature: ['speculative_decoding']」，一句规划
        都跑不出来。这里直接从文档抽出 backends 代码块喂给 load_backends，
        示例再漂移就会失败。
        """
        from autopilot.loader import load_backends

        doc = (Path(__file__).resolve().parent.parent / "docs" / "plan.md").read_text(
            encoding="utf-8"
        )
        examples = [
            block
            for block in re.findall(r"```yaml\n(.*?)```", doc, re.S)
            if block.lstrip().startswith("backends:")
        ]
        assert examples, "docs/plan.md 缺少 backends 示例"

        p = tmp_path / "backends.yaml"
        p.write_text(examples[0], encoding="utf-8")
        cfg = load_backends(p)
        assert set(cfg.backends) == {"vllm", "sglang"}
        for spec in cfg.backends.values():
            assert {"prefix_cache", "chunked_prefill"} <= set(spec.features)

    def test_many_field_errors_are_truncated(self, tmp_path):
        """回归: 一次报出十几条 pydantic 错误会淹没有效信息，最多列 3 条."""
        from autopilot.loader import load_model_spec

        p = tmp_path / "model.yaml"
        p.write_text("name: x\n", encoding="utf-8")
        with pytest.raises(InputLoadError) as excinfo:
            load_model_spec(p)
        msg = str(excinfo.value)
        assert "（共 7 处字段错误）" in msg
        assert msg.count("缺少必填字段") == 3

    def test_yaml_error_has_no_lineno_suffix(self, tmp_path):
        """对照: YAML 配置是单文档，路径后不应出现 ``:None`` 之类的行号片段."""
        from autopilot.loader import load_model_spec

        p = tmp_path / "model.yaml"
        p.write_text("name: x\n", encoding="utf-8")
        with pytest.raises(InputLoadError) as excinfo:
            load_model_spec(p)
        msg = str(excinfo.value)
        assert f"{p}:None" not in msg
        assert f"{p}: parameter_count" in msg

    def test_range_violation_is_localized_with_bound(self, tmp_path):
        """回归: 越界要译成中文并带上边界值（此前只有英文原文）.

        只报 ``Input should be less than or equal to 1`` 时，中文报错里夹着英文，
        且看不出「到底该压到多少以内」以外的上下文。
        """
        from autopilot.loader import load_telemetry

        p = tmp_path / "telemetry.jsonl"
        p.write_text(
            '{"timestamp": "2026-01-01T00:00:00Z", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 1.5, '
            '"kv_cache_utilization": 0.5}\n',
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError) as excinfo:
            load_telemetry(p)
        msg = str(excinfo.value)
        assert "gpu_utilization: 应小于等于 1.0" in msg
        assert "Input should be" not in msg

    def test_type_error_is_localized(self, tmp_path):
        """回归: 类型错误译成中文（此前是 int_parsing 的英文长句）."""
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text(
            '{"timestamp_ms": 1, "input_tokens": "abc", "output_tokens": 1}\n',
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError) as excinfo:
            load_traffic(p)
        msg = str(excinfo.value)
        assert "input_tokens: 应为整数（无法解析）" in msg
        assert "Input should be" not in msg

    def test_enum_error_is_localized(self, tmp_path):
        """回归: 枚举取值错误保留合法值清单，但把说明译成中文."""
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text(
            '{"timestamp_ms": 1, "input_tokens": 1, "output_tokens": 1, '
            '"priority": "urgent"}\n',
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError) as excinfo:
            load_traffic(p)
        msg = str(excinfo.value)
        assert "priority: 取值必须是 'interactive', 'batch' or 'background' 之一" in msg

    def test_custom_validator_message_has_no_value_error_prefix(self, tmp_path):
        """回归: 自定义校验器的中文原因不该被 pydantic 的 ``Value error, `` 包着."""
        from autopilot.loader import load_telemetry

        p = tmp_path / "telemetry.jsonl"
        p.write_text(
            '{"timestamp": "2026/01/01 00:00", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}\n',
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError) as excinfo:
            load_telemetry(p)
        msg = str(excinfo.value)
        assert "时间戳不是合法的 ISO 8601 时间" in msg
        assert "Value error" not in msg

    def test_backends_error_carries_path(self, tmp_path):
        """回归: 后端配置校验失败同样要有文件名与中文原因，不能裸抛 ValidationError."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n"
            "  vllm:\n"
            "    supported_precisions: bf16\n"
            "    supported_kv_cache_dtypes: [auto]\n"
            "    tp_values: [1]\n"
            "    pp_values: [1]\n",
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError) as excinfo:
            load_backends(p)
        msg = str(excinfo.value)
        assert f"{p}" in msg
        assert "Input should be" not in msg

    def test_unmapped_error_type_keeps_original_message(self):
        """对照: 未收录的错误类型保留 pydantic 原文，不会被吞成空串."""
        from autopilot.loader import _translate_error

        assert (
            _translate_error({"type": "some_new_type", "msg": "Input should be odd"})
            == "Input should be odd"
        )

    def test_ctx_view_tolerates_missing_placeholder(self):
        """对照: 模板里的占位符在 ctx 缺失时渲染为空串，不让报错路径自己崩掉."""
        from autopilot.loader import _CtxView

        assert _CtxView({"ge": 0})["lt"] == ""


class TestBooleanNotCoercedToNumbers:
    """回归: YAML/JSON 布尔值不得被宽松模式悄悄当成 0/1 数值.

    Python 中 ``bool`` 是 ``int`` 子类，Pydantic 宽松模式把 ``true`` 转成
    ``1``/``1.0``、``false`` 转成 ``0``/``0.0``。这会让 telemetry 的
    ``error_rate: true`` 变成 100% 错误率、``oom_count: true`` 变成 1 次 OOM、
    ``queue_depth: false`` 变成 0，直接污染阈值判断并触发/抑制 reconcile 动作；
    plan 的 ``replicas: true`` 被读成单副本。这些值在 schema 上非法，应在
    所有输入模型边界拒绝，而真正的布尔字段（enable_prefix_cache 等）不受影响。
    """

    def _telemetry_row(self, **kw):
        row = {
            "timestamp": "2026-06-20T10:00:00Z",
            "request_rate": 10.0,
            "queue_depth": 2,
            "p95_ttft_ms": 300.0,
            "p95_itl_ms": 20.0,
            "gpu_utilization": 0.5,
            "kv_cache_utilization": 0.5,
            "oom_count": 0,
            "error_rate": 0.001,
        }
        row.update(kw)
        return row

    @pytest.mark.parametrize(
        ("field", "bad", "good"),
        [
            ("request_rate", False, 0.0),
            ("queue_depth", True, 0),
            ("p95_ttft_ms", False, 0.0),
            ("p95_itl_ms", True, 1.0),
            ("gpu_utilization", True, 1.0),
            ("kv_cache_utilization", False, 0.0),
            ("oom_count", True, 0),
            ("error_rate", True, 1.0),
        ],
    )
    def test_telemetry_rejects_bool_and_accepts_number(
        self, tmp_path, field, bad, good
    ):
        p = tmp_path / "telemetry.jsonl"
        p.write_text(json.dumps(self._telemetry_row(**{field: bad})) + "\n")
        with pytest.raises(InputLoadError, match=rf"{field}.*不接受布尔值"):
            load_telemetry(p)
        # 对照: 同一字段的合法数值（含边界 0 与 1）仍正常加载
        p.write_text(json.dumps(self._telemetry_row(**{field: good})) + "\n")
        assert getattr(load_telemetry(p)[0], field) == good

    def test_plan_rejects_bool_for_count_fields(self, tmp_path):
        from autopilot.loader import load_deployment_plan

        base = (
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
        )
        for field, line in [
            ("replicas", "replicas: true\n"),
            ("tensor_parallel", "tensor_parallel: true\n"),
            ("max_num_seqs", "max_num_seqs: true\n"),
            ("max_num_batched_tokens", "max_num_batched_tokens: true\n"),
            ("gpu_pool_capacity", "gpu_pool_capacity: true\n"),
        ]:
            p = tmp_path / f"{field}.yaml"
            # 用 true 覆盖原字段行（同名键重复会先被重复键校验拦住，故重写整份）
            rewritten = "\n".join(
                line.rstrip("\n") if part.split(":")[0] == field else part
                for part in base.strip().splitlines()
            )
            if field not in base:
                rewritten += "\n" + line.rstrip("\n")
            p.write_text(rewritten + "\n")
            with pytest.raises(InputLoadError, match=rf"{field}.*不接受布尔值"):
                load_deployment_plan(p)
        # 对照: 真正的布尔开关仍正常接受
        p = tmp_path / "ok.yaml"
        p.write_text(base.replace("enable_prefix_cache: false", "enable_prefix_cache: true"))
        assert load_deployment_plan(p).enable_prefix_cache is True

    def test_slo_cluster_traffic_profile_reject_bool(self, tmp_path):
        from autopilot.loader import load_cluster, load_traffic
        from autopilot.models import RuntimeProfile, SloConstraints

        slo = tmp_path / "slo.yaml"
        slo.write_text(
            "objective:\n  primary: minimize_hourly_cost\n"
            "  secondary: maximize_goodput\nconstraints:\n  maximum_gpu_count: true\n"
        )
        with pytest.raises(InputLoadError, match="maximum_gpu_count.*不接受布尔值"):
            load_slo(slo)
        assert SloConstraints(maximum_gpu_count=4).maximum_gpu_count == 4

        cluster = tmp_path / "cluster.yaml"
        cluster.write_text(
            "gpu_pools:\n  - id: p\n    gpu_type: H800-80GB\n    count: true\n"
            "    memory_gb: 80\n    topology: nvlink\n    hourly_cost_per_gpu: 2\n"
        )
        with pytest.raises(InputLoadError, match="count.*不接受布尔值"):
            load_cluster(cluster)

        traffic = tmp_path / "traffic.jsonl"
        traffic.write_text(
            '{"timestamp_ms": 0, "input_tokens": true, "output_tokens": 1}\n'
        )
        with pytest.raises(InputLoadError, match="input_tokens.*不接受布尔值"):
            load_traffic(traffic)

        with pytest.raises(ValidationError, match="不接受布尔值"):
            RuntimeProfile(
                gpu_type="H800-80GB",
                backend="vllm",
                precision="bf16",
                tp=True,  # type: ignore[arg-type]
                maximum_prefill_tokens_per_second=1000,
                maximum_decode_tokens_per_second=100,
                base_ttft_ms=100,
                base_itl_ms=10,
                runtime_memory_overhead_gb=7,
                communication_penalty={"nvlink": 1.0, "pcie": 1.35},
            )

    def test_backend_list_bool_rejected_and_real_bool_feature_accepted(self, tmp_path):
        from autopilot.loader import load_backends

        base = (
            "backends:\n  vllm:\n    supported_precisions: [bf16]\n"
            "    supported_kv_cache_dtypes: [auto]\n"
            "    tp_values: [true]\n    pp_values: [1]\n"
            "    features:\n      prefix_cache: true\n"
        )
        p = tmp_path / "backends.yaml"
        p.write_text(base)
        with pytest.raises(InputLoadError, match=r"tp_values.*不接受布尔值"):
            load_backends(p)
        # 对照: 列表中的合法整数与真正的 bool feature 仍正常加载
        p.write_text(base.replace("tp_values: [true]", "tp_values: [1]"))
        cfg = load_backends(p)
        assert cfg.backends["vllm"].tp_values == [1]
        assert cfg.backends["vllm"].features == {"prefix_cache": True}

    def test_profile_communication_penalty_bool_rejected(self, tmp_path):
        from autopilot.loader import load_profiles

        base = (
            "profiles:\n  - gpu_type: H800-80GB\n    backend: vllm\n"
            "    precision: bf16\n    tp: 1\n"
            "    maximum_prefill_tokens_per_second: 1000\n"
            "    maximum_decode_tokens_per_second: 100\n"
            "    base_ttft_ms: 100\n    base_itl_ms: 10\n"
            "    runtime_memory_overhead_gb: 7\n"
            "    communication_penalty:\n      nvlink: true\n      pcie: 1.35\n"
        )
        p = tmp_path / "profiles.yaml"
        p.write_text(base)
        with pytest.raises(
            InputLoadError, match=r"communication_penalty.*不接受布尔值"
        ):
            load_profiles(p)
        # 对照: 合法浮点惩罚因子正常加载
        p.write_text(base.replace("nvlink: true", "nvlink: 1.0"))
        assert load_profiles(p).profiles[0].communication_penalty["nvlink"] == 1.0


class TestNaiveTimestamps:
    """无时区后缀的时间戳按 UTC 处理."""

    def test_naive_timestamp_in_telemetry(self, tmp_path):
        """回归: telemetry 无时区后缀时按 UTC 排序，不崩溃."""
        data = "\n".join(
            json.dumps(
                {
                    "timestamp": f"2026-06-20T10:00:0{i}",
                    "request_rate": 10.0,
                    "queue_depth": 2,
                    "p95_ttft_ms": 300.0,
                    "p95_itl_ms": 20.0,
                    "gpu_utilization": 0.5,
                    "kv_cache_utilization": 0.5,
                    "oom_count": 0,
                    "error_rate": 0.001,
                }
            )
            for i in range(5)
        )
        path = tmp_path / "t.jsonl"
        path.write_text(data + "\n", encoding="utf-8")
        recs = load_telemetry(path)
        assert len(recs) == 5
