"""Robustness tests for the loader."""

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
    """YAML loading fault tolerance."""

    def test_empty_file_raises(self, tmp_path):
        p = tmp_path / "empty.yaml"
        p.write_text("", encoding="utf-8")
        with pytest.raises(InputLoadError, match="is empty"):
            load_yaml(p)

    def test_null_file_raises(self, tmp_path):
        p = tmp_path / "null.yaml"
        p.write_text("null\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="is empty"):
            load_yaml(p)

    def test_non_mapping_raises(self, tmp_path):
        p = tmp_path / "list.yaml"
        p.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="mapping"):
            load_yaml(p)

    def test_yaml_set_root_rejected_as_non_mapping(self, tmp_path):
        """Regression: a ``!!set`` root node is also a MappingNode, passes the compose
        stage check, but safe_load constructs a set. Previously ending with assert
        leaked a bare AssertionError instead of an InputLoadError with the file path."""
        p = tmp_path / "set.yaml"
        p.write_text("!!set\n? a\n? b\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="top level must be a mapping") as exc_info:
            load_yaml(p)
        assert str(p) in str(exc_info.value)
        assert "set" in str(exc_info.value)

    def test_bad_syntax_reports_path(self, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("a: [1, 2\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="failed to parse YAML"):
            load_yaml(p)

    def test_unsupported_yaml_tag_raises_input_load_error(self, tmp_path):
        """Regression: unknown/custom tags raise ConstructorError during the safe_load
        construction stage. Previously only the compose stage was wrapped, leaking a
        bare traceback; it must become an InputLoadError carrying the path."""
        p = tmp_path / "custom_tag.yaml"
        p.write_text("a: !custom value\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="failed to parse YAML") as exc_info:
            load_yaml(p)
        assert str(p) in str(exc_info.value)

    def test_invalid_yaml_timestamp_value_reports_path(self, tmp_path):
        """Regression: an invalid date scalar raises ValueError during the safe_load
        construction stage, not YAMLError.

        Previously only yaml.YAMLError was caught, so the CLI finally printed just
        "month must be in 1..12" — neither "failed to parse YAML" nor the file path —
        leaving users unable to tell which config file contains the bad date.
        """
        p = tmp_path / "bad_date.yaml"
        p.write_text("max_model_len: 2024-13-45\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="failed to parse YAML") as exc_info:
            load_yaml(p)
        assert str(p) in str(exc_info.value)

    def test_invalid_yaml_timestamp_key_reports_path(self, tmp_path):
        """Regression: constructing an invalid date key during duplicate-key detection also raises ValueError and must become an InputLoadError."""
        p = tmp_path / "bad_date_key.yaml"
        p.write_text("2024-02-30: value\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="failed to parse YAML") as exc_info:
            load_yaml(p)
        assert str(p) in str(exc_info.value)

    def test_invalid_explicit_int_scalar_reports_path(self, tmp_path):
        """Regression: an explicit invalid !!int value raises ValueError during construction and must become an InputLoadError."""
        p = tmp_path / "bad_int.yaml"
        p.write_text("a: !!int abc\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="failed to parse YAML") as exc_info:
            load_yaml(p)
        assert str(p) in str(exc_info.value)

    def test_valid_yaml_timestamp_still_loads(self, tmp_path):
        """Control: valid date scalars must not be wrongly rejected by the wrapping above."""
        p = tmp_path / "good_date.yaml"
        p.write_text("release_date: 2024-02-29\n", encoding="utf-8")
        assert load_yaml(p)["release_date"].isoformat() == "2024-02-29"

    def test_self_referential_yaml_alias_does_not_crash(self, tmp_path):
        """Regression: a self-referencing alias (``a: &x [*x]``) is valid YAML, but compose
        resolves the alias into the same Node object, so the duplicate-key traversal
        previously recursed infinitely and raised RecursionError (the CLI only catches
        RuntimeError/ValueError, leaking a bare traceback)."""
        p = tmp_path / "recursive_alias.yaml"
        p.write_text("a: &x [*x]\n", encoding="utf-8")
        data = load_yaml(p)
        assert data["a"][0] is data["a"]

    def test_duplicate_key_inside_anchored_mapping_still_detected(self, tmp_path):
        """Control: with visited-set dedup added to the traversal, duplicate keys inside an anchored mapping must still be reported."""
        p = tmp_path / "anchor_dup.yaml"
        p.write_text(
            "defaults: &d\n  replicas: 1\n  replicas: 2\ncopy: *d\n",
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError, match="duplicate keys.*defaults.replicas"):
            load_yaml(p)

    def test_nested_alias_reuse_does_not_blow_up(self, tmp_path):
        """Regression: reusing aliases across layers made nodes traversed repeatedly
        (exponential blowup without a visited set); now each node is checked once.
        Under the old implementation this config would traverse 2^22 nodes and hang."""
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
        """Regression: when the YAML top level has non-string keys, ``Model(**data)`` raises
        "TypeError: keywords must be strings" before pydantic gets involved; the CLI
        only catches RuntimeError/ValueError and leaks a bare traceback. After switching
        to model_validate it must uniformly raise an InputLoadError carrying the path."""
        import autopilot.loader as loader_module

        loader_fn = getattr(loader_module, loader_fn_name)
        p = tmp_path / "config.yaml"
        text = Path(source).read_text(encoding="utf-8").rstrip("\n")
        p.write_text(f"{text}\n{non_str_line}", encoding="utf-8")
        with pytest.raises(InputLoadError, match="field validation failed") as exc_info:
            loader_fn(p)
        assert str(p) in str(exc_info.value)
        assert "keys must be strings" in str(exc_info.value)
        assert "1" in str(exc_info.value)


class TestLoadJsonl:
    """JSONL loading fault tolerance."""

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
        """Regression: a line that is valid JSON but not an object (dict) must produce a clear error, not a TypeError traceback."""
        p = tmp_path / "t.jsonl"
        p.write_text(line + "\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match=r"must be an object \(dict\)"):
            load_jsonl(p)

    def test_non_object_line_in_traffic_reports_clean_error(self, tmp_path):
        """Regression: when traffic contains a non-object line, load_traffic must raise InputLoadError rather than TypeError."""
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text('{"timestamp_ms": 1, "input_tokens": 1, "output_tokens": 1}\n42\n')
        with pytest.raises(InputLoadError):
            load_traffic(p)

    def test_non_object_line_in_telemetry_reports_clean_error(self, tmp_path):
        """Regression: when telemetry contains a non-object line, load_telemetry must raise InputLoadError."""
        from autopilot.loader import load_telemetry

        p = tmp_path / "telemetry.jsonl"
        p.write_text('"oops"\n')
        with pytest.raises(InputLoadError):
            load_telemetry(p)


class TestDirectoryInputRejected:
    """Regression: passing a directory as the input file must give a clear error,
    not a bare OSError traceback.

    ``click.Path(exists=True)`` lets directories pass validation; if the loader
    does not handle OSError, the user sees an ``IsADirectoryError`` traceback
    instead of a friendly Error message.
    """

    def test_load_jsonl_duplicate_key_rejected(self, tmp_path):
        """Regression: duplicate keys within a JSONL line must not silently last-win (same philosophy as YAML duplicate keys)."""
        p = tmp_path / "dup.jsonl"
        p.write_text(
            '{"timestamp": "2026-01-01T00:00:00Z", "output_tokens": 100, "output_tokens": 999}\n',
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError, match="duplicate key: output_tokens"):
            load_jsonl(p)

    def test_load_yaml_directory_raises_input_load_error(self, tmp_path):
        with pytest.raises(InputLoadError, match="cannot read file"):
            load_yaml(tmp_path)

    def test_load_jsonl_directory_raises_input_load_error(self, tmp_path):
        with pytest.raises(InputLoadError, match="cannot read file"):
            load_jsonl(tmp_path)

    def test_load_yaml_non_utf8_raises_input_load_error(self, tmp_path):
        """Regression: a non-UTF-8 file (GBK/binary garbage) must give a clear error.

        Previously the UnicodeDecodeError raised during reading is neither OSError
        nor YAMLError; uncaught, it leaked to the user as a bare traceback.
        """
        p = tmp_path / "gbk.yaml"
        p.write_bytes("约束: 中文".encode("gbk"))
        with pytest.raises(InputLoadError, match="not valid UTF-8"):
            load_yaml(p)

    def test_load_jsonl_non_utf8_raises_input_load_error(self, tmp_path):
        p = tmp_path / "gbk.jsonl"
        p.write_bytes('{"时间": 1}'.encode("gbk"))
        with pytest.raises(InputLoadError, match="not valid UTF-8"):
            load_jsonl(p)

    def test_load_jsonl_with_utf8_bom_tolerated(self, tmp_path):
        """Regression: JSONL with a UTF-8 BOM must load normally.

        Windows Notepad/Excel add a BOM to UTF-8 files by default; previously reading
        with utf-8 left the BOM on the first line, the first JSON line failed to parse
        with "Unexpected UTF-8 BOM", while the same file loaded fine as YAML — the same
        BOM behaved inconsistently across the two input types.
        """
        p = tmp_path / "bom.jsonl"
        content = '{"timestamp": "2026-01-01T00:00:00Z"}\n{"timestamp": "2026-01-01T00:05:00Z"}\n'
        p.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))
        assert load_jsonl(p) == [
            {"timestamp": "2026-01-01T00:00:00Z"},
            {"timestamp": "2026-01-01T00:05:00Z"},
        ]

    def test_load_yaml_duplicate_top_level_key_rejected(self, tmp_path):
        """Regression: YAML duplicate keys must not silently last-win.

        PyYAML safe_load silently keeps the last value for duplicate keys — when
        copy-pasting config blocks the first value is dropped without any notice,
        conflicting with the repo's "no silent fallback" philosophy.
        """
        p = tmp_path / "dup.yaml"
        p.write_text("gpu_pool: pool-a\ngpu_pool: pool-b\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="duplicate keys"):
            load_yaml(p)

    def test_load_yaml_distinct_key_types_not_misreported_as_duplicate(
        self, tmp_path
    ):
        """Regression: 1 and "1" are two distinct keys after safe_load and must not be
        falsely reported as duplicates.

        Dedup previously used ``str(key_node.value)``, folding different scalar types
        into the same text and rejecting them, while the error message even claimed
        "PyYAML will silently keep the last value" — in fact both values were kept.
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
        """Regression: keys written differently but equal after safe_load silently
        override each other; dedup must compare parsed values.

        Previously only raw text was compared, so true/True, null/~, 1/1.0 and
        false/0 all slipped through while safe_load silently kept the last value.
        """
        p = tmp_path / "semantic_dup.yaml"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(InputLoadError, match=f"duplicate keys.*{display}"):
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
        """Regression: duplicate keys in mappings nested inside sequence items must also be detected (gap fixed after round 599)."""
        p = tmp_path / "seq_dup.yaml"
        p.write_text("pool:\n  - name: A\n    name: B\n", encoding="utf-8")
        with pytest.raises(InputLoadError, match="duplicate keys"):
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
        """Regression: files saved by Windows Notepad as "Unicode" must hint at the
        specific encoding.

        Previously it only reported ``'utf-8' codec can't decode byte 0xff in
        position 0``; the user could not tell it was an encoding issue nor that
        the file should be re-saved as UTF-8.
        """
        p = tmp_path / "utf16.yaml"
        p.write_bytes('{"a": 1}\n'.encode("utf-16"))  # automatically includes a UTF-16LE BOM
        for loader in (load_yaml, load_jsonl):
            with pytest.raises(InputLoadError, match="UTF-16 encoded; please save it as UTF-8"):
                loader(p)

    def test_utf32_bom_error_names_the_encoding(self, tmp_path):
        p = tmp_path / "utf32.yaml"
        p.write_bytes('{"a": 1}\n'.encode("utf-32"))
        with pytest.raises(InputLoadError, match="UTF-32 encoded; please save it as UTF-8"):
            load_yaml(p)

    def test_cr_only_line_endings_supported(self, tmp_path):
        """Regression: old-style \\r line endings (Classic Mac) must still split into lines."""
        p = tmp_path / "cr.jsonl"
        p.write_bytes(b'{"a": 1}\r{"a": 2}\r')
        assert load_jsonl(p) == [{"a": 1}, {"a": 2}]

    def test_cli_plan_non_utf8_input_no_traceback(self, tmp_path):
        """End-to-end: a non-UTF-8 --model file must report a friendly error, not a traceback."""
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
        assert "not valid UTF-8" in result.output
        assert "Traceback" not in result.output

    def test_cli_plan_directory_input_no_traceback(self, tmp_path):
        """End-to-end: passing a directory as --model must make the CLI report a friendly error, not a traceback."""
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
        assert "cannot read file" in result.output
        assert "Traceback" not in result.output


class TestTelemetryOrdering:
    """Telemetry is sorted by time in ascending order after loading."""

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
        """Verify: records mixing timezone offsets are ordered by real instant, not by
        ISO string lexicographic order.

        Regression: early versions sorted by string, so '10:00+08:00' (=02:00Z) came
        after '03:00Z', reversing window indices and breaking consecutive-window
        detection and cooldown backfill.
        """
        p = tmp_path / "telem.jsonl"
        rows = [
            # real instant 03:00Z (later)
            '{"timestamp": "2026-06-20T03:00:00Z", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}',
            # real instant 02:00Z (earlier), but the string sorts higher
            '{"timestamp": "2026-06-20T10:00:00+08:00", "request_rate": 1, '
            '"p95_ttft_ms": 100, "p95_itl_ms": 10, "gpu_utilization": 0.5, '
            '"kv_cache_utilization": 0.5}',
        ]
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")
        telemetry = load_telemetry(p)
        # the first must be the genuinely earlier +08:00 record
        assert telemetry[0].timestamp.endswith("+08:00")
        assert telemetry[1].timestamp.endswith("Z")

    def test_invalid_timestamp_reports_error(self, tmp_path):
        """Verify: an invalid timestamp must give a clear error with file name and line number, not a bare ValueError."""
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
        assert "timestamp is not a valid ISO 8601 time" in msg

    def test_timestamp_error_points_to_offending_line(self, tmp_path):
        """Regression: when the bad timestamp is on line 2, the error must point at
        line 2, not just name the file.

        Previously a malformed timestamp only surfaced during the post-load sort
        stage with just the file path, making it impossible to locate the record
        among thousands of telemetry lines.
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
        """Validators take effect at the model boundary: manual construction (not via file path) must also reject bad timestamps."""
        with pytest.raises(ValidationError, match="timestamp is not a valid ISO 8601 time"):
            TelemetryRecord(
                timestamp="2026/01/01 00:00",
                request_rate=1,
                p95_ttft_ms=100,
                p95_itl_ms=10,
                gpu_utilization=0.5,
                kv_cache_utilization=0.5,
            )


class TestSloValidation:
    """SLO constraint boundary validation."""

    def test_zero_ttft_rejected(self, tmp_path):
        p = tmp_path / "slo.yaml"
        p.write_text(
            "objective:\n  primary: minimize_hourly_cost\n"
            "constraints:\n  p95_ttft_ms: 0\n",
            encoding="utf-8",
        )
        with pytest.raises(
            InputLoadError, match="constraints.p95_ttft_ms: should be greater than 0"
        ):
            load_slo(p)

    def test_capacity_headroom_of_one_rejected(self, tmp_path):
        """Regression: headroom=1.0 demands "target utilization 0", which is unsolvable
        for any trace with traffic.

        This value was previously accepted, so every candidate combination was judged
        "capacity headroom below the minimum" during scoring and the final output was
        just "no feasible deployment plan can be generated" — users would add cards or
        switch pools, when the real fix is this unreachable reserve ratio in the SLO.
        """
        p = tmp_path / "slo.yaml"
        p.write_text(
            "objective:\n  primary: minimize_hourly_cost\n"
            "constraints:\n  minimum_capacity_headroom: 1.0\n",
            encoding="utf-8",
        )
        with pytest.raises(
            InputLoadError,
            match=r"constraints.minimum_capacity_headroom: cannot be 1\.0 \(100% headroom\)",
        ):
            load_slo(p)

    def test_partial_slo_uses_same_defaults_as_reconcile_fallback(self, tmp_path):
        """Regression: a slo.yaml that only sets objective and "no SLO at all" must use
        the same set of default thresholds.

        Previously there were two sets: SloConstraints defaulted to 1000/50, while
        reconcile without an SLO fell back to 800/45 — yet the terminal and reports
        uniformly claimed "built-in default thresholds (TTFT 800ms / ITL 45ms)".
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
        """Extremely conservative but achievable headrooms like 0.99 must still load (only 1.0 is unreachable)."""
        p = tmp_path / "slo.yaml"
        p.write_text(
            "objective:\n  primary: minimize_hourly_cost\n"
            "constraints:\n  minimum_capacity_headroom: 0.99\n",
            encoding="utf-8",
        )
        assert load_slo(p).constraints.minimum_capacity_headroom == 0.99


class TestNonFiniteValuesRejected:
    """Regression: input boundaries must reject ±Inf/NaN to avoid silently poisoning
    downstream decisions.

    JSON allows ``Infinity`` and YAML allows ``.inf``/``.nan``, while interval
    bounds like ``ge``/``gt`` cannot stop ``+Inf`` (``inf >= 0`` is always true).
    A single ``p95_itl_ms=Infinity`` makes the analysis summary print ``avg=inf``
    and misreport the rising trend as ``decreasing``; SLO's ``p95_ttft_ms: .inf``
    makes the TTFT hard constraint always pass, silently disabling it.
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
            InputLoadError, match=r"p95_itl_ms: expected a finite number \(NaN/Inf not accepted\)"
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
            InputLoadError, match=r"request_rate: expected a finite number \(NaN/Inf not accepted\)"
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
            match=r"constraints.p95_ttft_ms: expected a finite number \(NaN/Inf not accepted\)",
        ):
            load_slo(p)

    def test_cluster_infinite_memory_rejected(self):
        """``memory_gb: .inf`` makes the VRAM feasibility check always pass; it must be rejected at load time."""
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

    def test_pool_pricing_model_default_is_on_demand(self):
        """Control: cluster.yaml files written before the pricing_model field
        existed must keep loading and behave exactly as before."""
        from autopilot.models import GpuPool

        pool = GpuPool(
            id="p",
            gpu_type="H800-80GB",
            count=1,
            memory_gb=80,
            topology="nvlink",
            hourly_cost_per_gpu=1.0,
        )
        assert pool.pricing_model == "on_demand"

    def test_pool_pricing_model_spot_accepted_and_unknown_rejected(self):
        """spot is a valid pricing tier; a typo like 'spott' must fail at load
        time, not surface later as a pool that silently behaves like on-demand."""
        from autopilot.models import GpuPool

        spot = GpuPool(
            id="p",
            gpu_type="H800-80GB",
            count=1,
            memory_gb=80,
            topology="nvlink",
            hourly_cost_per_gpu=1.0,
            pricing_model="spot",
        )
        assert spot.pricing_model == "spot"

        with pytest.raises(ValidationError):
            GpuPool(
                id="p",
                gpu_type="H800-80GB",
                count=1,
                memory_gb=80,
                topology="nvlink",
                hourly_cost_per_gpu=1.0,
                pricing_model="spott",
            )

    def test_profile_infinite_throughput_rejected(self):
        """``..._tokens_per_second: .inf`` makes capacity headroom compute to nan and bypass the hard constraint."""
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
    """GPU pool id uniqueness validation."""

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
        """Regression: duplicate pool ids make next() reverse lookups silently take only the first; must be rejected at load time."""
        with pytest.raises(ValidationError):
            self._cluster(["a", "a"])

    def test_empty_pools_rejected(self, tmp_path):
        """Regression: empty gpu_pools makes the candidate space empty, yielding only "no feasible deployment plan can be generated"."""
        from autopilot.loader import load_cluster
        from autopilot.models import ClusterSpec

        with pytest.raises(ValidationError, match="gpu_pools must not be empty"):
            ClusterSpec(gpu_pools=[])

        p = tmp_path / "cluster.yaml"
        p.write_text("gpu_pools: []\n")
        with pytest.raises(InputLoadError, match="gpu_pools must not be empty"):
            load_cluster(p)


class TestGpuPoolTopology:
    """GPU pool interconnect topology value validation."""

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
        """Regression: a typo silently falls back to the 1.2 communication penalty, distorting latency estimates; must be rejected at load time."""
        with pytest.raises(ValidationError):
            self._pool(bad)


class TestGpuPoolMemoryTypeConsistency:
    """A VRAM size embedded in the model name that contradicts memory_gb must be
    detectable.

    VRAM feasibility / max_num_seqs / memory headroom are computed from memory_gb,
    while throughput and latency profiles are looked up by gpu_type: when the two
    are not the same card, the "it fits" in the artifacts refers to another card.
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
            ("L40S-48GB", 80, True),  # copied the H800 pool, changing only the model name
            ("H800-80GB", 40, True),
            ("custom-accelerator", 80, False),  # no capacity in the name, cannot judge
        ],
    )
    def test_conflict_detection(self, gpu_type, memory_gb, conflict):
        pool = self._pool(gpu_type, memory_gb)
        assert pool.memory_gb_conflicts_with_type is conflict


class TestConfigUnknownFields:
    """Config models must forbid unknown fields (typos must not be silently ignored with defaults falling back)."""

    def test_gpu_pool_unknown_field_rejected(self):
        from autopilot.models import GpuPool

        with pytest.raises(ValidationError):
            GpuPool(
                id="a",
                gpu_type="H800-80GB",
                count=8,
                memory_g=80,  # typo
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
                            "feature": {"chunked_prefill": True},  # typo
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
                runtime_memory_overhead=7.0,  # typo (missing _gb)
            )

    def test_cluster_spec_unknown_field_rejected(self):
        """Regression: a top-level key typo in cluster.yaml (gpu_pool) is silently ignored
        as an empty pool list and produces an unrelated error; must be rejected at
        load time."""
        from autopilot.models import ClusterSpec

        with pytest.raises(ValidationError):
            ClusterSpec(
                gpu_pool=[  # typo (should be gpu_pools)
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
        """Regression: a top-level key typo in runtime_profiles.yaml (profile) is silently
        ignored as an empty list, degrading all lookups to conservative defaults; must
        be rejected at load time."""
        from autopilot.models import ProfilesConfig

        with pytest.raises(ValidationError):
            ProfilesConfig(
                profile=[  # typo (should be profiles)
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
    """Parameter-count string parsing and load-time validation."""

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
        """An invalid parameter count must error at load time, not be deferred to candidate generation."""
        with pytest.raises(ValidationError):
            self._make(parameter_count=bad)

    @pytest.mark.parametrize("bad", ["0B", "0", "0.0B"])
    def test_zero_param_count_rejected(self, bad):
        """Regression: a 0-parameter model does not physically exist; estimating with 0 makes every candidate VRAM look falsely roomy."""
        with pytest.raises(ValidationError):
            self._make(parameter_count=bad)

    @pytest.mark.parametrize(
        "bad", ["0.0000000001B", "0.0000000009", "0.0000000005b"]
    )
    def test_sub_one_param_count_rejected_after_truncation(self, bad):
        """Regression: a positive billion-scale parameter count truncated by int() to 0
        after multiplying by 1e9 could still bypass the >0 check.

        E.g. 0.0000000001B = 0.1 parameters: billion > 0 passes, but param_count
        rounds to 0, exactly the same as writing 0B explicitly (weight memory
        computed as 0, every candidate VRAM falsely roomy). Now the rounded
        integer parameter count must be at least 1; the exactly-1-parameter
        boundary still loads.
        """
        with pytest.raises(ValidationError):
            self._make(parameter_count=bad)

    def test_one_param_count_boundary_still_accepted(self):
        """Control: 0.000000001B converts to exactly 1 parameter and must not be rejected as "less than 1"."""
        spec = self._make(parameter_count="0.000000001B")
        assert spec.param_count == 1

    @pytest.mark.parametrize("bad", ["9" * 400, "1" + "0" * 300])
    def test_overflowing_param_count_rejected_at_load(self, bad):
        """Regression: extremely long digit strings passed the regex and loaded, only to
        hit OverflowError at plan time.

        ``"9"*400`` parses via float() to inf yet passes the ``billion <= 0`` check;
        ``"1" + "0"*300`` is finite itself but becomes inf when multiplied by 1e9.
        Both crashed with a bare ``OverflowError: cannot convert float infinity to
        integer`` when reading ``param_count`` instead of a parameter-count error at
        the loading boundary. Now both the parsed value and the billion-scaled result
        must be finite or be rejected at load time; the huge-but-valid 405B control
        still parses normally.
        """
        with pytest.raises(ValidationError):
            self._make(parameter_count=bad)

    def test_unknown_field_rejected(self):
        """Regression: a field name typo (num_layer) is silently ignored with the default falling back; must be rejected at load time."""
        with pytest.raises(ValidationError):
            self._make(num_layer=64)

    @pytest.mark.parametrize("bad", ["FP8", "bf-16", "fp8 ", "f16", ""])
    def test_unknown_precision_rejected(self, bad):
        """Regression: a model precision typo makes the "model precisions ∩ backend
        precisions" intersection empty, silently dropping all matching candidates
        (or leaving no plan at all); must be rejected at load time.
        """
        with pytest.raises(ValidationError):
            self._make(supported_precisions=[bad])

    def test_empty_supported_precisions_rejected_at_load(self):
        """Regression: an empty precision list used to pass loading silently and only at
        plan time report "no feasible plan".

        Model precisions ∩ backend precisions is always empty; the real cause is that
        model.yaml declared no usable precision, yet users were sent off debugging
        VRAM/SLO. Now it is rejected at load time, consistent with other non-empty
        list validations.
        """
        with pytest.raises(ValidationError, match="supported_precisions must not be empty"):
            self._make(supported_precisions=[])
        # control: a normal non-empty list still passes
        assert self._make(supported_precisions=["bf16"]).supported_precisions == ["bf16"]

    def test_duplicate_model_precisions_rejected(self):
        """Regression: a model declaring duplicate precisions makes the intersection traversal emit identical candidates repeatedly."""
        with pytest.raises(ValidationError, match="supported_precisions must not contain duplicates"):
            self._make(supported_precisions=["bf16", "bf16"])


class TestModelHeadDivisibility:
    """Load-time validation of the attention head / KV head divisibility constraint.

    Regression: when the head relation does not divide evenly, head_dim was silently
    rounded down, underestimating KV memory and the flash attention assumptions
    without any error. This verifies rejection at load time.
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
            self._make(hidden_size=5130)  # 5130 / 40 does not divide evenly

    def test_attention_heads_not_divisible_by_kv_heads_rejected(self):
        # 40 is not divisible by 7, but hidden_size is still divisible by 40
        with pytest.raises(ValidationError):
            self._make(num_kv_heads=7)


class TestBackendParallelismValidation:
    """Load-time validation of backend TP/PP values."""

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
        """TP=0 causes a modulo-by-zero in the candidate generator; must be rejected at load time."""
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
        """Regression: duplicate TP/PP values generate identical candidates that crowd out alternatives."""
        with pytest.raises(ValidationError, match="must not contain duplicates"):
            self._load(tp, pp)


class TestBackendPrecisions:
    """Backend supported_precisions value validation.

    Regression: the candidate generator takes "model precisions ∩ backend
    precisions"; a backend precision typo (e.g. ``FP8``) empties the intersection
    and silently drops all matching candidates, so unknown values must be rejected
    at the loading boundary.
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
        """Regression: duplicate precisions make the candidate generator emit duplicate candidates for the same precision."""
        with pytest.raises(ValidationError, match="must not contain duplicates"):
            self._load(["bf16", "bf16"])


class TestTrafficRecordBounds:
    """Traffic record numeric boundaries (system-boundary input validation)."""

    def test_negative_tokens_rejected(self, tmp_path):
        """Regression: negative token counts poison percentile/concurrency estimates; must be rejected at load time."""
        p = tmp_path / "traffic.jsonl"
        p.write_text('{"timestamp_ms": 1, "input_tokens": -1, "output_tokens": 5}\n')
        from autopilot.loader import load_traffic

        with pytest.raises(
            InputLoadError,
            match="input_tokens: should be greater than or equal to 0",
        ):
            load_traffic(p)

    def test_zero_tokens_accepted(self, tmp_path):
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text('{"timestamp_ms": 1, "input_tokens": 0, "output_tokens": 0}\n')
        assert len(load_traffic(p)) == 1

    @pytest.mark.parametrize("bad", ["interactiv", "Interactive", "urgent", ""])
    def test_unknown_priority_rejected(self, tmp_path, bad):
        """Regression: a priority typo silently loses the latency-sensitive count; must be rejected at load time."""
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text(
            '{"timestamp_ms": 1, "input_tokens": 1, "output_tokens": 1, '
            f'"priority": "{bad}"}}\n'
        )
        with pytest.raises(
            InputLoadError,
            match="priority: value must be one of 'interactive', 'batch' or 'background'",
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
        """Regression: a field name typo (prority) is silently ignored with the default
        interactive falling back, treating batch requests as latency-sensitive; must
        be rejected at load time."""
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text(
            '{"timestamp_ms": 1, "input_tokens": 1, "output_tokens": 1, '
            '"prority": "batch"}\n'
        )
        with pytest.raises(InputLoadError, match="prority: unsupported field"):
            load_traffic(p)


class TestTelemetryRecordFields:
    """Telemetry record field validation."""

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
        """Regression: a misspelled oom_count (omm_count) is silently ignored with 0
        falling back, quietly discarding real OOM signals; must be rejected at load
        time."""
        from autopilot.loader import load_telemetry

        p = tmp_path / "telemetry.jsonl"
        p.write_text(self._row(omm_count=99) + "\n")
        with pytest.raises(InputLoadError, match="omm_count: unsupported field"):
            load_telemetry(p)

    def test_known_fields_accepted(self, tmp_path):
        from autopilot.loader import load_telemetry

        p = tmp_path / "telemetry.jsonl"
        p.write_text(self._row(oom_count=3, error_rate=0.01) + "\n")
        assert load_telemetry(p)[0].oom_count == 3


class TestBackendKvCacheDtypes:
    """Backend KV cache dtype value validation."""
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
        """Regression: an unknown KV dtype silently falls back in VRAM estimation and skips the quality penalty; must be rejected at load time."""
        with pytest.raises(ValidationError):
            self._load(bad)

    def test_empty_rejected(self):
        with pytest.raises(ValidationError):
            self._load([])

    def test_duplicate_kv_cache_dtypes_rejected(self):
        """Regression: duplicate KV dtypes generate duplicate candidates that crowd out alternatives."""
        with pytest.raises(ValidationError, match="must not contain duplicates"):
            self._load(["auto", "auto"])


class TestBackendsConfigStructure:
    """Malformed backends.yaml structure must give a clear ValueError, not a bare
    TypeError/AttributeError.

    Regression: ``BackendsConfig.from_dict`` previously assumed ``backends`` is a
    "name -> mapping" dict; encountering ``vllm:`` (null value) or ``backends:`` as
    a list or null crashed with a bare ``TypeError``/``AttributeError``; the CLI
    only catches ``ValueError``, so real usage printed a traceback instead of a
    friendly error. Additionally a top-level key typo (``backend``) was silently
    ignored as an empty backend set, producing an unrelated error.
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
        """Regression: misspelling backends as backend is silently ignored and yields an
        empty backend set, ultimately reporting cause-unrelated errors like "no
        feasible plan"; must be rejected at load time."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backend:\n  vllm:\n    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
        )
        with pytest.raises(ValueError, match="unknown top-level fields"):
            load_backends(p)

    def test_mixed_type_unknown_top_level_keys_rejected_cleanly(self, tmp_path):
        """Regression: when string and integer unknown keys coexist at the top level,
        sorted() raises TypeError ('<' not supported between str and int); uncaught
        by the CLI, it leaks a bare traceback."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n  vllm:\n    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
            "foo: 1\n2: 3\n"
        )
        with pytest.raises(ValueError, match="unknown top-level fields") as exc_info:
            load_backends(p)
        assert str(p) in str(exc_info.value)
        assert "2" in str(exc_info.value)

    def test_non_string_key_in_backend_spec_rejected_cleanly(self, tmp_path):
        """Regression: a ``1:`` key in YAML passes straight into ``BackendSpec(**spec)``;
        Python raises TypeError (keywords must be strings) and previously leaked a
        bare traceback."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n  vllm:\n    1: oops\n"
            "    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
        )
        with pytest.raises(ValueError, match="non-string field names") as exc_info:
            load_backends(p)
        assert str(p) in str(exc_info.value)
        assert "1" in str(exc_info.value)

    def test_string_keys_in_backend_spec_still_load(self, tmp_path):
        """Control: valid string keys (including nested features) must not be wrongly rejected by the validation above."""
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
        """Regression: an empty backend set can never produce a plan downstream; must give an explicit error at load time."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text("backends: {}\n")
        with pytest.raises(ValueError, match="at least one inference backend must be declared"):
            load_backends(p)

    def test_malformed_backends_via_cli_no_traceback(self, tmp_path):
        """Regression: in a real CLI invocation, malformed structure must report a clear error, not a traceback."""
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
        """Regression: structural errors previously raised a bare ValueError without the
        real --backends path in the message, and some text hardcoded "backends.yaml",
        inconsistent with the other loaders convention of carrying the path."""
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
        """Negative control: wrapping structural errors does not affect normal loading of a valid backends.yaml."""
        from autopilot.loader import load_backends

        p = tmp_path / "renamed_backends.yaml"
        p.write_text(
            "backends:\n  vllm:\n    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
        )
        backends = load_backends(p)
        assert list(backends.backends) == ["vllm"]

    def test_explicit_backend_name_conflicting_with_key_rejected(self, tmp_path):
        """Regression: when the explicit name in a spec differs from the mapping key it
        was silently overwritten with the mapping key — the backend name the user
        believed was in effect quietly stopped working; a clear error is required at
        load time."""
        from autopilot.loader import load_backends

        p = tmp_path / "backends.yaml"
        p.write_text(
            "backends:\n  vllm:\n    name: sglang\n    supported_precisions: [bf16]\n"
            "    tp_values: [1]\n    pp_values: [1]\n"
        )
        with pytest.raises(ValueError, match="inconsistent with the mapping key"):
            load_backends(p)

    def test_explicit_backend_name_matching_key_accepted(self, tmp_path):
        """An explicit name matching the mapping key is redundant writing and must not error."""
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
    """Runtime profile matching-key uniqueness validation."""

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
        """Regression: duplicate matching keys make lookups silently ignore the later profile; must be rejected at load time."""
        from autopilot.models.profile import ProfilesConfig

        with pytest.raises(ValidationError):
            ProfilesConfig(profiles=[self._profile(1000), self._profile(9999)])


class TestDeploymentPlanDtypes:
    """Deployment plan precision/KV dtype value validation (external input for reconcile)."""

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
        """Regression: a precision typo silently falls back to 2 bytes in VRAM estimation; must be rejected at load time."""
        with pytest.raises(ValidationError):
            self._plan(precision=bad)

    @pytest.mark.parametrize("ok", ["auto", "bf16", "fp8", "int8", "int4"])
    def test_known_kv_dtype_accepted(self, ok):
        assert self._plan(kv_cache_dtype=ok).kv_cache_dtype == ok

    @pytest.mark.parametrize("bad", ["f8", "int-4", "bfloat16", ""])
    def test_unknown_kv_dtype_rejected(self, bad):
        """Regression: a KV dtype typo (e.g. int-4) is treated as 2 bytes, leading to a
        wrong recommendation to switch to fp8 that actually doubles KV usage; must be
        rejected at load time."""
        with pytest.raises(ValidationError):
            self._plan(kv_cache_dtype=bad)

    def test_reconcile_load_rejects_typo_kv_dtype(self, tmp_path):
        """Regression: a KV dtype typo in the plan read by reconcile must give a clear error."""
        from autopilot.loader import load_deployment_plan

        p = tmp_path / "plan.yaml"
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: int-4\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
        )
        with pytest.raises(InputLoadError, match="unsupported KV cache dtype: int-4"):
            load_deployment_plan(p)

    def test_plan_without_pool_capacity_loads(self, tmp_path):
        """Verify: old plan files without gpu_pool_capacity load normally as None.

        The field was added later (the physical cap for reconcile scale-up); archived
        historical plans must not be rejected for missing it, in which case scale-up
        degrades to relying only on the SLO GPU budget.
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
        """Regression: a plan with max_num_batched_tokens < max_num_seqs must be rejected
        at load time.

        With that combination the per-batch token budget cannot hold a full batch of
        sequences, and vLLM/SGLang reject it at startup; previously it was read in
        silently and reconcile could even say "the current deployment is within
        acceptable parameters" while decision_log never printed max_num_batched_tokens
        — operators could not see that this plan could never start.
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
        # boundary: exactly equal is a valid config (a full batch exactly fills the per-batch budget)
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 64\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
        )
        assert load_deployment_plan(p).max_num_seqs == 64

    def test_plan_unknown_field_rejected(self):
        """Regression: DeploymentPlan was the only external input model without
        extra=forbid.

        reconcile reads an externally provided deployment_plan.yaml; field-name typos
        were previously silently ignored with defaults falling back (e.g.
        ``prefill_chunk`` -> prefill_chunk_size reverting to 2048), so operators
        believed they changed the config while defaults were actually in effect —
        inconsistent with the "reject unknown fields at load time" policy of all
        sibling models (SLO/cluster/profile/telemetry/backend).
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
                prefill_chunk=8192,  # typo (should be prefill_chunk_size)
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
        """Regression: NaN/Inf in the plan estimated values must be rejected at load time.

        reconcile compares these fields directly: estimated_capacity_headroom=.nan
        makes "> 0" always false, skipping the capacity-headroom-collapse projection
        during scale-down (a silence contradicting the minimum_capacity_headroom
        constraint); .inf distorts all cost/headroom conclusions and report numbers.
        Previously DeploymentPlan was the only input model not forbidding non-finite
        values, and .nan could be read in silently from YAML.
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
        """Regression: negative cost/latency, out-of-range headroom/confidence must be
        rejected at load time.

        These fields previously only forbade NaN/Inf and still accepted physically
        impossible values: ``estimated_hourly_cost: -500`` made the plan report print
        "$-500.00" and "monthly cost $-360000", and triggered the "cost unknown
        (unit price is 0)" branch with an explanation contradicting the negative cost;
        ``estimated_memory_headroom: 1.5`` made reconcile usage estimate
        ``1 - headroom`` negative (-50%), failing to detect that halving TP would OOM
        even when peak memory exceeded per-card capacity; ``confidence: 1.5`` made
        the CLI/report show "confidence 1.50 (exact)". Keep the same policy as
        TelemetryRecord [0,1] bounds for utilization/error rate.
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
        """Control: boundary values (0, 1) are all legal and must not be wrongly rejected.

        Missing fields in old plan files fall back to 0.0, an exact match confidence
        is 1.0, and headroom when capacity exactly breaks even is 0.0 — all valid
        inputs.
        """
        assert getattr(self._plan(**{field: ok}), field) == ok

    def test_reconcile_load_rejects_negative_cost_and_over_confident(self, tmp_path):
        """Regression: negative cost / out-of-range confidence in a plan file must error at load time."""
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
        # control: cost and confidence within legal range load normally
        p.write_text(
            base + "estimated_hourly_cost: 14.0\nconfidence: 1.0\n"
            "estimated_memory_headroom: 0.75\n"
        )
        plan = load_deployment_plan(p)
        assert plan.estimated_hourly_cost == 14.0
        assert plan.confidence == 1.0
        assert plan.estimated_memory_headroom == 0.75

    def test_reconcile_load_rejects_nan_headroom(self, tmp_path):
        """Regression: estimated_capacity_headroom: .nan in a plan file must error at load time."""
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
        # control: finite values also load normally
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: false\n"
            "estimated_capacity_headroom: 0.25\n"
        )
        assert load_deployment_plan(p).estimated_capacity_headroom == 0.25

    def test_reconcile_load_rejects_typo_prefill_chunk(self, tmp_path):
        """Regression: a misspelled prefill_chunk_size in a plan file must not silently fall back to the default 2048."""
        from autopilot.loader import load_deployment_plan

        p = tmp_path / "plan.yaml"
        p.write_text(
            "gpu_pool: p\ngpu_type: H800-80GB\nbackend: vllm\nreplicas: 2\n"
            "tensor_parallel: 1\npipeline_parallel: 1\nprecision: bf16\n"
            "kv_cache_dtype: auto\nmax_num_seqs: 64\nmax_num_batched_tokens: 8192\n"
            "enable_prefix_cache: false\nenable_chunked_prefill: true\n"
            "prefill_chunk: 8192\n"  # typo (should be prefill_chunk_size)
        )
        with pytest.raises(InputLoadError, match="prefill_chunk: unsupported field"):
            load_deployment_plan(p)

    def test_reconcile_load_accepts_slo_snapshot_extras(self, tmp_path):
        """Control: a plan file carrying the extra slo_snapshot key must still load normally (it is explicitly stripped)."""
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
        assert plan.prefill_chunk_size == 2048  # default value, unaffected


class TestP99E2EReservedField:
    """The p99_e2e_ms reserved field: loaded with the SLO and passed through to the
    snapshot, but not part of hard constraints.

    Regression context: the field is accepted but unused by the scorer; previously
    it was declared only in an inline comment in slo.py and undisclosed in
    README/docs (now declared in docs/key-considerations.md §6).
    This test locks in the "load passthrough + snapshot carries" behavior to prevent
    future silent changes.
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
    """Telemetry record numeric boundaries."""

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
        """Regression: out-of-range telemetry values poison threshold decisions; must be rejected at load time."""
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
        with pytest.raises(InputLoadError, match=f"{field}: should"):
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
        """Regression: the CLI receiving out-of-range telemetry must give a clear error, not a traceback."""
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
    """Regression: field-validation-failure errors must be locatable (file + JSONL line number) and must not embed pydantic raw text."""

    def test_telemetry_error_carries_path_and_lineno(self, tmp_path):
        """Regression: field validation failures must identify the file and which record.

        Previously ``ValidationError`` bubbled straight to the CLI with output like
        ``1 validation error for TelemetryRecord ... Field required
        [type=missing, input_value={...}] For further information visit
        https://errors.pydantic.dev/...``: no file name, no line number, impossible
        to locate within a thousand-line telemetry file, plus a pydantic docs link
        that is meaningless to operators.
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
        assert "missing required field" in msg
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
        """Regression: minimum_quality_retention in model.yaml used to be silently ignored.

        ModelSpec once kept a same-named field nobody read (its comment called itself
        a "reserved field") and all three example model.yaml files wrote it: changing
        0.99 in model.yaml had no effect at all; what actually took effect was
        slo.yaml constraints.minimum_quality_retention (0.98 in scenario_3). Quality
        retention is a business constraint and must have exactly one place to be
        configured; the field is now removed and writing it errors at load time as an
        "unsupported field", pointing back to slo.yaml.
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
        with pytest.raises(InputLoadError, match="minimum_quality_retention: unsupported field"):
            load_model_spec(p)

    def test_backends_yaml_default_args_is_rejected_loudly(self, tmp_path):
        """Regression: default_args in backends.yaml used to be silently dropped.

        BackendSpec once kept a default_args field (its comment called it "backend
        default launch arguments") and all three example backends.yaml files plus the
        docs examples wrote it: after a user set a real flag like
        disable-log-requests: true, AutoPilot neither generated a launch command,
        nor recorded it in artifacts, nor warned. A config option must not promise a
        behavior that never executes; the field is now removed and writing it errors
        at load time as an "unsupported field".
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
        with pytest.raises(InputLoadError, match="default_args: unsupported field"):
            load_backends(p)

    def test_model_yaml_unsupported_architecture_is_rejected(self, tmp_path):
        """Regression: architecture in model.yaml used to be silently ignored.

        ModelSpec.architecture was a free string with no read points: changing it to
        moe or encoder_decoder produced plan artifacts byte-identical to decoder_only
        (zero warnings), because KV cache and weight estimation were hardcoded to the
        decoder-only formulas. Architecture determines whether those two estimates
        hold, so writing a value the automation does not understand must error rather
        than produce a seemingly normal plan. Now only the modeled decoder_only is
        accepted.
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
        with pytest.raises(InputLoadError, match="unsupported architecture: moe"):
            load_model_spec(p)

    def test_backends_yaml_unknown_feature_key_is_rejected(self, tmp_path):
        """Regression: a features key typo silently disables the corresponding capability.

        The candidate generator decides capability via features.get("prefix_cache",
        False); writing the key as prefix_cach neither errors nor warns, and the plan
        simply loses prefix caching (in practice enable_prefix_cache went from true
        to false, with the reason stated as "the current backend does not declare
        support"). Therefore features may only contain keys the candidate generator
        actually reads.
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
        with pytest.raises(InputLoadError, match="unsupported feature: \\['prefix_cach'\\]"):
            load_backends(p)

    def test_backends_yaml_unread_feature_key_is_rejected(self, tmp_path):
        """Regression: a feature like cuda_graph that is never read is an empty promise.

        All three example backends.yaml files write cuda_graph: true, but the code has
        no read point (estimation unconditionally includes CUDA graph overhead), and
        writing false changes no estimate. Such keys have been removed from examples
        and docs; writing them into backends.yaml errors at load time.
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
        with pytest.raises(InputLoadError, match="unsupported feature: \\['cuda_graph'\\]"):
            load_backends(p)

    def test_docs_plan_backends_example_loads(self, tmp_path):
        """Regression: copying the backend example from docs/plan.md §7.1 verbatim would
        not run at all.

        The docs present that yaml block as a "capability-configuration-driven"
        example, but it writes speculative_decoding: false — features only allows
        keys the candidate generator actually reads, so copying the example yields
        "unsupported feature: ['speculative_decoding']" and not even one planning run.
        This test extracts the backends code block straight from the docs and feeds it
        to load_backends, so any future example drift fails here.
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
        assert examples, "docs/plan.md is missing the backends example"

        p = tmp_path / "backends.yaml"
        p.write_text(examples[0], encoding="utf-8")
        cfg = load_backends(p)
        assert set(cfg.backends) == {"vllm", "sglang"}
        for spec in cfg.backends.values():
            assert {"prefix_cache", "chunked_prefill"} <= set(spec.features)

    def test_many_field_errors_are_truncated(self, tmp_path):
        """Regression: dumping a dozen pydantic errors at once drowns the useful information; at most 3 are listed."""
        from autopilot.loader import load_model_spec

        p = tmp_path / "model.yaml"
        p.write_text("name: x\n", encoding="utf-8")
        with pytest.raises(InputLoadError) as excinfo:
            load_model_spec(p)
        msg = str(excinfo.value)
        assert "(7 field errors in total)" in msg
        assert msg.count("missing required field") == 3

    def test_yaml_error_has_no_lineno_suffix(self, tmp_path):
        """Control: a YAML config is a single document, so no ``:None``-style line fragment may appear after the path."""
        from autopilot.loader import load_model_spec

        p = tmp_path / "model.yaml"
        p.write_text("name: x\n", encoding="utf-8")
        with pytest.raises(InputLoadError) as excinfo:
            load_model_spec(p)
        msg = str(excinfo.value)
        assert f"{p}:None" not in msg
        assert f"{p}: parameter_count" in msg

    def test_range_violation_is_localized_with_bound(self, tmp_path):
        """Regression: out-of-range errors must be localized with the boundary value
        included (previously only the English original).

        Reporting only ``Input should be less than or equal to 1`` left English mixed
        into the message with no context beyond "how low it must be pushed".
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
        assert "gpu_utilization: should be less than or equal to 1.0" in msg
        assert "Input should be" not in msg

    def test_type_error_is_localized(self, tmp_path):
        """Regression: type errors are localized (previously the long English int_parsing sentence)."""
        from autopilot.loader import load_traffic

        p = tmp_path / "traffic.jsonl"
        p.write_text(
            '{"timestamp_ms": 1, "input_tokens": "abc", "output_tokens": 1}\n',
            encoding="utf-8",
        )
        with pytest.raises(InputLoadError) as excinfo:
            load_traffic(p)
        msg = str(excinfo.value)
        assert "input_tokens: expected an integer (unparseable)" in msg
        assert "Input should be" not in msg

    def test_enum_error_is_localized(self, tmp_path):
        """Regression: enum value errors keep the list of legal values, but the explanation is localized."""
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
        assert "priority: value must be one of 'interactive', 'batch' or 'background'" in msg

    def test_custom_validator_message_has_no_value_error_prefix(self, tmp_path):
        """Regression: the custom validator reason must not be wrapped in pydantic ``Value error, `` prefix."""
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
        assert "timestamp is not a valid ISO 8601 time" in msg
        assert "Value error" not in msg

    def test_backends_error_carries_path(self, tmp_path):
        """Regression: backend config validation failures must also carry the file name and a localized reason, not raise a bare ValidationError."""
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
        """Control: error types without a template keep pydantic original text and are not swallowed into an empty string."""
        from autopilot.loader import _translate_error

        assert (
            _translate_error({"type": "some_new_type", "msg": "Input should be odd"})
            == "Input should be odd"
        )

    def test_ctx_view_tolerates_missing_placeholder(self):
        """Control: template placeholders render as empty strings when ctx is missing, so the error path itself never crashes."""
        from autopilot.loader import _CtxView

        assert _CtxView({"ge": 0})["lt"] == ""


class TestBooleanNotCoercedToNumbers:
    """Regression: YAML/JSON booleans must not be silently coerced to 0/1 numbers by
    lax mode.

    In Python ``bool`` is an ``int`` subclass and Pydantic lax mode converts
    ``true`` to ``1``/``1.0`` and ``false`` to ``0``/``0.0``. That turns telemetry
    ``error_rate: true`` into a 100% error rate, ``oom_count: true`` into 1 OOM and
    ``queue_depth: false`` into 0, directly poisoning threshold decisions and
    triggering/suppressing reconcile actions; plan ``replicas: true`` is read as a
    single replica. These values are schema-illegal and must be rejected at every
    input model boundary, while genuine boolean fields (enable_prefix_cache etc.)
    are unaffected.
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
        with pytest.raises(InputLoadError, match=rf"{field}.*boolean values are not accepted"):
            load_telemetry(p)
        # control: legal numeric values for the same field (including boundary 0 and 1) still load normally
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
            # overwrite the field line with true (a duplicate same-named key would be caught first by duplicate-key validation, so rewrite the whole file)
            rewritten = "\n".join(
                line.rstrip("\n") if part.split(":")[0] == field else part
                for part in base.strip().splitlines()
            )
            if field not in base:
                rewritten += "\n" + line.rstrip("\n")
            p.write_text(rewritten + "\n")
            with pytest.raises(InputLoadError, match=rf"{field}.*boolean values are not accepted"):
                load_deployment_plan(p)
        # control: genuine boolean switches are still accepted normally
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
        with pytest.raises(InputLoadError, match="maximum_gpu_count.*boolean values are not accepted"):
            load_slo(slo)
        assert SloConstraints(maximum_gpu_count=4).maximum_gpu_count == 4

        cluster = tmp_path / "cluster.yaml"
        cluster.write_text(
            "gpu_pools:\n  - id: p\n    gpu_type: H800-80GB\n    count: true\n"
            "    memory_gb: 80\n    topology: nvlink\n    hourly_cost_per_gpu: 2\n"
        )
        with pytest.raises(InputLoadError, match="count.*boolean values are not accepted"):
            load_cluster(cluster)

        traffic = tmp_path / "traffic.jsonl"
        traffic.write_text(
            '{"timestamp_ms": 0, "input_tokens": true, "output_tokens": 1}\n'
        )
        with pytest.raises(InputLoadError, match="input_tokens.*boolean values are not accepted"):
            load_traffic(traffic)

        with pytest.raises(ValidationError, match="boolean values are not accepted"):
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
        with pytest.raises(InputLoadError, match=r"tp_values.*boolean values are not accepted"):
            load_backends(p)
        # control: legal integers in lists and genuine bool features still load normally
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
            InputLoadError, match=r"communication_penalty.*boolean values are not accepted"
        ):
            load_profiles(p)
        # control: a legal float communication penalty loads normally
        p.write_text(base.replace("nvlink: true", "nvlink: 1.0"))
        assert load_profiles(p).profiles[0].communication_penalty["nvlink"] == 1.0


class TestNaiveTimestamps:
    """Timestamps without a timezone suffix are treated as UTC."""

    def test_naive_timestamp_in_telemetry(self, tmp_path):
        """Regression: telemetry without a timezone suffix is sorted as UTC without crashing."""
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
