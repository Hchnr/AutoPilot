"""CLI 入口测试（此前为 0% 覆盖）."""

from pathlib import Path

from click.testing import CliRunner

from autopilot import __version__
from autopilot.cli import main

EXAMPLES = Path(__file__).parent.parent / "examples" / "scenario_1_customer_service"


def _plan_args(output: str) -> list[str]:
    return [
        "plan",
        "--model",
        str(EXAMPLES / "model.yaml"),
        "--cluster",
        str(EXAMPLES / "cluster.yaml"),
        "--backends",
        str(EXAMPLES / "backends.yaml"),
        "--traffic",
        str(EXAMPLES / "traffic.jsonl"),
        "--profiles",
        str(EXAMPLES / "runtime_profiles.yaml"),
        "--slo",
        str(EXAMPLES / "slo.yaml"),
        "--output",
        output,
    ]


class TestCli:
    """CLI 命令测试集."""

    def test_version(self):
        result = CliRunner().invoke(main, ["--version"])
        assert result.exit_code == 0
        assert __version__ in result.output

    def test_help_lists_commands(self):
        result = CliRunner().invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "plan" in result.output
        assert "reconcile" in result.output

    def test_plan_writes_outputs(self, tmp_path):
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)))
        assert result.exit_code == 0, result.output
        assert (out / "deployment_plan.yaml").exists()
        assert "推荐方案" in result.output

    def test_plan_dry_run_writes_nothing(self, tmp_path):
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, _plan_args(str(out)) + ["--dry-run"])
        assert result.exit_code == 0, result.output
        assert not out.exists()
        assert "dry-run" in result.output

    def test_reconcile_runs(self, tmp_path):
        plan_out = tmp_path / "plan"
        CliRunner().invoke(main, _plan_args(str(plan_out)))
        recon_out = tmp_path / "recon"
        result = CliRunner().invoke(
            main,
            [
                "reconcile",
                "--plan",
                str(plan_out / "deployment_plan.yaml"),
                "--telemetry",
                str(EXAMPLES / "telemetry.jsonl"),
                "--output",
                str(recon_out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert (recon_out / "actions.json").exists()

    def test_verbose_flag_accepted(self, tmp_path):
        out = tmp_path / "plan"
        result = CliRunner().invoke(main, ["-vv"] + _plan_args(str(out)))
        assert result.exit_code == 0, result.output


class TestCliErrors:
    """CLI 输入错误处理."""

    def test_missing_required_option(self):
        result = CliRunner().invoke(main, ["plan"])
        assert result.exit_code != 0
        assert "Missing option" in result.output or "required" in result.output.lower()

    def test_nonexistent_input_file(self):
        result = CliRunner().invoke(
            main, ["plan", "--model", "/no/such/file.yaml"]
        )
        assert result.exit_code != 0
