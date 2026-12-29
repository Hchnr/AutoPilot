"""End-to-end integration tests."""

import json
from pathlib import Path

import pytest
import yaml

from autopilot.orchestrator import plan_workflow, reconcile_workflow

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"


@pytest.fixture
def output_dir(tmp_path):
    """Use pytest's temporary directory as output, without polluting the project directory."""
    return tmp_path


class TestEndToEndScenario1:
    """Scenario 1: high-prefix-reuse customer-service chat."""

    SCENARIO = EXAMPLES_DIR / "scenario_1_customer_service"

    def test_plan_generates_output(self, output_dir):
        """Verify: plan generates complete output."""
        output = output_dir / "scenario_1"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )
        # Verify files exist
        assert (output / "deployment_plan.yaml").exists()
        assert (output / "alternatives.json").exists()
        assert (output / "decision_report.md").exists()

        # Verify plan content
        with open(output / "deployment_plan.yaml") as f:
            plan = yaml.safe_load(f)
        assert plan["enable_prefix_cache"] is True  # high prefix reuse
        assert plan["tensor_parallel"] >= 2  # multiple GPUs required

        # Verify alternatives: background.md §4.3 requires "at least two alternatives"
        with open(output / "alternatives.json") as f:
            alts = json.load(f)
        assert len(alts) >= 2, "should offer at least two alternatives for comparison"

        # Verify the report contains key sections
        report = (output / "decision_report.md").read_text()
        for section in [
            "Workload",
            "Resource",
            "Recommended",
            "Score",
            "Memory",
            "Capacity",
            "Cost",
            "Rationale",
            "Alternative",
            "Confidence",
            "Assumption",
            "Verification",
        ]:
            assert section.lower() in report.lower(), f"report missing section: {section}"

    def test_zero_span_traffic_flags_assumed_rps(self, output_dir):
        """Regression: for traces with identical timestamps the RPS is an assumption; the report must disclose it instead of treating it as measured.

        When all records share the same instant (common for traces exported at
        second/window granularity), the observation span is 0 and avg_rps
        degenerates to "record count / 1 second". If the report directly says
        "Average RPS: 5.00", operators will size capacity against this
        fabricated throughput.
        """
        traffic = output_dir / "same_ts.jsonl"
        traffic.write_text(
            "\n".join(
                json.dumps(
                    {
                        "timestamp_ms": 1719100802000,
                        "input_tokens": 500,
                        "output_tokens": 50,
                    }
                )
                for _ in range(5)
            )
            + "\n",
            encoding="utf-8",
        )
        output = output_dir / "zero_span"
        result = plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(traffic),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )
        assert result.workload_summary["rps_span_unknown"] is True
        report = (output / "decision_report.md").read_text()
        assert "RPS basis is assumed, not measured" in report

    def test_degraded_profile_warnings_are_aggregated(self, output_dir, caplog):
        """Regression: with incomplete profile coverage, emit one aggregated warning instead of flooding per-combo.

        The example scenario's runtime_profiles.yaml covers only some
        (gpu, backend, precision, tp) combos; previously each missing combo
        printed one WARNING line, so the first run had a dozen lines saying the
        same thing and the user could not tell which profiles to backfill.
        """
        import logging

        with caplog.at_level(logging.WARNING):
            plan_workflow(
                model_path=str(self.SCENARIO / "model.yaml"),
                cluster_path=str(self.SCENARIO / "cluster.yaml"),
                backends_path=str(self.SCENARIO / "backends.yaml"),
                traffic_path=str(self.SCENARIO / "traffic.jsonl"),
                profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
                slo_path=str(self.SCENARIO / "slo.yaml"),
                output_dir=str(output_dir / "scenario_1"),
                write_output=False,
            )

        aggregated = [
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.WARNING
            and "insufficient profile coverage" in r.getMessage()
        ]
        assert len(aggregated) == 1, f"expected exactly one aggregated warning, got: {aggregated}"
        # The summary must guide profile backfill: state the gap size and examples
        assert "(gpu_type, backend, precision, tp) combos" in aggregated[0]
        assert "runtime_profiles.yaml" in aggregated[0]
        # Per-combo details must no longer appear as WARNING
        per_combo = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING
            and (
                "using conservative defaults: " in r.getMessage()
                or "degraded to cross-GPU scaling: " in r.getMessage()
            )
        ]
        assert per_combo == []

    def test_reconcile_detects_slo_violation(self, output_dir):
        """Verify: reconcile detects the SLO violation and suggests scale-up."""
        output = output_dir / "scenario_1"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )

        result = reconcile_workflow(
            plan_path=str(output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(output),
        )

        # Telemetry contains an SLO violation; actions should be produced
        assert len(result.actions) > 0
        assert (output / "actions.json").exists()
        assert (output / "decision_log.md").exists()

    def test_reconcile_output_files_match_documented_set(self, output_dir):
        """Verify: the actual output file set matches the README's "Reconcile output" list.

        The README previously listed only actions.json / decision_log.md,
        missing reconcile_state.json written at runtime; when users re-ran the
        same telemetry and suddenly saw "suppressed during cooldown", they
        assumed the results were unstable. This pins the facts "actions ->
        3 files", "no actions -> 2 files" to prevent docs and behavior
        drifting apart again.
        """
        plan_output = output_dir / "scenario_1" / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )

        # With actions: the cooldown state file is written alongside; metrics.txt is the Prometheus metrics export
        recon_output = output_dir / "scenario_1" / "reconcile_with_actions"
        result = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(recon_output),
        )
        assert len(result.actions) > 0
        assert {p.name for p in recon_output.iterdir()} == {
            "actions.json",
            "decision_log.md",
            "metrics.txt",
            "reconcile_state.json",
        }

        # No actions (empty telemetry): no cooldown state file is written
        empty_telemetry = output_dir / "empty.jsonl"
        empty_telemetry.write_text("", encoding="utf-8")
        noop_output = output_dir / "scenario_1" / "reconcile_no_actions"
        noop = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(empty_telemetry),
            output_dir=str(noop_output),
        )
        assert noop.actions == []
        assert {p.name for p in noop_output.iterdir()} == {
            "actions.json",
            "decision_log.md",
            "metrics.txt",
        }

    def test_reconcile_cooldown_across_cycles(self, output_dir):
        """Verify: cooldown works across cycles — running reconcile twice in a row, the second is blocked by cooldown."""
        plan_output = output_dir / "scenario_1" / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )

        recon_output = output_dir / "scenario_1" / "reconcile_cooldown"
        # First run: actions produced and state recorded
        first = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(recon_output),
        )
        assert len(first.actions) > 0
        assert (recon_output / "reconcile_state.json").exists()

        # Second run: same telemetry (current window unchanged), should be blocked by cooldown
        second = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(recon_output),
        )
        assert second.actions == []

    def test_reconcile_future_state_window_treated_as_corrupt(self, output_dir):
        """Verify: graceful degradation (not permanent cooldown) when the state file is tampered with into a "future window".

        last_action_window cannot be greater than the current window (window
        ordinals increase monotonically with time). If it were accepted
        wholesale, (current - last) would always be negative and cooldown would
        never end, making "retry in later cycles" a false promise.
        """
        plan_output = output_dir / "scenario_1" / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )

        recon_output = output_dir / "scenario_1" / "reconcile_future_window"
        state_path = recon_output / "reconcile_state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        # Preset a "future window" state (far beyond any real window ordinal)
        state_path.write_text(
            json.dumps({"last_action_window": 999_999_999}), encoding="utf-8"
        )

        result = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(recon_output),
        )
        # Future window is ignored: no longer blocked by cooldown, actions produced normally
        assert len(result.actions) > 0
        # Regression: discarding cooldown history means giving up anti-oscillation protection; it must be written to artifacts, not just a WARNING log
        assert result.analysis_summary["state_ignored_reason"] == "future_window"
        assert result.analysis_summary["state_last_action_window"] == 999_999_999
        log = (recon_output / "decision_log.md").read_text(encoding="utf-8")
        assert "Cooldown history discarded" in log

    def test_reconcile_discloses_unreadable_cooldown_state(self, output_dir):
        """Regression: when the state file exists but the window cannot be read, discarding cooldown history must be written to artifacts.

        Same rationale as future_window: leaving only a WARNING in the logs
        (hidden by default) makes the artifacts look like "no actions were ever
        taken", and operators would treat a repeated scale as the first
        adjustment.
        """
        plan_output = output_dir / "scenario_1" / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )

        recon_output = output_dir / "scenario_1" / "reconcile_corrupt_state"
        state_path = recon_output / "reconcile_state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        # The field was externally changed to a string: the window cannot be read, but the file still exists
        state_path.write_text(
            json.dumps({"last_action_window": "abc"}), encoding="utf-8"
        )

        result = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(recon_output),
        )
        assert len(result.actions) > 0
        assert result.analysis_summary["state_ignored_reason"] == "invalid_window"
        log = (recon_output / "decision_log.md").read_text(encoding="utf-8")
        assert "Cooldown history unreadable" in log
        assert "does NOT apply this cycle" in log

    def test_reconcile_uses_plan_slo_snapshot(self, output_dir):
        """Verify: reconcile reuses thresholds from the plan's slo_snapshot."""
        plan_output = output_dir / "scenario_1" / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )
        # The plan output should contain slo_snapshot
        with open(plan_output / "deployment_plan.yaml") as f:
            data = yaml.safe_load(f)
        assert "slo_snapshot" in data
        assert data["slo_snapshot"]["constraints"]["p95_ttft_ms"] == 800

    def test_reconcile_explicit_slo_overrides_snapshot(self, output_dir):
        """Verify: an explicit --slo takes precedence over the plan snapshot (the threshold priority the docs promise).

        README/closed-loop-control promise "explicit file > plan snapshot >
        defaults". An extremely loose explicit SLO (thresholds far above the
        telemetry) should suppress the scale-up that would trigger under the
        snapshot, proving the explicit file really overrides snapshot
        thresholds.
        """
        plan_output = output_dir / "scenario_1" / "plan_ovr"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )
        telemetry = str(self.SCENARIO / "telemetry.jsonl")

        # Under snapshot thresholds: telemetry has an SLO violation -> actions produced
        baseline = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=telemetry,
            output_dir=str(output_dir / "scenario_1" / "recon_snap"),
        )
        assert len(baseline.actions) > 0

        # Explicit extremely loose SLO: overrides snapshot -> no actions
        loose = output_dir / "scenario_1" / "loose_slo.yaml"
        loose.parent.mkdir(parents=True, exist_ok=True)
        loose.write_text(
            "objective: {primary: minimize_hourly_cost}\n"
            "constraints: {p95_ttft_ms: 100000, p95_itl_ms: 100000}\n"
        )
        overridden = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=telemetry,
            output_dir=str(output_dir / "scenario_1" / "recon_ovr"),
            slo_path=str(loose),
        )
        assert overridden.actions == []

    def test_reconcile_corrupt_snapshot_falls_back_gracefully(self, output_dir):
        """Verify: fall back to built-in defaults (instead of crashing) when the plan's slo_snapshot is corrupt.

        Regression: deployment_plan.yaml produced by external edits/older
        versions may carry an illegal snapshot; reconcile should log a warning
        and degrade to default thresholds, not fail with a traceback.
        """
        plan_output = output_dir / "scenario_1" / "plan_corrupt"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )
        # Inject an illegal snapshot (illegal objective.primary value)
        plan_file = plan_output / "deployment_plan.yaml"
        data = yaml.safe_load(plan_file.read_text())
        data["slo_snapshot"] = {
            "objective": {"primary": "NONSENSE"},
            "constraints": {"p95_ttft_ms": -5},
        }
        plan_file.write_text(yaml.safe_dump(data, allow_unicode=True))

        # Should not crash; after degrading to built-in defaults it can still produce results
        result = reconcile_workflow(
            plan_path=str(plan_file),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(output_dir / "scenario_1" / "recon_corrupt"),
        )
        assert result is not None
        # A corrupt snapshot is equivalent to no snapshot: the threshold source must be marked as default so the output layer can warn
        assert result.analysis_summary.get("slo_source") == "default"

    def test_reconcile_marks_snapshot_source(self, output_dir):
        """Control: when the plan snapshot is valid, the threshold source should be marked as snapshot (no default warning)."""
        plan_output = output_dir / "scenario_1" / "plan_src"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_output),
        )
        result = reconcile_workflow(
            plan_path=str(plan_output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(output_dir / "scenario_1" / "recon_src"),
        )
        assert result.analysis_summary.get("slo_source") == "snapshot"

    def test_dry_run_needs_no_output_dir(self):
        """Regression: dry-run writes nothing to disk, so it must not require an output directory.

        Previously ``--output`` was required: to merely preview the recommended
        plan you had to invent an output directory, contradicting the documented
        promise of "print the recommendation only, write no files", and made
        people think the path would be created. Under dry-run it is not needed
        at all now.
        """
        result = plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            write_output=False,
        )
        assert result.recommended.replicas >= 1

    def test_bursty_trace_reports_peak_concurrency(self, tmp_path):
        """Regression: bursty traces must judge latency/SLO by peak concurrency, not only average concurrency.

        Previously the estimate only used the average concurrency's TTFT: a
        trace averaging 8 concurrent with a peak of 66 would be recommended
        TP=4 x 2 replicas, the report computed 174ms on average concurrency and
        judged "within SLO", while at peak each replica held 33 > batch cap 16,
        needing 3 batches with an intra-batch load factor of 1.6 — about 835ms
        in reality, breaching the 800ms SLO. Capacity headroom was always
        computed from peak_rps; latency must be sourced the same way.
        """
        base_ms = 1_780_000_000_000
        rows = [
            {
                "timestamp_ms": base_ms + i * 250,
                "input_tokens": 1000,
                "output_tokens": 190,
                "priority": "interactive",
            }
            for i in range(400)
        ]
        # Stretch the span to ~15 minutes: the same request volume spread out in average rate, with the peak still concentrated in the first 100 seconds
        rows.append(
            {
                "timestamp_ms": base_ms + 900_000,
                "input_tokens": 1000,
                "output_tokens": 190,
                "priority": "interactive",
            }
        )
        traffic_path = tmp_path / "burst_traffic.jsonl"
        traffic_path.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

        result = plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(traffic_path),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            write_output=False,
        )

        summary = result.workload_summary
        assert summary["peak_concurrency"] > summary["estimated_concurrency"] * 2
        # The recommended plan's per-replica concurrency at peak must fit into one batch: if not, more batches are queued at peak —
        # exactly why the pre-fix report claimed ~835ms as 174ms
        plan = result.recommended
        assert summary["peak_concurrency"] / plan.replicas <= plan.max_num_seqs
        assert plan.estimated_p95_ttft_ms <= 800.0

    def test_write_output_without_output_dir_raises(self):
        """Control: when artifacts must be written without an output directory, raise a clear error instead of TypeError."""
        with pytest.raises(ValueError, match="output_dir is required"):
            plan_workflow(
                model_path=str(self.SCENARIO / "model.yaml"),
                cluster_path=str(self.SCENARIO / "cluster.yaml"),
                backends_path=str(self.SCENARIO / "backends.yaml"),
                traffic_path=str(self.SCENARIO / "traffic.jsonl"),
                profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
                slo_path=str(self.SCENARIO / "slo.yaml"),
                write_output=True,
            )


class TestEndToEndScenario2:
    """Scenario 2: long text generation."""

    SCENARIO = EXAMPLES_DIR / "scenario_2_long_generation"

    def test_plan_disables_prefix_cache(self, output_dir):
        """Verify: prefix cache is disabled with low prefix reuse."""
        output = output_dir / "scenario_2"
        result = plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )
        assert result.recommended.enable_prefix_cache is False

    def test_reconcile_stable(self, output_dir):
        """Verify: no actions are produced during stable operation."""
        output = output_dir / "scenario_2"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )
        result = reconcile_workflow(
            plan_path=str(output / "deployment_plan.yaml"),
            telemetry_path=str(self.SCENARIO / "telemetry.jsonl"),
            output_dir=str(output),
        )
        assert len(result.actions) == 0


class TestEndToEndScenario3:
    """Scenario 3: cost-sensitive mixed traffic."""

    SCENARIO = EXAMPLES_DIR / "scenario_3_mixed_traffic"

    def test_plan_cost_sensitive(self, output_dir):
        """Verify: the cost-sensitive scenario produces a plan."""
        output = output_dir / "scenario_3"
        result = plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(output),
        )
        # There should be alternatives to compare (at least two, see background.md §4.3)
        assert len(result.alternatives) >= 2
        # The cost estimate should have a value
        assert result.recommended.estimated_hourly_cost > 0


class TestGoldenOutputs:
    """The committed outputs/ golden samples must match what the current code generates.

    Regression: the outputs/ directory is committed to the repo, but no
    automated check previously guaranteed it stayed in sync with the code —
    code changes (scoring/memory/decision logic) could silently drift the
    goldens while CI stayed green. This regenerates the 3 scenarios into a
    temp directory and compares file-by-file against the committed snapshot.
    The reconcile phase reads/writes reconcile_state.json for cross-cycle
    cooldown, so the file is not pre-seeded before generation (a fresh
    directory satisfies this naturally), matching the manual diff workflow.
    """

    SCENARIOS = {
        "scenario_1": "scenario_1_customer_service",
        "scenario_2": "scenario_2_long_generation",
        "scenario_3": "scenario_3_mixed_traffic",
    }

    @pytest.mark.parametrize("out_name", list(SCENARIOS))
    def test_committed_outputs_match_fresh_generation(self, out_name, tmp_path):
        import filecmp

        scenario = EXAMPLES_DIR / self.SCENARIOS[out_name]
        golden = Path(__file__).parent.parent / "outputs" / out_name

        gen = tmp_path / out_name
        plan_workflow(
            model_path=str(scenario / "model.yaml"),
            cluster_path=str(scenario / "cluster.yaml"),
            backends_path=str(scenario / "backends.yaml"),
            traffic_path=str(scenario / "traffic.jsonl"),
            profiles_path=str(scenario / "runtime_profiles.yaml"),
            slo_path=str(scenario / "slo.yaml"),
            output_dir=str(gen / "plan"),
        )
        reconcile_workflow(
            plan_path=str(gen / "plan" / "deployment_plan.yaml"),
            telemetry_path=str(scenario / "telemetry.jsonl"),
            output_dir=str(gen / "reconcile"),
        )

        # Local state and macOS metadata are outside the committed snapshot.
        ignored_names = {".DS_Store", "reconcile_state.json"}
        golden_files = {
            path.relative_to(golden)
            for path in golden.rglob("*")
            if path.is_file() and path.name not in ignored_names
        }
        generated_files = {
            path.relative_to(gen)
            for path in gen.rglob("*")
            if path.is_file() and path.name not in ignored_names
        }
        assert golden_files, f"{out_name} has no committed golden files"
        assert generated_files == golden_files, (
            f"{out_name} artifact set differs: "
            f"missing generated files {sorted(golden_files - generated_files)}; "
            f"missing golden files {sorted(generated_files - golden_files)}"
        )
        for rel in sorted(golden_files):
            assert filecmp.cmp(golden / rel, gen / rel, shallow=False), (
                f"{out_name}/{rel} differs from the committed snapshot (golden drift)"
            )


class TestDuplicateTelemetryWindows:
    """Duplicate telemetry rows in the same window: keep only the latest and disclose it faithfully."""

    SCENARIO = EXAMPLES_DIR / "scenario_1_customer_service"

    def test_duplicate_rows_merged_and_disclosed(self, tmp_path):
        """Regression: 3 rows in one window count as 1 window, and the output must disclose the merged count.

        Previously rows were counted individually: one observation was enough
        to reach "3 consecutive windows" and produce a wrong adjustment
        suggestion, with logs claiming "violated for 3 consecutive windows".
        """
        plan_out = tmp_path / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_out),
        )

        record = {
            "request_rate": 10.0,
            "queue_depth": 0,
            "p95_ttft_ms": 900,
            "p95_itl_ms": 20,
            "gpu_utilization": 0.5,
            "kv_cache_utilization": 0.5,
            "oom_count": 0,
            "error_rate": 0.0,
        }
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "".join(
                json.dumps({"timestamp": stamp, **record}) + "\n"
                for stamp in [
                    "2026-06-20T10:00:00Z",
                    "2026-06-20T10:01:00Z",
                    "2026-06-20T10:02:00Z",
                ]
            ),
            encoding="utf-8",
        )

        recon_out = tmp_path / "recon"
        result = reconcile_workflow(
            plan_path=str(plan_out / "deployment_plan.yaml"),
            telemetry_path=str(telemetry),
            output_dir=str(recon_out),
        )
        assert result.actions == []
        assert result.analysis_summary["duplicate_windows_merged"] == 2
        log = (recon_out / "decision_log.md").read_text(encoding="utf-8")
        assert "Duplicate telemetry merged" in log


class TestErrorRateAlongsideAction:
    """Elevated error rate coexisting with actions: actions must not mask unresolved failure signals."""

    SCENARIO = EXAMPLES_DIR / "scenario_1_customer_service"

    def test_flagged_even_when_action_produced(self, tmp_path):
        """Regression: the old implementation flagged error_rate_elevated only when "no actions".

        3 consecutive windows of TTFT violation produce a concurrency
        reduction suggestion; 37% of requests failing in the same telemetry
        would therefore never appear in decision_log.md or the terminal
        summary (only one raw number line).
        """
        plan_out = tmp_path / "plan"
        plan_workflow(
            model_path=str(self.SCENARIO / "model.yaml"),
            cluster_path=str(self.SCENARIO / "cluster.yaml"),
            backends_path=str(self.SCENARIO / "backends.yaml"),
            traffic_path=str(self.SCENARIO / "traffic.jsonl"),
            profiles_path=str(self.SCENARIO / "runtime_profiles.yaml"),
            slo_path=str(self.SCENARIO / "slo.yaml"),
            output_dir=str(plan_out),
        )
        record = {
            "request_rate": 12.0,
            "queue_depth": 3,
            "p95_ttft_ms": 1500,
            "p95_itl_ms": 20,
            "gpu_utilization": 0.8,
            "kv_cache_utilization": 0.5,
            "oom_count": 0,
            "error_rate": 0.37,
        }
        telemetry = tmp_path / "telemetry.jsonl"
        telemetry.write_text(
            "".join(
                json.dumps({"timestamp": stamp, **record}) + "\n"
                for stamp in [
                    "2026-06-20T13:00:00Z",
                    "2026-06-20T13:05:00Z",
                    "2026-06-20T13:10:00Z",
                ]
            ),
            encoding="utf-8",
        )

        recon_out = tmp_path / "recon"
        result = reconcile_workflow(
            plan_path=str(plan_out / "deployment_plan.yaml"),
            telemetry_path=str(telemetry),
            output_dir=str(recon_out),
        )
        assert result.actions, "3 consecutive windows of TTFT violation should produce actions"
        assert result.analysis_summary["error_rate_elevated"] is True
        log = (recon_out / "decision_log.md").read_text(encoding="utf-8")
        assert "## Unresolved Signals" in log
        assert "Elevated error rate (37%)." in log


class TestMemoryDetailsReportsPP:
    """Verify: per-GPU weight memory in the report accounts for PP (must not overestimate as pp=1 when pp>1)."""

    def test_weight_per_gpu_accounts_for_pp(self, tmp_path):
        import yaml

        from autopilot.estimator.memory import MemoryEstimator
        from autopilot.loader import load_model_spec

        scenario = EXAMPLES_DIR / "scenario_1_customer_service"
        # Shrink per-GPU memory (16GB, H800 only) to force the recommendation to pick pp=2
        cluster = yaml.safe_load((scenario / "cluster.yaml").read_text())
        cluster["gpu_pools"] = [
            p for p in cluster["gpu_pools"] if "H800" in p["gpu_type"]
        ]
        for p in cluster["gpu_pools"]:
            p["memory_gb"] = 16.0
            p["count"] = 16
        cluster_path = tmp_path / "cluster.yaml"
        cluster_path.write_text(yaml.safe_dump(cluster))

        result = plan_workflow(
            model_path=str(scenario / "model.yaml"),
            cluster_path=str(cluster_path),
            backends_path=str(scenario / "backends.yaml"),
            traffic_path=str(scenario / "traffic.jsonl"),
            profiles_path=str(scenario / "runtime_profiles.yaml"),
            slo_path=str(scenario / "slo.yaml"),
            output_dir=str(tmp_path / "out"),
        )
        rec = result.recommended
        assert rec.pipeline_parallel == 2  # pp=2 should be chosen under this config

        estimator = MemoryEstimator(load_model_spec(scenario / "model.yaml"))
        expected = estimator.model_weight_memory(
            precision=rec.precision,
            tp=rec.tensor_parallel,
            pp=rec.pipeline_parallel,
        )
        reported = result.memory_details["model_weight_per_gpu_gb"]
        assert abs(reported - expected) < 1e-6


class TestOutputSchema:
    """Output artifact schema validation (docs/plan.md §10.5).

    The golden samples are committed; their schema must match what the
    background docs promise: required fields of deployment_plan.yaml, the
    tradeoff/scoring info in alternatives.json, and the required fields of
    actions.json.
    """

    GOLDEN = Path(__file__).parent.parent / "outputs" / "scenario_1"

    def test_deployment_plan_schema(self):
        """Verify deployment_plan.yaml contains at least the fields required by background.md."""
        plan = yaml.safe_load((self.GOLDEN / "plan" / "deployment_plan.yaml").read_text())
        for field in [
            "gpu_pool",
            "replicas",
            "tensor_parallel",
            "pipeline_parallel",
            "precision",
            "kv_cache_dtype",
            "max_num_seqs",
            "enable_prefix_cache",
        ]:
            assert field in plan, f"missing required field: {field}"

    def test_alternatives_has_tradeoff(self):
        """Verify alternatives include tradeoff/scoring info and there are at least two."""
        alts = json.loads((self.GOLDEN / "plan" / "alternatives.json").read_text())
        assert len(alts) >= 2
        for alt in alts:
            assert "tradeoff" in alt or "score" in alt

    def test_reconcile_action_schema(self):
        """Verify each entry in actions.json contains the required fields."""
        actions = json.loads(
            (self.GOLDEN / "reconcile" / "actions.json").read_text()
        )
        for action in actions:
            assert "action" in action
            assert "reason" in action
            assert "confidence" in action
            if action.get("requires_restart"):
                assert "risk_level" in action
