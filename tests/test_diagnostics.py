"""Tests for the diagnostic text of candidate elimination statistics."""

from autopilot.planner.diagnostics import CandidateDiagnostics


class TestCandidateDiagnostics:
    """Elimination distribution text in the no-solution error."""

    def test_empty_when_nothing_recorded(self):
        """Should not emit an empty placeholder when nothing was recorded (avoids a dangling ":" at the end of the error)."""
        assert CandidateDiagnostics().describe() == ""

    def test_every_reason_rendered(self):
        """Every elimination reason must appear in the text, with concrete counts."""
        d = CandidateDiagnostics(
            considered=10,
            skipped_tp_indivisible=1,
            skipped_layers_indivisible=2,
            skipped_pool_capacity=3,
            skipped_quality=4,
            skipped_memory=5,
            skipped_budget=6,
            rejected_ttft=7,
            rejected_itl=8,
            rejected_capacity=9,
        )
        text = d.describe()
        for part in [
            "evaluated 10 combinations in total",
            "1 where TP does not divide num_kv_heads",
            "2 where PP does not divide num_layers",
            "3 with TP×PP exceeding the pool's available GPUs",
            "4 with quality retention below the floor",
            "5 that did not fit in memory (lowering max_num_seqs was attempted)",
            "6 where even 1 replica exceeds maximum_gpu_count",
            "7 with TTFT over the SLO",
            "8 with ITL over the SLO",
            "9 with capacity headroom below the floor",
        ]:
            assert part in text

    def test_zero_counts_are_omitted(self):
        """Zero-count reasons must not appear, avoiding noise like "0 with TTFT over the SLO"."""
        text = CandidateDiagnostics(considered=3, rejected_ttft=2).describe()
        assert text == "evaluated 3 combinations in total; 2 with TTFT over the SLO"
