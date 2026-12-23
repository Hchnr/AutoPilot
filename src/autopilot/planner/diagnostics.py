"""Pruning statistics for candidate generation and scoring.

When no feasible plan exists, reporting only "please check the constraints" is
not actionable: insufficient memory, too few GPUs in a pool, quality retention
below the bar, and SLO violations each call for completely different remediation
(swap the pool / add GPUs / relax the quality or SLO constraints). This module
records how many candidates each stage eliminated, so the bottleneck
distribution can be reported when there is no solution.
"""

from dataclasses import dataclass


@dataclass
class CandidateDiagnostics:
    """Elimination counts per stage (each candidate is counted only for the first reason that hits)."""

    # Generation stage
    considered: int = 0
    skipped_tp_indivisible: int = 0
    skipped_layers_indivisible: int = 0
    skipped_pool_capacity: int = 0
    skipped_quality: int = 0
    skipped_fp8_unsupported: int = 0
    skipped_memory: int = 0
    skipped_budget: int = 0
    generated: int = 0

    # Scoring stage
    rejected_ttft: int = 0
    rejected_itl: int = 0
    rejected_capacity: int = 0

    def describe(self) -> str:
        """Join the elimination distribution into a single readable line (zero-count items are omitted)."""
        parts: list[str] = []
        if self.considered:
            parts.append(f"evaluated {self.considered} combinations in total")
        if self.skipped_pool_capacity:
            parts.append(f"{self.skipped_pool_capacity} with TP×PP exceeding the pool's available GPUs")
        if self.skipped_memory:
            parts.append(
                f"{self.skipped_memory} that did not fit in memory (lowering max_num_seqs was attempted)"
            )
        if self.skipped_quality:
            parts.append(f"{self.skipped_quality} with quality retention below the floor")
        if self.skipped_budget:
            parts.append(f"{self.skipped_budget} where even 1 replica exceeds maximum_gpu_count")
        if self.skipped_tp_indivisible:
            parts.append(f"{self.skipped_tp_indivisible} where TP does not divide num_kv_heads")
        if self.skipped_layers_indivisible:
            parts.append(f"{self.skipped_layers_indivisible} where PP does not divide num_layers")
        if self.skipped_fp8_unsupported:
            parts.append(
                f"{self.skipped_fp8_unsupported} requiring fp8 but with GPU architecture below sm_89"
                " (vLLM has no fp8 kernel on sm_80 and below)"
            )
        if self.rejected_ttft:
            parts.append(f"{self.rejected_ttft} with TTFT over the SLO")
        if self.rejected_itl:
            parts.append(f"{self.rejected_itl} with ITL over the SLO")
        if self.rejected_capacity:
            parts.append(f"{self.rejected_capacity} with capacity headroom below the floor")
        return "; ".join(parts)
