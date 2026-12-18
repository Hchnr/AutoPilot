"""候选生成与评分阶段的淘汰统计.

无可行方案时只报「请检查约束条件」是不可操作的：显存放不下、池可用卡数不足、
质量保持率不达标、SLO 不达标分别对应完全不同的处置动作（换池/加卡/放宽质量或
SLO）。这里把各环节淘汰的候选数记下来，供无解时给出瓶颈分布。
"""

from dataclasses import dataclass


@dataclass
class CandidateDiagnostics:
    """各环节淘汰计数（每个候选只计入最先命中的原因）."""

    # 生成阶段
    considered: int = 0
    skipped_tp_indivisible: int = 0
    skipped_layers_indivisible: int = 0
    skipped_pool_capacity: int = 0
    skipped_quality: int = 0
    skipped_fp8_unsupported: int = 0
    skipped_memory: int = 0
    skipped_budget: int = 0
    generated: int = 0

    # 评分阶段
    rejected_ttft: int = 0
    rejected_itl: int = 0
    rejected_capacity: int = 0

    def describe(self) -> str:
        """把淘汰分布拼成一行可读文本（为 0 的项不出现）."""
        parts: list[str] = []
        if self.considered:
            parts.append(f"共评估 {self.considered} 个组合")
        if self.skipped_pool_capacity:
            parts.append(f"{self.skipped_pool_capacity} 个 TP×PP 超过池可用卡数")
        if self.skipped_memory:
            parts.append(
                f"{self.skipped_memory} 个显存放不下（已尝试压低 max_num_seqs）"
            )
        if self.skipped_quality:
            parts.append(f"{self.skipped_quality} 个质量保持率低于下限")
        if self.skipped_budget:
            parts.append(f"{self.skipped_budget} 个连 1 副本都超出 maximum_gpu_count")
        if self.skipped_tp_indivisible:
            parts.append(f"{self.skipped_tp_indivisible} 个 TP 无法整除 num_kv_heads")
        if self.skipped_layers_indivisible:
            parts.append(f"{self.skipped_layers_indivisible} 个 PP 无法整除 num_layers")
        if self.skipped_fp8_unsupported:
            parts.append(
                f"{self.skipped_fp8_unsupported} 个要求 fp8 但该 GPU 架构低于 sm_89"
                "（vLLM 在 sm_80 及以下没有 fp8 kernel）"
            )
        if self.rejected_ttft:
            parts.append(f"{self.rejected_ttft} 个 TTFT 超 SLO")
        if self.rejected_itl:
            parts.append(f"{self.rejected_itl} 个 ITL 超 SLO")
        if self.rejected_capacity:
            parts.append(f"{self.rejected_capacity} 个容量余量低于下限")
        return "，".join(parts)
