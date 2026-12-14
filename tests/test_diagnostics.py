"""候选淘汰统计的诊断文本测试."""

from autopilot.planner.diagnostics import CandidateDiagnostics


class TestCandidateDiagnostics:
    """无解报错里的淘汰分布文案."""

    def test_empty_when_nothing_recorded(self):
        """什么都没记录时不应输出空占位（避免报错尾部多一个「：」）."""
        assert CandidateDiagnostics().describe() == ""

    def test_every_reason_rendered(self):
        """每个淘汰原因都要能出现在文案里，且带具体数量."""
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
            "共评估 10 个组合",
            "1 个 TP 无法整除 num_kv_heads",
            "2 个 PP 无法整除 num_layers",
            "3 个 TP×PP 超过池可用卡数",
            "4 个质量保持率低于下限",
            "5 个显存放不下（已尝试压低 max_num_seqs）",
            "6 个连 1 副本都超出 maximum_gpu_count",
            "7 个 TTFT 超 SLO",
            "8 个 ITL 超 SLO",
            "9 个容量余量低于下限",
        ]:
            assert part in text

    def test_zero_counts_are_omitted(self):
        """为 0 的原因不出现，避免「0 个 TTFT 超 SLO」这类噪音."""
        text = CandidateDiagnostics(considered=3, rejected_ttft=2).describe()
        assert text == "共评估 3 个组合，2 个 TTFT 超 SLO"
