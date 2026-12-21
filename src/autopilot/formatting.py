"""共享的展示格式化工具."""


def format_percent(ratio: float) -> str:
    """按需保留精度，避免结论里的数值被四舍五入成阈值本身.

    5.04% 用 ``:.0%`` 会显示成「5%, above the 5% threshold」，读者看到的
    数值与阈值完全相同却声称已经越线。保留两位小数并去掉尾随 0，既让
    60% / 5% 保持简洁，也让 5.04% / 4.5% 如实呈现。
    """
    text = f"{ratio * 100:.2f}".rstrip("0").rstrip(".")
    return f"{text}%"
