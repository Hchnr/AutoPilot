"""共享的展示格式化工具."""

#: 与阈值对照展示时最多尝试的小数位数；阈值比较本身带 1e-12 相对容差，
#: 15 位足以让任何被判定为「明确越线」的数值与阈值显示成不同字符串。
_MAX_CONTRAST_DECIMALS = 15


def _render_number(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}"
    # ``-0.0`` 或量级小于显示精度的负数格式化后全是 0（如 ``-0.00``），去掉
    # 尾随 0 会变成 ``-0``（百分比则是 ``-0%``）：展示成负零既不是有效数值，
    # 也容易让人以为还有微小负偏差。舍入后就是 0 时统一清掉负号。
    if float(text) == 0:
        text = text.lstrip("-")
    return text.rstrip("0").rstrip(".")


def format_number(value: float, *, reference: float | None = None) -> str:
    """按需保留最多两位小数，去掉尾随 0，避免数值被舍入成阈值本身.

    与「越线结论」一起展示的数值必须能看出确实越线：8000.4ms 被 ``:.0f``
    印成 8000ms 后，和 8000ms 的预算并排就变成「8000ms > 8000ms」。

    传入 ``reference``（同一句里并排展示的阈值）时，若两位小数下两者显示
    相同，会逐步增加小数位直到能区分。实测错误率 0.05004（5.004%）对 5%
    阈值仍会写成「5% 已超过 5%」，因为两位小数只到 5.00%。
    """
    if reference is not None and value != reference:
        for decimals in range(2, _MAX_CONTRAST_DECIMALS + 1):
            text = _render_number(value, decimals)
            if text != _render_number(reference, decimals):
                return text
        return _render_number(value, _MAX_CONTRAST_DECIMALS)
    return _render_number(value, 2)


def format_rate(value: float) -> str:
    """速率展示保留两位小数，但极小非零值不得舍入成 0.00.

    低速率场景下 ``observed_peak_rps=0.004``、``planned_peak_rps=0.001`` 用
    ``:.2f`` 会并排写成「0.00 req/s ... 0.00 req/s — 4× more」，倍数结论失去
    可核对的数值依据；仅在会舍入为 0.00 时改为保留有效小数。
    """
    text = f"{value:.2f}"
    if value and float(text) == 0:
        if abs(value) >= 0.0001:
            return f"{value:.6g}"
        tiny = f"{value:.15f}".rstrip("0")
        return tiny if tiny != "0." else f"{value:g}"
    return text


def format_percent(ratio: float, *, reference: float | None = None) -> str:
    """按需保留精度，避免结论里的数值被四舍五入成阈值本身.

    5.04% 用 ``:.0%`` 会显示成「5%, above the 5% threshold」，读者看到的
    数值与阈值完全相同却声称已经越线。保留两位小数并去掉尾随 0，既让
    60% / 5% 保持简洁，也让 5.04% / 4.5% 如实呈现。

    ``reference`` 同样是比例值（不是百分数）；与阈值极近时增加小数位以保证
    两者展示不同，例如 0.05004 对 0.05 输出 ``5.004%`` 而非 ``5%``。
    """
    if reference is None:
        return f"{format_number(ratio * 100)}%"
    return f"{format_number(ratio * 100, reference=reference * 100)}%"
