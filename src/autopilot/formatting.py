"""Shared display formatting utilities."""

#: Maximum decimal places attempted when contrasting against a threshold;
#: the threshold comparison itself carries a 1e-12 relative tolerance, so 15
#: digits are enough for any value judged "clearly over the line" to render as a
#: different string from the threshold.
_MAX_CONTRAST_DECIMALS = 15


def _render_number(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}"
    # ``-0.0`` or negative numbers smaller than the display precision format
    # to all zeros (e.g. ``-0.00``); stripping trailing zeros turns them into
    # ``-0`` (or ``-0%`` for percentages). Displaying negative zero is neither
    # a valid number nor easy to interpret as "tiny negative deviation".
    # Clear the sign whenever the rounded value is 0.
    if float(text) == 0:
        text = text.lstrip("-")
    return text.rstrip("0").rstrip(".")


def format_number(value: float, *, reference: float | None = None) -> str:
    """Keep up to two decimals by default, strip trailing zeros, and avoid rounding a value into the threshold itself.

    A number shown next to a "over the line" verdict must visibly be over
    the line: 8000.4ms printed as 8000ms by ``:.0f`` next to an 8000ms budget
    reads as "8000ms > 8000ms".

    When ``reference`` (the threshold shown side by side in the same
    sentence) is given and both render identically at two decimals, decimal
    places are added until they differ. With an observed error rate of
    0.05004 (5.004%) against a 5% threshold, two decimals still render as
    "5% is above 5%".
    """
    if reference is not None and value != reference:
        for decimals in range(2, _MAX_CONTRAST_DECIMALS + 1):
            text = _render_number(value, decimals)
            if text != _render_number(reference, decimals):
                return text
        return _render_number(value, _MAX_CONTRAST_DECIMALS)
    return _render_number(value, 2)


def format_rate(value: float) -> str:
    """Rates keep two decimals, but tiny non-zero values must not round to 0.00.

    At low rates, ``observed_peak_rps=0.004`` and ``planned_peak_rps=0.001``
    rendered with ``:.2f`` become "0.00 req/s ... 0.00 req/s — 4× more", leaving
    the multiple with no checkable numeric basis; only when the value would
    round to 0.00 do we switch to significant decimals.
    """
    text = f"{value:.2f}"
    if value and float(text) == 0:
        if abs(value) >= 0.0001:
            return f"{value:.6g}"
        tiny = f"{value:.15f}".rstrip("0")
        return tiny if tiny != "0." else f"{value:g}"
    return text


def format_percent(ratio: float, *, reference: float | None = None) -> str:
    """Keep precision as needed so a verdict's number is not rounded into the threshold itself.

    5.04% rendered with ``:.0%`` displays as "5%, above the 5% threshold": the
    reader sees a number identical to the threshold while the text claims
    it was exceeded. Keeping two decimals and stripping trailing zeros
    keeps 60% / 5% concise while rendering 5.04% / 4.5% faithfully.

    ``reference`` is likewise a ratio (not a percentage); when very close
    to the threshold, decimals are added so the two render differently,
    e.g. 0.05004 against 0.05 outputs ``5.004%`` instead of ``5%``.
    """
    if reference is None:
        return f"{format_number(ratio * 100)}%"
    return f"{format_number(ratio * 100, reference=reference * 100)}%"
