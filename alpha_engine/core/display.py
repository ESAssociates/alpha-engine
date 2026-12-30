"""How numbers are shown to a person."""

from __future__ import annotations

import math

_MIN_DECIMALS = 4
_SIGNIFICANT_DIGITS = 4


def format_price(value: float | None) -> str:
    """A price with enough digits to act on, whatever the coin costs.

    Four fixed decimals suit most coins but turned a PEPE entry of
    0.000004953 into 0.0000, so its signal card listed an entry, a stop
    and a target that were all zero. Prices below 1 therefore keep at
    least four significant digits.
    """
    if value is None or not math.isfinite(value):
        return "-"
    decimals = _MIN_DECIMALS
    if value != 0:
        leading = math.floor(math.log10(abs(value)))
        decimals = max(_MIN_DECIMALS, _SIGNIFICANT_DIGITS - 1 - leading)
    return f"{value:,.{decimals}f}"
