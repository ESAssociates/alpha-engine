"""How numbers and times are shown to a person."""

from __future__ import annotations

import math
from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

from alpha_engine.config.settings import DisplayParams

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


def format_on_tick(value: float, tick: Decimal) -> str:
    """The nearest price that an exchange accepts.

    Exchanges only take prices in whole steps. A stop of 0.66238 is refused
    when the step is 0.001, so 0.662 is what the reader needs.
    """
    decimals = max(0, -tick.normalize().as_tuple().exponent)
    return f"{(Decimal(str(value)) / tick).to_integral_value() * tick:,.{decimals}f}"


def format_dollars(value: float) -> str:
    """A profit or a loss with its sign in front: +$12.30 or -$4.00."""
    return f"{'-' if value < 0 else '+'}${abs(value):,.2f}"


def format_time(moment: datetime, display: DisplayParams) -> str:
    """A moment on the reader's own clock, for example "1 Jan, 5:30 AM India time"."""
    local = moment.astimezone(ZoneInfo(display.timezone))
    clock = f"{local:%I:%M %p}".lstrip("0")
    return f"{local.day} {local:%b}, {clock} {display.label}"
