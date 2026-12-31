"""Prices must stay usable for tiny coins, and times must match the reader's clock."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest

from alpha_engine.config.settings import DisplayParams
from alpha_engine.core.display import format_dollars, format_on_tick, format_price, format_time
from tests.test_paper import make_signal


@pytest.mark.parametrize(("value", "shown"), [
    (80_915.8377, "80,915.8377"),
    (1.0, "1.0000"),
    (0.285, "0.2850"),
    (0.0778, "0.07780"),
    (0.0000049534755, "0.000004953"),
    (0.0, "0.0000"),
    (-0.00000112, "-0.000001120"),
    (None, "-"),
    (float("nan"), "-"),
])
def test_price_formatting(value, shown) -> None:
    assert format_price(value) == shown


@pytest.mark.parametrize(("value", "tick", "shown"), [
    (48_090.4321, "0.10", "48,090.4"),        # written 0.10, but the step is one tenth
    (48_090.46, "0.10", "48,090.5"),          # to the nearest, in both directions
    (0.710134, "0.0001", "0.7101"),
    (0.00575311, "0.0000001", "0.0057531"),
    (3.26, "0.25", "3.25"),                   # steps need not be tenths
    (1_234.0, "1", "1,234"),
    (1_234.0, "10", "1,230"),
])
def test_prices_are_rounded_to_what_the_exchange_accepts(value, tick, shown) -> None:
    """Between two steps an order is refused, and a stop that is refused protects nobody."""
    assert format_on_tick(value, Decimal(tick)) == shown


@pytest.mark.parametrize(("value", "shown"), [
    (12.3, "+$12.30"), (-1_234.5, "-$1,234.50"), (0.0, "+$0.00"),
])
def test_profits_and_losses_carry_their_sign(value, shown) -> None:
    assert format_dollars(value) == shown


def test_a_cheap_coin_gets_a_usable_signal_card() -> None:
    """The live PEPE card once showed 0.0000 for entry, stop and target."""
    from alpha_engine.notifications.telegram import format_signal

    signal = make_signal("PEPE", entry=0.000004902)
    signal.stop_price, signal.target_price = 0.000003778, 0.00000715
    card = format_signal(signal)
    assert "entry   0.000004902" in card
    assert "stop    0.000003778" in card
    assert "target  0.000007150" in card


# ---------------------------------------------------------------- times


INDIA = DisplayParams(timezone="Asia/Kolkata", label="India time")


@pytest.mark.parametrize(("utc", "shown"), [
    ((2027, 1, 1, 0, 0), "1 Jan, 5:30 AM India time"),        # a new day of prices
    ((2026, 12, 31, 12, 17), "31 Dec, 5:47 PM India time"),
    ((2026, 12, 31, 18, 45), "1 Jan, 12:15 AM India time"),   # already tomorrow there
    ((2026, 12, 31, 6, 47), "31 Dec, 12:17 PM India time"),
    ((2026, 12, 31, 4, 32), "31 Dec, 10:02 AM India time"),   # the 0 in 10 stays
])
def test_times_are_shown_on_the_readers_clock(utc, shown) -> None:
    assert format_time(datetime(*utc, tzinfo=timezone.utc), INDIA) == shown


def test_an_unknown_timezone_is_refused_at_startup() -> None:
    with pytest.raises(ValueError, match="unknown timezone"):
        DisplayParams(timezone="Asia/Bombai")
