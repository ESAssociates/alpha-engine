"""Prices must stay usable for tiny coins, and times must match the reader's clock."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from alpha_engine.config.settings import DisplayParams
from alpha_engine.core.display import format_price, format_time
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
