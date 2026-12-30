"""Prices must stay usable for coins that cost a fraction of a cent."""

from __future__ import annotations

import pytest

from alpha_engine.core.display import format_price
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
