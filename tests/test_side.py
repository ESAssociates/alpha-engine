"""Long and short arithmetic: every sign checked against a worked example.

One wrong sign here would make a losing short look like a winner in every
report at once, because all of them share these functions.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from alpha_engine.config.settings import load_parameters
from alpha_engine.core.side import (
    Side,
    entry_fill,
    exit_fill,
    funding_cost,
    geometry_ok,
    gross_pnl,
    risk_per_unit,
    stop_hit,
    stop_price,
    target_hit,
    target_price,
)
from alpha_engine.scoring.schemas import AssetScore
from alpha_engine.signals.rules import entry_rule, side_score, trade_levels

T0 = datetime(2026, 12, 4, tzinfo=timezone.utc)
LONG, SHORT = Side.LONG, Side.SHORT


def test_a_short_earns_when_the_price_falls() -> None:
    assert gross_pnl(SHORT, 100.0, 80.0, 10.0) == pytest.approx(200.0)
    assert gross_pnl(SHORT, 100.0, 110.0, 10.0) == pytest.approx(-100.0)
    assert gross_pnl(LONG, 100.0, 110.0, 10.0) == pytest.approx(100.0)


def test_slippage_always_works_against_the_trader() -> None:
    """A buyer pays more and a seller gets less, whichever comes first."""
    assert entry_fill(LONG, 100.0, 0.01) == pytest.approx(101.0)    # buys dearer
    assert exit_fill(LONG, 100.0, 0.01) == pytest.approx(99.0)      # sells cheaper
    assert entry_fill(SHORT, 100.0, 0.01) == pytest.approx(99.0)    # sells cheaper
    assert exit_fill(SHORT, 100.0, 0.01) == pytest.approx(101.0)    # buys back dearer


def test_levels_sit_on_the_right_side_of_the_entry() -> None:
    assert (stop_price(LONG, 100.0, 10.0), target_price(LONG, 100.0, 20.0)) == (90.0, 120.0)
    assert (stop_price(SHORT, 100.0, 10.0), target_price(SHORT, 100.0, 20.0)) == (110.0, 80.0)
    assert risk_per_unit(SHORT, 100.0, 110.0) == pytest.approx(10.0)
    assert risk_per_unit(SHORT, 100.0, 90.0) < 0                    # stop on the wrong side


def test_a_short_is_stopped_by_the_high_and_paid_by_the_low() -> None:
    assert stop_hit(SHORT, low=95.0, high=110.0, stop=110.0)
    assert not stop_hit(SHORT, low=80.0, high=109.9, stop=110.0)
    assert target_hit(SHORT, low=80.0, high=100.0, target=80.0)
    assert not target_hit(SHORT, low=80.1, high=200.0, target=80.0)
    assert stop_hit(LONG, low=90.0, high=100.0, stop=90.0)
    assert target_hit(LONG, low=95.0, high=120.0, target=120.0)


def test_a_price_below_zero_is_not_a_target() -> None:
    assert geometry_ok(SHORT, entry=100.0, stop=110.0, target=80.0)
    assert not geometry_ok(SHORT, entry=100.0, stop=160.0, target=-20.0)
    assert not geometry_ok(SHORT, entry=100.0, stop=90.0, target=120.0)     # that is a long
    # ATR 30 on a price of 100: stop 160, target 100 - 2 x 60 = -20.
    assert trade_levels(SHORT, 100.0, 30.0, 2.0, 2.0) is None
    assert trade_levels(SHORT, 100.0, 5.0, 2.0, 2.0) == (110.0, 80.0)
    assert trade_levels(LONG, 100.0, 5.0, 2.0, 2.0) == (90.0, 120.0)


def test_funding_is_charged_for_every_day_touched() -> None:
    """$1,000 at 3 bps a day is 30 cents a day."""
    assert funding_cost(SHORT, 1_000.0, T0, T0, 3.0) == pytest.approx(0.30)
    ten_days = T0 + timedelta(days=9)
    assert funding_cost(SHORT, 1_000.0, T0, ten_days, 3.0) == pytest.approx(3.00)
    assert funding_cost(LONG, 1_000.0, T0, ten_days, 3.0) == 0.0


# ---------------------------------------------------------------- the rule


def test_shorts_use_the_buy_limits_with_the_market_reversed() -> None:
    """If one is ever tuned without the other, the claim that the limits were
    not fitted to past shorts stops being true, and this test says so.
    """
    params = load_parameters()
    buy, short = params.signals.min_composite, params.shorts.min_score
    assert short == {"bear": buy["bull"], "neutral": buy["neutral"], "bull": buy["bear"]}


def test_limits_point_the_right_way(params) -> None:
    longs, shorts = entry_rule(params, LONG), entry_rule(params, SHORT)
    assert longs.allows(70.0, "bull") and not longs.allows(69.9, "bull")
    assert shorts.allows(70.0, "bear") and not shorts.allows(69.9, "bear")
    assert not shorts.allows(100.0, "bull")             # never short a rising market
    assert not longs.allows(100.0, "bear")              # never buy a falling one
    assert longs.blocked_in("bear") and shorts.blocked_in("bull")
    assert not longs.blocked_in("neutral") and not shorts.blocked_in("neutral")
    assert not shorts.allows(100.0, "unknown")          # no market reading, no trade
    assert shorts.tradeable_only and not longs.tradeable_only


def test_the_short_score_turns_over_everything_except_liquidity(params) -> None:
    """By hand, with the shipped weights 25/25/15/15/20."""
    weak_but_liquid = AssetScore(
        symbol="X", composite=27.0, factor_raw={},
        factor_scores={"trend": 10.0, "momentum": 0.0, "volume": 20.0,
                       "volatility": 10.0, "liquidity": 100.0},
    )
    # 0.25*90 + 0.25*100 + 0.15*80 + 0.15*90 + 0.20*100 = 93
    assert side_score(weak_but_liquid, params, SHORT) == pytest.approx(93.0)
    assert side_score(weak_but_liquid, params, LONG) == 27.0

    thin = weak_but_liquid.model_copy(
        update={"factor_scores": weak_but_liquid.factor_scores | {"liquidity": 0.0}}
    )
    assert side_score(thin, params, SHORT) == pytest.approx(73.0)      # worse, not better


def test_a_misspelt_shared_factor_is_refused(params) -> None:
    """It would silently be reversed, which is the opposite of what was asked."""
    raw = params.model_dump()
    raw["shorts"]["shared_factors"] = ["liquidty"]
    with pytest.raises(ValueError, match="unknown factor"):
        type(params).model_validate(raw)
