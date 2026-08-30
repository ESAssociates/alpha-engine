"""Portfolio correlation control.

The failure this prevents: five altcoin longs, each sized to risk 1%,
that all collapse together in a market-wide drawdown. Position-level
risk looks controlled; portfolio-level risk is five times what it
appears to be.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from alpha_engine.config.settings import ConcentrationParams
from alpha_engine.risk.concentration import check_concentration, return_correlation

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

PARAMS = ConcentrationParams(
    enabled=True,
    lookback_bars=60,
    max_pairwise_correlation=0.85,
    max_average_correlation=0.75,
)


def series(returns: np.ndarray) -> pd.Series:
    idx = [T0 + timedelta(days=i) for i in range(len(returns) + 1)]
    prices = 100 * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))
    return pd.Series(prices, index=pd.DatetimeIndex(idx))


def correlated_pair(rho: float, n: int = 120, seed: int = 4):
    """Two price series whose log returns have correlation ~rho."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 0.03, n)
    noise = rng.normal(0, 0.03, n)
    other = rho * base + np.sqrt(max(1 - rho**2, 0.0)) * noise
    return series(base), series(other)


# ---------------------------------------------------------------- maths


def test_identical_series_correlate_at_one() -> None:
    a, _ = correlated_pair(1.0)
    assert return_correlation(a, a, 60) == pytest.approx(1.0, abs=1e-9)


def test_independent_series_correlate_near_zero() -> None:
    a, b = correlated_pair(0.0, seed=11)
    assert abs(return_correlation(a, b, 60)) < 0.3


def test_short_history_returns_nan() -> None:
    a, b = correlated_pair(0.5, n=20)
    assert np.isnan(return_correlation(a, b, 60))


# ---------------------------------------------------------------- gate


def test_highly_correlated_candidate_rejected() -> None:
    a, b = correlated_pair(0.95, seed=7)
    allowed, reason = check_concentration(a, {"HELD": b}, PARAMS)
    assert not allowed
    assert "same bet" in reason


def test_diversifying_candidate_allowed() -> None:
    a, b = correlated_pair(0.1, seed=13)
    allowed, reason = check_concentration(a, {"HELD": b}, PARAMS)
    assert allowed
    assert reason == ""


def test_average_correlation_catches_aggregate_concentration() -> None:
    """Pairwise-acceptable but collectively concentrated must be refused."""
    # Common-factor loading of 0.9 gives pairwise correlations around
    # 0.80-0.86. The average limit is lowered here so the AGGREGATE rule
    # is unambiguously the one being exercised, not the pairwise rule.
    rng = np.random.default_rng(21)
    n = 120
    load, idio = 0.9, np.sqrt(1 - 0.9**2)
    base = rng.normal(0, 0.03, n)
    candidate = series(load * base + idio * rng.normal(0, 0.03, n))
    held = {
        f"H{i}": series(load * base + idio * rng.normal(0, 0.03, n))
        for i in range(4)
    }
    lenient_pairwise = PARAMS.model_copy(
        update={"max_pairwise_correlation": 0.95, "max_average_correlation": 0.70}
    )
    allowed, reason = check_concentration(candidate, held, lenient_pairwise)
    assert not allowed
    assert "concentrating" in reason


def test_empty_book_always_allowed() -> None:
    a, _ = correlated_pair(0.9)
    allowed, reason = check_concentration(a, {}, PARAMS)
    assert allowed and reason == ""


def test_disabled_gate_allows_everything() -> None:
    a, b = correlated_pair(0.99, seed=3)
    off = PARAMS.model_copy(update={"enabled": False})
    assert check_concentration(a, {"HELD": b}, off)[0]


def test_unknown_correlation_is_not_treated_as_independence() -> None:
    """Insufficient overlap must be reported, not silently assumed safe."""
    a, b = correlated_pair(0.9, n=20)
    allowed, reason = check_concentration(a, {"HELD": b}, PARAMS)
    assert allowed
    assert "unknown" in reason


# ---------------------------------------------------------------- ledger


def test_paper_trader_rejects_correlated_second_position(session, params) -> None:
    from alpha_engine.database.repository import upsert_asset, upsert_bars
    from alpha_engine.market_data.schemas import Candle
    from alpha_engine.signals.paper import PaperTrader
    from tests.test_paper import make_signal

    p = params.model_copy(deep=True)
    p.concentration.enabled = True
    p.concentration.lookback_bars = 60
    trader = PaperTrader(p)

    rng = np.random.default_rng(31)
    n = 120
    base = rng.normal(0, 0.03, n)
    for symbol, rets in (("AAA", base), ("BBB", base * 0.99 + rng.normal(0, 0.001, n))):
        asset = upsert_asset(session, symbol=symbol, name=symbol)
        px = 100 * np.exp(np.cumsum(rets))
        upsert_bars(session, asset.id, "1d", [
            Candle(ts=T0 - timedelta(days=n - j), open=float(px[j]),
                   high=float(px[j] * 1.01), low=float(px[j] * 0.99),
                   close=float(px[j]), volume=1e6)
            for j in range(n)
        ])
    session.commit()

    assert trader.open_from_signals(session, [make_signal("AAA")])
    # BBB is a near-copy of AAA — the book must refuse it.
    assert trader.open_from_signals(session, [make_signal("BBB")]) == []
