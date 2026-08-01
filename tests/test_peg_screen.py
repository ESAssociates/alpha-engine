"""Peg screen: catches pegged assets by behaviour, spares real ones.

The regression this guards against is real: on the first live cloud run,
USDG ranked #1 and RLUSD ranked #4 out of 24 assets, because pegged
assets sweep the volatility factor and post noise-driven perfect trend
scores. Name-based blacklists missed both.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from alpha_engine.config.settings import PegScreenParams
from alpha_engine.market_data.peg_screen import is_pegged

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
PARAMS = PegScreenParams(
    enabled=True,
    lookback_bars=90,
    max_annualized_vol=0.15,
    peg_band_fraction=0.02,
    min_bars_within_band=0.90,
)


def df_from(closes: np.ndarray) -> pd.DataFrame:
    n = len(closes)
    return pd.DataFrame(
        {
            "ts": [T0 + timedelta(days=i) for i in range(n)],
            "open": closes, "high": closes * 1.001, "low": closes * 0.999,
            "close": closes, "volume": np.full(n, 1e6),
        }
    )


def stablecoin(n: int = 120, peg: float = 1.0, seed: int = 1) -> pd.DataFrame:
    """USD stablecoin: pinned at $1 with basis-point noise."""
    rng = np.random.default_rng(seed)
    return df_from(peg * (1 + rng.normal(0, 0.0004, n)))


def volatile_asset(n: int = 120, seed: int = 2, vol: float = 0.04) -> pd.DataFrame:
    """A normal crypto asset: ~76% annualized vol at 0.04 daily."""
    rng = np.random.default_rng(seed)
    return df_from(100 * np.exp(np.cumsum(rng.normal(0.001, vol, n))))


# ---------------------------------------------------------------- catches


def test_usd_stablecoin_detected() -> None:
    pegged, reason = is_pegged(stablecoin(), PARAMS)
    assert pegged
    assert "pegged" in reason and "vol" in reason


def test_high_priced_peg_detected() -> None:
    """Tokenized gold-style peg (~$4,000) — detection is scale-free."""
    pegged, _ = is_pegged(stablecoin(peg=4000.0, seed=5), PARAMS)
    assert pegged


def test_euro_stablecoin_detected() -> None:
    pegged, _ = is_pegged(stablecoin(peg=1.08, seed=7), PARAMS)
    assert pegged


def test_reason_is_explainable() -> None:
    _, reason = is_pegged(stablecoin(), PARAMS)
    assert "annualized vol" in reason
    assert "% of bars" in reason


# ---------------------------------------------------------------- spares


def test_normal_crypto_not_flagged() -> None:
    pegged, reason = is_pegged(volatile_asset(), PARAMS)
    assert not pegged
    assert reason == ""


def test_quiet_but_trending_asset_not_flagged() -> None:
    """Low-vol drift is NOT a peg: price leaves the band over time."""
    n = 120
    trending = df_from(100 * 1.004 ** np.arange(n))  # +60% over the window
    pegged, _ = is_pegged(trending, PARAMS)
    assert not pegged


def test_depegged_stablecoin_not_silently_kept() -> None:
    """A stablecoin that breaks its peg becomes volatile -> not screened."""
    closes = np.concatenate([np.full(60, 1.0), np.linspace(1.0, 0.4, 60)])
    pegged, _ = is_pegged(df_from(closes), PARAMS)
    assert not pegged


# ---------------------------------------------------------------- guards


def test_insufficient_history_never_excludes() -> None:
    """Absence of evidence must not trigger exclusion."""
    pegged, _ = is_pegged(stablecoin(n=30), PARAMS)
    assert not pegged


def test_disabled_screen_passes_everything() -> None:
    off = PARAMS.model_copy(update={"enabled": False})
    pegged, _ = is_pegged(stablecoin(), off)
    assert not pegged
