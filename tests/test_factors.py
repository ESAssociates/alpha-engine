"""Factor correctness and the no-lookahead invariance property."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from alpha_engine.config.settings import (
    LiquidityFactorParams,
    MomentumFactorParams,
    TrendFactorParams,
    VolatilityFactorParams,
    VolumeFactorParams,
)
from alpha_engine.factors.normalize import percentile_scores
from alpha_engine.factors.price_factors import (
    LiquidityFactor,
    MomentumFactor,
    TrendFactor,
    VolatilityFactor,
    VolumeFactor,
)
from alpha_engine.factors.registry import build_factors

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_df(closes: list[float], volumes: list[float] | None = None) -> pd.DataFrame:
    n = len(closes)
    vols = volumes if volumes is not None else [1000.0] * n
    return pd.DataFrame(
        {
            "ts": [T0 + timedelta(days=i) for i in range(n)],
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": vols,
        }
    )


def all_factors():
    return [
        TrendFactor(TrendFactorParams(sma_short=3, sma_mid=5, sma_long=10)),
        MomentumFactor(MomentumFactorParams(horizons=[5, 10], vol_lookback=5)),
        VolumeFactor(VolumeFactorParams(short_window=3, long_window=6)),
        VolatilityFactor(VolatilityFactorParams(lookback=5, annualization_days=365)),
        LiquidityFactor(LiquidityFactorParams(window=3)),
    ]


# ---------------------------------------------------------------- lookahead


@pytest.mark.parametrize("factor", all_factors(), ids=lambda f: f.name)
def test_no_lookahead_invariance(factor) -> None:
    """Value at bar i must not change when future bars are appended."""
    rng = np.random.default_rng(7)
    closes = list(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 60))))
    volumes = list(rng.uniform(500, 2000, 60))
    full = factor.compute(make_df(closes, volumes))
    partial = factor.compute(make_df(closes[:40], volumes[:40]))
    pd.testing.assert_series_equal(full.iloc[:40], partial, check_names=False)


# ---------------------------------------------------------------- trend


def test_trend_full_stack_in_uptrend() -> None:
    factor = TrendFactor(TrendFactorParams(sma_short=3, sma_mid=5, sma_long=10))
    up = make_df([100 + i for i in range(30)])
    assert factor.latest(up) == pytest.approx(1.0)


def test_trend_zero_in_downtrend() -> None:
    factor = TrendFactor(TrendFactorParams(sma_short=3, sma_mid=5, sma_long=10))
    down = make_df([200 - i for i in range(30)])
    assert factor.latest(down) == pytest.approx(0.0)


def test_trend_nan_during_warmup() -> None:
    factor = TrendFactor(TrendFactorParams(sma_short=3, sma_mid=5, sma_long=10))
    series = factor.compute(make_df([100 + i for i in range(30)]))
    assert series.iloc[:9].isna().all()
    assert not np.isnan(series.iloc[9])


# ---------------------------------------------------------------- momentum


def test_momentum_positive_uptrend_negative_downtrend() -> None:
    factor = MomentumFactor(MomentumFactorParams(horizons=[5, 10], vol_lookback=5))
    up = make_df(list(100 * 1.01 ** np.arange(30)))
    down = make_df(list(100 * 0.99 ** np.arange(30)))
    assert factor.latest(up) > 0
    assert factor.latest(down) < 0


def test_momentum_rewards_steadiness() -> None:
    """Same total return; the steady path must out-score the spiky one."""
    factor = MomentumFactor(MomentumFactorParams(horizons=[10], vol_lookback=10))
    rng = np.random.default_rng(11)
    jitter = 1 + rng.normal(0, 0.002, 20)  # real series never have zero vol
    steady = make_df(list(100 * 1.02 ** np.arange(20) * jitter))
    spiky = make_df([100.0 * (1 + rng.normal(0, 0.002)) for _ in range(15)]
                    + [100, 110, 120, 135, 145.9])
    assert factor.latest(steady) > factor.latest(spiky)


def test_momentum_nan_when_volatility_zero() -> None:
    """Perfectly constant returns -> undefined risk-adjusted momentum."""
    factor = MomentumFactor(MomentumFactorParams(horizons=[10], vol_lookback=10))
    flat = make_df([100.0] * 20)
    assert np.isnan(factor.latest(flat))


# ---------------------------------------------------------------- volume


def test_volume_ratio_hand_computed() -> None:
    factor = VolumeFactor(VolumeFactorParams(short_window=2, long_window=4))
    df = make_df([100.0] * 6, volumes=[100, 100, 100, 100, 200, 300])
    # short avg = (200+300)/2 = 250; long avg = (100+100+200+300)/4 = 175
    assert factor.latest(df) == pytest.approx(250 / 175 - 1)


# ---------------------------------------------------------------- volatility


def test_volatility_higher_for_noisier_series() -> None:
    factor = VolatilityFactor(VolatilityFactorParams(lookback=10, annualization_days=365))
    calm = make_df(list(100 * 1.001 ** np.arange(30)))
    rng = np.random.default_rng(3)
    wild = make_df(list(100 * np.exp(np.cumsum(rng.normal(0, 0.06, 30)))))
    assert factor.latest(wild) > factor.latest(calm)
    assert not factor.higher_is_better


# ---------------------------------------------------------------- liquidity


def test_liquidity_dollar_volume_hand_computed() -> None:
    factor = LiquidityFactor(LiquidityFactorParams(window=2))
    df = make_df([10.0, 10.0, 20.0], volumes=[100.0, 100.0, 50.0])
    # last two bars: 10*100=1000, 20*50=1000 -> mean 1000
    assert factor.latest(df) == pytest.approx(1000.0)


# ---------------------------------------------------------------- normalize


def test_percentile_scores_hand_computed() -> None:
    scores = percentile_scores({"A": 1.0, "B": 2.0, "C": 3.0})
    assert scores == {"A": 0.0, "B": 50.0, "C": 100.0}


def test_percentile_scores_inverted_for_lower_is_better() -> None:
    scores = percentile_scores({"A": 1.0, "B": 2.0, "C": 3.0}, higher_is_better=False)
    assert scores == {"A": 100.0, "B": 50.0, "C": 0.0}


def test_percentile_scores_ties_share_rank() -> None:
    scores = percentile_scores({"A": 1.0, "B": 2.0, "C": 2.0, "D": 3.0})
    assert scores["B"] == scores["C"]
    assert scores["A"] < scores["B"] < scores["D"]


def test_percentile_scores_nan_excluded() -> None:
    scores = percentile_scores({"A": 1.0, "B": float("nan"), "C": 3.0})
    assert set(scores) == {"A", "C"}


def test_percentile_scores_single_asset_is_midpoint() -> None:
    assert percentile_scores({"A": 42.0}) == {"A": 50.0}


# ---------------------------------------------------------------- registry


def test_registry_builds_all_factors(params) -> None:
    factors = build_factors(params.factors)
    names = {f.name for f in factors}
    assert names == {"trend", "momentum", "volume", "volatility", "liquidity"}
