"""Shared fixtures: in-memory DB, config params, candle factories."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from alpha_engine.config.settings import (
    BacktestParams,
    ConcentrationParams,
    DatabaseParams,
    DataGateParams,
    DataQualityParams,
    FactorsParams,
    LiquidityFactorParams,
    LiquidityGateParams,
    MarketDataParams,
    MomentumFactorParams,
    Parameters,
    PegScreenParams,
    RegimeParams,
    RetryParams,
    RiskParams,
    ScoringParams,
    SignalParams,
    TrendFactorParams,
    UniverseParams,
    VolatilityFactorParams,
    VolumeFactorParams,
    WalkforwardParams,
)
from alpha_engine.database.models import Base
from alpha_engine.market_data.schemas import Candle

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _fresh_factory() -> sessionmaker:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@pytest.fixture()
def session() -> Session:
    """Fresh in-memory SQLite session per test."""
    with _fresh_factory()() as s:
        yield s


@pytest.fixture(scope="module")
def session_factory_module() -> sessionmaker:
    """Module-scoped database for studies too slow to rebuild per test.

    Sweeps and walk-forward studies each run dozens of backtests. Rebuilt
    per test they make the suite slow enough that it stops being run, and
    a suite that is not run protects nothing.
    """
    return _fresh_factory()


@pytest.fixture(scope="module")
def params_module() -> Parameters:
    """Module-scoped copy of the same deterministic parameters."""
    return make_params()


def make_params() -> Parameters:
    """Deterministic parameters independent of settings.yaml."""
    return Parameters(
        market_data=MarketDataParams(
            timeframes=["1d"],
            fetch_limit=1000,
            backfill_days={"1d": 30},
            requests_per_minute=1000,
            retry=RetryParams(
                max_attempts=1, backoff_base_seconds=0.01, backoff_max_seconds=0.02
            ),
        ),
        universe=UniverseParams(
            min_market_cap_usd=100_000_000,
            min_daily_volume_usd=10_000_000,
            min_listing_age_days=90,
            max_rank=300,
            quote_currencies=["USDT", "USD"],
            exclude_stablecoins=True,
            exclude_wrapped=True,
            blacklist=["USDT", "WBTC"],
        ),
        data_quality=DataQualityParams(
            max_gap_bars=3,
            max_abs_log_return=0.60,
            staleness_intervals=2,
            enforce_ohlc_invariants=True,
        ),
        database=DatabaseParams(upsert_chunk_size=1000),
        backtest=BacktestParams(
            initial_capital_usd=10_000,
            fee_bps_per_side=10,
            slippage_bps=5,
            risk_per_trade_fraction=0.01,
            max_position_fraction=0.25,
            max_holding_bars=30,
            annualization_days=365,
        ),
        walkforward=WalkforwardParams(train_bars=500, test_bars=125, step_bars=125),
        factors=FactorsParams(
            trend=TrendFactorParams(sma_short=20, sma_mid=50, sma_long=200),
            momentum=MomentumFactorParams(horizons=[30, 90], vol_lookback=30),
            volume=VolumeFactorParams(short_window=20, long_window=60),
            volatility=VolatilityFactorParams(lookback=30, annualization_days=365),
            liquidity=LiquidityFactorParams(window=30),
        ),
        peg_screen=PegScreenParams(
            enabled=True,
            lookback_bars=90,
            max_annualized_vol=0.15,
            peg_band_fraction=0.02,
            min_bars_within_band=0.90,
        ),
        scoring=ScoringParams(
            timeframe="1d",
            min_history_bars=210,
            weights={
                "trend": 0.25,
                "momentum": 0.25,
                "volume": 0.15,
                "volatility": 0.15,
                "liquidity": 0.20,
            },
        ),
        regime=RegimeParams(symbol="BTC", sma_fast=50, sma_slow=200),
        signals=SignalParams(
            top_n=5,
            min_composite={"bull": 70, "neutral": 80, "bear": 101},
            atr_period=14,
            stop_atr_mult=2.0,
            target_risk_reward=2.0,
            regime_confidence_mult={"bull": 1.0, "neutral": 0.85, "bear": 0.0},
            expected_holding_bars=20,
            watchlist_enabled=True,
            watchlist_top_n=5,
            watchlist_min_composite=70.0,
        ),
        liquidity_gate=LiquidityGateParams(
            enabled=True,
            lookback_bars=30,
            min_adv_usd=5_000_000,
            max_participation_fraction=0.01,
        ),
        concentration=ConcentrationParams(
            enabled=False,          # off by default in tests; enabled per-test
            lookback_bars=60,
            max_pairwise_correlation=0.85,
            max_average_correlation=0.75,
        ),
        data_gate=DataGateParams(enabled=True, lookback_bars=90, max_outlier_bars=2),
        risk=RiskParams(
            paper_capital_usd=10_000,
            risk_per_trade_fraction=0.01,
            max_position_fraction=0.25,
            max_concurrent_positions=5,
            max_total_exposure_fraction=0.80,
            max_holding_bars=30,
        ),
        strategies={},
    )


def make_candles(
    n: int,
    start: datetime = T0,
    step: timedelta = timedelta(days=1),
    price: float = 100.0,
    drift: float = 1.0,
) -> list[Candle]:
    """Build a clean synthetic candle series."""
    out: list[Candle] = []
    p = price
    for i in range(n):
        ts = start + step * i
        out.append(
            Candle(ts=ts, open=p, high=p * 1.02, low=p * 0.98, close=p * 1.001, volume=1_000.0)
        )
        p = p * 1.001 * (1 + (drift - 1) / max(n, 1))
    return out


@pytest.fixture()
def params() -> Parameters:
    """Deterministic parameters, fresh per test so mutation cannot leak."""
    return make_params()
