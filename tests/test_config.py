"""Config loading: the real settings.yaml must always be valid."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from alpha_engine.config.settings import Parameters, load_parameters

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_settings_yaml_loads_and_validates() -> None:
    params = load_parameters(REPO_ROOT / "config" / "settings.yaml")
    assert params.universe.max_rank >= 1
    assert params.data_quality.max_abs_log_return > 0
    assert "1d" in params.market_data.backfill_days
    assert params.backtest.risk_per_trade_fraction <= 0.1
    assert "ma_cross" in params.strategies
    assert params.factors.trend.sma_short < params.factors.trend.sma_long
    assert set(params.scoring.weights) == {
        "trend", "momentum", "volume", "volatility", "liquidity"
    }
    assert params.regime.sma_fast < params.regime.sma_slow
    assert params.signals.min_composite["bear"] > 100  # bear = no longs
    assert params.risk.max_concurrent_positions >= 1
    # gates must be armed in the shipped config, not silently off
    assert params.peg_screen.enabled
    assert params.liquidity_gate.enabled
    assert params.data_gate.enabled
    assert params.liquidity_gate.max_participation_fraction <= 0.05


def test_invalid_parameters_rejected() -> None:
    with pytest.raises(ValidationError):
        Parameters.model_validate({"market_data": {}, "universe": {}, "data_quality": {}, "database": {}})
