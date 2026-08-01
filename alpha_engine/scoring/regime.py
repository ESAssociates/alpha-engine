"""Bitcoin regime classification.

Most altcoins are high-beta expressions of Bitcoin. When BTC is below its
long moving average and the fast average confirms, long setups in alts
have historically had materially worse expectancy — so the regime is the
single most important context any signal carries.

Rules (all thresholds from config):
    BULL     close > SMA_slow  and  SMA_fast > SMA_slow
    BEAR     close < SMA_slow  and  SMA_fast < SMA_slow
    NEUTRAL  anything else (transition states)
"""

from __future__ import annotations

import pandas as pd

from alpha_engine.config.settings import RegimeParams
from alpha_engine.core.exceptions import DataQualityError
from alpha_engine.scoring.schemas import Regime, RegimeState


def classify_regime(df: pd.DataFrame, params: RegimeParams) -> RegimeState:
    """Classify the market regime from the reference asset's daily bars.

    Args:
        df: OHLCV frame for the regime symbol (BTC), ascending.
        params: SMA periods.

    Raises:
        DataQualityError: If there is not enough history for the slow SMA.
    """
    if len(df) < params.sma_slow:
        raise DataQualityError(
            f"regime needs >= {params.sma_slow} bars, have {len(df)}"
        )

    close = float(df["close"].iloc[-1])
    sma_fast = float(df["close"].rolling(params.sma_fast).mean().iloc[-1])
    sma_slow = float(df["close"].rolling(params.sma_slow).mean().iloc[-1])

    if close > sma_slow and sma_fast > sma_slow:
        regime = Regime.BULL
    elif close < sma_slow and sma_fast < sma_slow:
        regime = Regime.BEAR
    else:
        regime = Regime.NEUTRAL

    return RegimeState(
        regime=regime,
        close=close,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        as_of=df["ts"].iloc[-1],
    )
