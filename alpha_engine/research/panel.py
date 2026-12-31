"""Point-in-time reconstruction of what the model would have said.

The live scoring engine answers "what does the model think today?". To
validate the model we need "what would it have thought on every day in
history?" — and the answer must be free of information the model could
not have had at the time.

Three properties make this reconstruction honest:

1. **Factors are already point-in-time.** Every factor uses rolling and
   shift operations only, proven by ``test_no_lookahead_invariance``.
   Computing the full series and reading row *t* gives exactly the value
   that would have been produced on day *t*.

2. **Cross-sectional ranks are recomputed per date** across only the
   assets eligible on that date. A percentile is meaningless unless the
   comparison set is the one that actually existed.

3. **Survivorship is reduced, not eliminated.** The panel includes
   assets that have since left the universe (``is_active = False``),
   because their history is retained. It cannot include assets delisted
   before ingestion began — the exchange no longer lists them, so that
   data was never obtainable. This residual bias is documented rather
   than hidden, and it biases results *optimistically*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_engine.backtesting.data import load_bars
from alpha_engine.config import Parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.database.models import Asset
from alpha_engine.factors.registry import build_factors
from alpha_engine.signals.rules import turned_over

log = get_logger(__name__)


class ScorePanel(BaseModel):
    """Point-in-time model output across the whole history."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    composite: pd.DataFrame          # index ts, columns symbol, values 0-100
    rank: pd.DataFrame               # 1 = best on that date
    factor_scores: dict[str, pd.DataFrame]   # factor -> percentile panel
    factor_raw: dict[str, pd.DataFrame]      # factor -> raw value panel
    close: pd.DataFrame              # aligned close prices
    bars: dict[str, pd.DataFrame]    # symbol -> full OHLCV, ts-indexed
    regime: pd.Series                # regime label per date
    n_eligible: pd.Series            # universe breadth per date


# ----------------------------------------------------------------------


def _rolling_peg_mask(close: pd.Series, params) -> tuple[pd.Series, pd.Series]:
    """Point-in-time peg detection, vectorized.

    Mirrors ``peg_screen.is_pegged`` but evaluated at every date using
    only trailing data.

    Returns:
        (pegged, evaluable). ``evaluable`` is False during warmup, when
        the screen has too little history to have an opinion. Live, this
        never matters because ``min_history_bars`` (210) far exceeds the
        peg lookback (90) — but in a panel it does, and treating "not yet
        evaluable" as "not pegged" would let stablecoins into the early
        history and contaminate the validation.
    """
    w = params.lookback_bars
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(w).std() * np.sqrt(365)
    median = close.rolling(w).median()
    # Mask the median's own warmup to NaN before averaging. Leaving those
    # rows as False would drag the band fraction down and make a pegged
    # asset look unpegged for its first ~2 windows — a bug caught by
    # test_pegged_asset_excluded_from_panel.
    within = (
        ((close / median - 1.0).abs() <= params.peg_band_fraction)
        .astype(float)
        .where(median.notna())
    )
    band_fraction = within.rolling(w).mean()
    evaluable = vol.notna() & band_fraction.notna()
    pegged = (vol < params.max_annualized_vol) & (
        band_fraction >= params.min_bars_within_band
    )
    return pegged, evaluable


def _rolling_outlier_mask(close: pd.Series, gate, quality) -> pd.Series:
    """Point-in-time data-integrity failure. True means 'too damaged'."""
    log_ret = np.log(close / close.shift(1)).abs()
    breaches = (log_ret > quality.max_abs_log_return).rolling(
        gate.lookback_bars
    ).sum()
    return breaches > gate.max_outlier_bars


def regime_series(btc_close: pd.Series, params) -> pd.Series:
    """Regime label per date from Bitcoin structure, point-in-time."""
    fast = btc_close.rolling(params.sma_fast).mean()
    slow = btc_close.rolling(params.sma_slow).mean()
    out = pd.Series("neutral", index=btc_close.index, dtype=object)
    out[(btc_close > slow) & (fast > slow)] = "bull"
    out[(btc_close < slow) & (fast < slow)] = "bear"
    out[slow.isna()] = "unknown"
    return out


def short_scores(panel: ScorePanel, params: Parameters) -> pd.DataFrame:
    """The live short score for every coin on every date.

    Same arithmetic as ``rules.side_score``: each factor is reversed unless
    it is listed in ``shorts.shared_factors``, then weighted as usual.
    """
    index, columns = panel.composite.index, panel.composite.columns
    total = pd.DataFrame(0.0, index=index, columns=columns)
    weight = pd.DataFrame(0.0, index=index, columns=columns)
    for name, scores in panel.factor_scores.items():
        w = params.scoring.weights.get(name, 0.0)
        aligned = scores.reindex(index=index, columns=columns)
        value = 100.0 - aligned if turned_over(name, params) else aligned
        total += value.fillna(0.0) * w
        weight += aligned.notna().astype(float) * w
    return (total / weight.replace(0.0, np.nan)).where(panel.composite.notna())


def tradeable_mask(panel: ScorePanel, params: Parameters) -> pd.DataFrame:
    """True where a coin passed the live liquidity gate on that date."""
    gate = params.liquidity_gate
    index, columns = panel.composite.index, panel.composite.columns
    if not gate.enabled:
        return pd.DataFrame(True, index=index, columns=columns)
    traded = {
        symbol: (panel.bars[symbol]["close"] * panel.bars[symbol]["volume"])
        .rolling(gate.lookback_bars)
        .mean()
        for symbol in columns
    }
    return pd.DataFrame(traded).reindex(index=index, columns=columns) >= gate.min_adv_usd


# ----------------------------------------------------------------------


def build_score_panel(
    session: Session,
    params: Parameters,
    timeframe: str | None = None,
    min_universe: int = 5,
) -> ScorePanel:
    """Reconstruct composite scores for every asset on every date.

    Args:
        session: Open DB session.
        params: Full configuration.
        timeframe: Bar timeframe; defaults to ``scoring.timeframe``.
        min_universe: Dates with fewer eligible assets than this produce
            no scores — a percentile across three names is noise.

    Returns:
        Populated :class:`ScorePanel`.
    """
    tf = timeframe or params.scoring.timeframe
    factors = build_factors(params.factors)

    # Every asset with stored history, INCLUDING deactivated ones.
    all_assets = list(session.scalars(select(Asset)))
    raw_by_factor: dict[str, dict[str, pd.Series]] = {f.name: {} for f in factors}
    closes: dict[str, pd.Series] = {}
    bars_by_symbol: dict[str, pd.DataFrame] = {}
    eligible_by_symbol: dict[str, pd.Series] = {}

    for asset in all_assets:
        try:
            df = load_bars(session, asset.symbol, tf)
        except ValueError:
            continue
        if len(df) < params.scoring.min_history_bars:
            continue

        series = df.set_index("ts")
        close = series["close"]
        closes[asset.symbol] = close
        bars_by_symbol[asset.symbol] = series

        # Point-in-time eligibility, matching the live scoring gates.
        bar_number = pd.Series(range(1, len(close) + 1), index=close.index)
        has_history = bar_number >= params.scoring.min_history_bars
        age_days = (close.index - close.index[0]).days
        old_enough = pd.Series(
            age_days >= params.universe.min_listing_age_days, index=close.index
        )
        pegged, peg_known = _rolling_peg_mask(close, params.peg_screen)
        clean = ~_rolling_outlier_mask(close, params.data_gate, params.data_quality)
        eligible_by_symbol[asset.symbol] = (
            has_history & old_enough & peg_known & ~pegged & clean
        )

        for factor in factors:
            raw_by_factor[factor.name][asset.symbol] = factor.compute(
                series.reset_index()
            ).set_axis(close.index)

    if not closes:
        raise ValueError("no assets with sufficient history — run `alpha ingest`")

    close_panel = pd.DataFrame(closes).sort_index()
    eligible = pd.DataFrame(eligible_by_symbol).reindex(close_panel.index).fillna(False)

    # ---- per-factor cross-sectional percentiles ----------------------
    factor_raw_panels: dict[str, pd.DataFrame] = {}
    factor_score_panels: dict[str, pd.DataFrame] = {}
    for factor in factors:
        raw = pd.DataFrame(raw_by_factor[factor.name]).reindex(close_panel.index)
        raw = raw.where(eligible)          # ineligible assets do not compete
        factor_raw_panels[factor.name] = raw
        # rank(pct=True) is the vectorized equivalent of percentile_scores,
        # including average ranks for ties.
        pct = raw.rank(axis=1, pct=True, ascending=factor.higher_is_better)
        factor_score_panels[factor.name] = pct * 100.0

    # ---- weighted composite with per-asset renormalization -----------
    weights = params.scoring.weights
    weighted_sum = pd.DataFrame(0.0, index=close_panel.index, columns=close_panel.columns)
    weight_total = pd.DataFrame(0.0, index=close_panel.index, columns=close_panel.columns)
    for name, panel in factor_score_panels.items():
        w = weights.get(name, 0.0)
        if w <= 0:
            continue
        present = panel.notna()
        weighted_sum += panel.fillna(0.0) * w
        weight_total += present.astype(float) * w

    composite = (weighted_sum / weight_total.replace(0.0, np.nan)).where(eligible)

    n_eligible = composite.notna().sum(axis=1)
    composite = composite.where(n_eligible >= min_universe, other=np.nan)
    rank = composite.rank(axis=1, ascending=False, method="min")

    btc = closes.get(params.regime.symbol)
    if btc is None:
        raise ValueError(f"regime symbol {params.regime.symbol} has no stored history")
    regime = regime_series(btc, params.regime).reindex(close_panel.index).ffill()

    log.info(
        "score panel: %d dates x %d assets, median breadth %.0f",
        len(composite), composite.shape[1], n_eligible.median(),
    )
    return ScorePanel(
        composite=composite,
        rank=rank,
        factor_scores=factor_score_panels,
        factor_raw=factor_raw_panels,
        close=close_panel,
        bars=bars_by_symbol,
        regime=regime,
        n_eligible=n_eligible,
    )
