"""Universe scoring engine.

For every active asset with sufficient history:
    1. compute each factor's latest raw value,
    2. convert raw values to 0-100 cross-sectional percentile scores,
    3. combine into a weighted composite (weights renormalized over the
       factors actually present for that asset),
    4. rank, persist snapshots, and return the full breakdown.

The BTC regime is classified once per scan and attached to every
snapshot — signals in Phase 6 read it as their master gate.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy.orm import Session

from alpha_engine.backtesting.data import load_bars
from alpha_engine.config import Parameters, get_parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.database.models import ScoreSnapshot
from alpha_engine.database.repository import get_active_assets
from alpha_engine.factors.normalize import percentile_scores
from alpha_engine.factors.registry import build_factors
from alpha_engine.market_data.data_gate import check_integrity
from alpha_engine.market_data.peg_screen import is_pegged
from alpha_engine.scoring.regime import classify_regime
from alpha_engine.scoring.schemas import AssetScore, ScanResult
from alpha_engine.scoring.strategy_helpers import weighted_composite

log = get_logger(__name__)


def _listing_age_days(df: pd.DataFrame) -> int:
    """Age in days implied by the earliest stored bar.

    Derived from data we already hold rather than an extra API call, so
    it costs nothing and works identically on every exchange. Note this
    measures *price history available*, which is the quantity that
    actually matters for factor reliability — a token listed years ago
    but only recently traded on our exchange is, for research purposes,
    genuinely young.
    """
    first = df["ts"].iloc[0]
    if first.tzinfo is None:
        first = first.tz_localize("UTC")
    return int((datetime.now(timezone.utc) - first).days)


class ScoringEngine:
    """Computes the ranked universe scoreboard from stored data."""

    def __init__(self, params: Parameters | None = None) -> None:
        self._params = params or get_parameters()

    def scan(self, session: Session, persist: bool = True) -> ScanResult:
        """Run one full universe scan.

        Args:
            session: Open DB session.
            persist: Write ScoreSnapshot rows (disable in research loops).
        """
        p = self._params
        scoring = p.scoring
        factors = build_factors(p.factors)

        # ---- regime from the reference asset ---------------------------
        btc_df = load_bars(session, p.regime.symbol, scoring.timeframe)
        regime_state = classify_regime(btc_df, p.regime)

        # ---- factor raw values per asset -------------------------------
        raw_by_factor: dict[str, dict[str, float]] = {f.name: {} for f in factors}
        raw_by_symbol: dict[str, dict[str, float]] = {}
        skipped: dict[str, str] = {}

        for asset in get_active_assets(session):
            symbol = asset.symbol
            try:
                df = load_bars(session, symbol, scoring.timeframe)
            except ValueError:
                skipped[symbol] = "no stored bars"
                continue
            if len(df) < scoring.min_history_bars:
                skipped[symbol] = f"history {len(df)} < {scoring.min_history_bars} bars"
                continue
            age_days = _listing_age_days(df)
            if age_days < p.universe.min_listing_age_days:
                skipped[symbol] = (
                    f"listing age {age_days}d < {p.universe.min_listing_age_days}d minimum"
                )
                continue
            pegged, reason = is_pegged(df, p.peg_screen)
            if pegged and symbol != p.regime.symbol:
                skipped[symbol] = reason
                log.info("%s excluded — %s", symbol, reason)
                continue
            clean, why = check_integrity(df, p.data_gate, p.data_quality)
            if not clean:
                skipped[symbol] = why
                log.info("%s excluded — %s", symbol, why)
                continue
            raw_by_symbol[symbol] = {}
            for factor in factors:
                value = factor.latest(df)
                raw_by_factor[factor.name][symbol] = value
                raw_by_symbol[symbol][factor.name] = value

        # ---- cross-sectional percentile scores -------------------------
        scores_by_factor = {
            f.name: percentile_scores(raw_by_factor[f.name], f.higher_is_better)
            for f in factors
        }

        # ---- weighted composite per asset ------------------------------
        results: list[AssetScore] = []
        for symbol, raw in raw_by_symbol.items():
            factor_scores = {
                name: scores[symbol]
                for name, scores in scores_by_factor.items()
                if symbol in scores
            }
            if not factor_scores:
                skipped[symbol] = "no computable factors"
                continue
            composite = weighted_composite(factor_scores, scoring.weights)
            results.append(
                AssetScore(
                    symbol=symbol,
                    composite=composite,
                    factor_scores=factor_scores,
                    factor_raw={k: v for k, v in raw.items() if not math.isnan(v)},
                )
            )

        results.sort(key=lambda s: s.composite, reverse=True)
        for i, score in enumerate(results):
            score.rank = i + 1

        as_of = datetime.now(timezone.utc)
        if persist:
            self._persist(session, results, as_of, regime_state.regime.value)

        log.info(
            "scan complete: %d scored, %d skipped, regime=%s",
            len(results),
            len(skipped),
            regime_state.regime.value,
        )
        return ScanResult(
            as_of=as_of,
            timeframe=scoring.timeframe,
            regime=regime_state,
            scores=results,
            skipped=skipped,
        )

    # ------------------------------------------------------------------
    def _persist(
        self,
        session: Session,
        results: list[AssetScore],
        as_of: datetime,
        regime: str,
    ) -> None:
        """Write one ScoreSnapshot row per scored asset."""
        symbol_to_id = {a.symbol: a.id for a in get_active_assets(session)}
        for score in results:
            asset_id = symbol_to_id.get(score.symbol)
            if asset_id is None:
                continue
            session.add(
                ScoreSnapshot(
                    asset_id=asset_id,
                    as_of=as_of,
                    timeframe=self._params.scoring.timeframe,
                    composite=score.composite,
                    rank=score.rank,
                    factor_scores_json=json.dumps(score.factor_scores),
                    factor_raw_json=json.dumps(score.factor_raw),
                    regime=regime,
                )
            )
        session.commit()
