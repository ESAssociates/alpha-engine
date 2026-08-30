"""Signal generation: scan result -> qualified trade cards.

Qualification gates, in order:
    1. Regime gate — the composite threshold depends on the BTC regime,
       and a bear regime disqualifies all longs (threshold > 100).
    2. Rank gate — only the top_n by composite are considered.
    3. Geometry gate — a valid ATR stop below entry must exist.
    4. Risk gate — the position sizer must return a tradeable size.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from alpha_engine.backtesting.data import load_bars
from alpha_engine.backtesting.strategy import atr, is_usable_atr
from alpha_engine.config import Parameters, get_parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.risk.liquidity_gate import check_capacity
from alpha_engine.risk.sizing import size_position
from alpha_engine.scoring.schemas import ScanResult
from alpha_engine.signals.schemas import TradeSignal

log = get_logger(__name__)


class SignalGenerator:
    """Turns the ranked scoreboard into fully-specified trade cards."""

    def __init__(self, params: Parameters | None = None) -> None:
        self._params = params or get_parameters()

    def generate(self, session: Session, scan: ScanResult) -> list[TradeSignal]:
        """Produce actionable signals from a completed scan."""
        sig = self._params.signals
        regime = scan.regime.regime.value
        threshold = sig.min_composite[regime]

        signals = self._build(
            session, scan, threshold, sig.top_n, actionable=True
        )
        log.info("signals: %d qualified of %d scored (regime=%s)",
                 len(signals), len(scan.scores), regime)
        return signals

    # ------------------------------------------------------------------
    def watchlist(
        self, session: Session, scan: ScanResult, n_signals: int = 0
    ) -> list[TradeSignal]:
        """Near-miss candidates, published in EVERY regime.

        Two different blocks produce an empty signal list, and the user
        must be able to tell them apart:

        - the REGIME gate (bear) refuses all longs regardless of score;
        - the SCORE threshold simply was not reached.

        In both cases this returns the strongest candidates that fell
        short, marked non-actionable, with the shortfall stated. Silence
        then only ever means "the system did not run", which is exactly
        the signal a missed cycle should send.

        Returns empty when actionable signals already exist — then the
        signals are the answer and near-misses are noise.
        """
        sig = self._params.signals
        if not sig.watchlist_enabled or n_signals > 0:
            return []

        regime = scan.regime.regime.value
        threshold = sig.min_composite[regime]
        if threshold > 100:
            # Regime blocks everything; the absolute floor governs.
            cutoff = sig.watchlist_min_composite
            why = f"{regime.upper()} regime blocks new longs"
        else:
            cutoff = max(
                sig.watchlist_min_composite,
                threshold - sig.watchlist_near_miss_margin,
            )
            why = f"below the {threshold:.0f} score threshold for {regime.upper()}"

        entries = self._build(
            session, scan, cutoff, sig.watchlist_top_n, actionable=False, block_reason=why
        )
        log.info("watchlist: %d near-miss candidate(s) — %s", len(entries), why)
        return entries

    # ------------------------------------------------------------------
    def _build(
        self,
        session: Session,
        scan: ScanResult,
        threshold: float,
        top_n: int,
        actionable: bool,
        block_reason: str = "",
    ) -> list[TradeSignal]:
        """Shared construction path for signals and watchlist entries."""
        sig = self._params.signals
        risk = self._params.risk
        regime = scan.regime.regime.value
        confidence_mult = sig.regime_confidence_mult[regime] if actionable else 0.0

        out: list[TradeSignal] = []
        for score in scan.scores[:top_n]:
            if score.composite < threshold:
                continue

            df = load_bars(session, score.symbol, scan.timeframe)
            entry = float(df["close"].iloc[-1])
            bar_atr = atr(df, sig.atr_period)
            if not is_usable_atr(bar_atr):
                log.debug("%s: no valid ATR, skipped", score.symbol)
                continue

            stop = entry - sig.stop_atr_mult * bar_atr
            if stop <= 0:
                log.debug("%s: stop below zero, skipped", score.symbol)
                continue
            target = entry + sig.target_risk_reward * (entry - stop)

            sized = size_position(entry, stop, risk.paper_capital_usd, risk)
            if sized is None or sized.size_usd <= 0:
                continue

            # Capacity gate: can this actually be traded at this size?
            allowed, capped_usd, capacity_note = check_capacity(
                df, sized.size_usd, self._params.liquidity_gate
            )
            if not allowed:
                log.info("%s rejected — %s", score.symbol, capacity_note)
                continue
            size_usd = capped_usd

            top_factors = sorted(
                score.factor_scores.items(), key=lambda kv: kv[1], reverse=True
            )[:3]
            reasoning = [
                f"Composite {score.composite:.0f} (rank {score.rank}) in "
                f"{regime.upper()} regime (threshold {threshold:.0f})",
                *[f"{name} score {value:.0f}/100" for name, value in top_factors],
                f"Stop = entry - {sig.stop_atr_mult} x ATR({sig.atr_period}); "
                f"target at {sig.target_risk_reward}R",
            ]
            if capacity_note:
                reasoning.append(capacity_note)
            if not actionable:
                shortfall = sig.min_composite[regime] - score.composite
                gap = (
                    f" (short by {shortfall:.0f} points)"
                    if 0 < shortfall <= 100
                    else ""
                )
                reasoning.insert(
                    0,
                    f"WATCHLIST ONLY — {block_reason}{gap}. Not a trade; "
                    f"tracked so the gate can be judged on what it declined.",
                )

            out.append(
                TradeSignal(
                    symbol=score.symbol,
                    created_at=datetime.now(timezone.utc),
                    regime=regime,
                    entry_price=entry,
                    stop_price=stop,
                    target_price=target,
                    risk_reward=sig.target_risk_reward,
                    composite_score=score.composite,
                    confidence=round(score.composite / 100 * confidence_mult, 3),
                    position_size_usd=size_usd,
                    position_fraction=size_usd / risk.paper_capital_usd,
                    expected_holding_bars=sig.expected_holding_bars,
                    reasoning=reasoning,
                    actionable=actionable,
                )
            )
        return out
