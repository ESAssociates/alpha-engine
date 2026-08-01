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
from alpha_engine.backtesting.strategy import atr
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
    def watchlist(self, session: Session, scan: ScanResult) -> list[TradeSignal]:
        """Candidates blocked ONLY by the regime gate.

        A risk-off regime is not a reason to stop researching. These
        entries carry full analysis, are marked non-actionable, and exist
        so the buy list is ready when conditions change — and so the gate
        itself can later be evaluated against what it declined.

        Returns an empty list when the regime already permits trading
        (then the real signals are the answer).
        """
        sig = self._params.signals
        if not sig.watchlist_enabled:
            return []
        regime = scan.regime.regime.value
        if sig.min_composite[regime] <= 100:
            return []  # regime is not blocking; nothing to shadow

        entries = self._build(
            session, scan, sig.watchlist_min_composite,
            sig.watchlist_top_n, actionable=False,
        )
        log.info("watchlist: %d candidates held back by %s regime",
                 len(entries), regime.upper())
        return entries

    # ------------------------------------------------------------------
    def _build(
        self,
        session: Session,
        scan: ScanResult,
        threshold: float,
        top_n: int,
        actionable: bool,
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
            if not bar_atr or bar_atr <= 0:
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
                reasoning.insert(
                    0,
                    f"WATCHLIST ONLY — {regime.upper()} regime blocks new longs. "
                    f"Not a trade; tracked to test the gate.",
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
