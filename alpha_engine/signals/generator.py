"""Signal generation: scan result -> qualified trade cards.

Qualification gates, in order:
    1. Regime gate — the score limit depends on the BTC regime, and a
       bear regime disqualifies all longs (threshold > 100).
    2. Rank gate — only the top_n are considered, ranked by how good a
       candidate each coin is for that direction (see ``rules``).
    3. Geometry gate — a valid ATR stop and target must exist.
    4. Risk gate — the position sizer must return a tradeable size.

Shorts are produced only when ``shorts.enabled`` is set, and only ever
reach the paper ledger. The caller may say which coins cannot be shorted where
the owner trades; those are passed over before places are given out.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy.orm import Session

from alpha_engine.backtesting.data import load_bars
from alpha_engine.backtesting.strategy import atr, is_usable_atr
from alpha_engine.config import Parameters, get_parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.core.side import Side
from alpha_engine.risk.liquidity_gate import check_capacity
from alpha_engine.risk.sizing import size_position
from alpha_engine.scoring.schemas import AssetScore, ScanResult
from alpha_engine.signals.rules import (
    EntryRule,
    entry_rule,
    side_score,
    trade_levels,
    turned_over,
)
from alpha_engine.signals.schemas import TradeSignal

log = get_logger(__name__)

#: Why a coin cannot be shorted, or "" when it can.
Objection = Callable[[str], str]


def _no_objection(symbol: str) -> str:
    return ""


class SignalGenerator:
    """Turns the ranked scoreboard into fully-specified trade cards."""

    def __init__(self, params: Parameters | None = None) -> None:
        self._params = params or get_parameters()
        #: (symbol, reason) for coins weak enough to short in the last call
        #: that were passed over because they cannot be shorted.
        self.last_passed_over: list[tuple[str, str]] = []

    def generate(
        self, session: Session, scan: ScanResult, cannot_short: Objection = _no_objection
    ) -> list[TradeSignal]:
        """Produce actionable signals from a completed scan: buys, then shorts."""
        self.last_passed_over = []
        signals = self._build(
            session, scan, entry_rule(self._params, Side.LONG), actionable=True
        )
        if self._params.shorts.enabled:
            signals += self._build(
                session, scan, entry_rule(self._params, Side.SHORT), actionable=True,
                objection=cannot_short,
            )
        log.info("signals: %d qualified of %d scored (regime=%s)",
                 len(signals), len(scan.scores), scan.regime.regime.value)
        return signals

    # ------------------------------------------------------------------
    def why_no_buys(self, scan: ScanResult) -> str:
        """One plain sentence explaining a cycle that produced no buy.

        "signals: 0" is true and useless. The owner asked why nothing was
        being bought while the message already said BEAR, so the message
        has to say it in words, including what would change it.
        """
        rule = entry_rule(self._params, Side.LONG)
        market = scan.regime
        if rule.blocked_in(market.regime.value):
            days = self._params.regime.sma_slow
            return (
                f"the market is falling. Bitcoin's last daily close was "
                f"{market.close:,.0f}, below its {days}-day average of "
                f"{market.sma_slow:,.0f}. Buying can start again once it closes above "
                f"that average."
            )
        if not scan.scores:
            return "no coin could be scored"
        best = scan.scores[0]
        needed = rule.limits[market.regime.value]
        if best.composite < needed:
            return (
                f"no coin is strong enough. The best is {best.symbol} with a score of "
                f"{best.composite:.0f}, and this market needs {needed:.0f}."
            )
        return "a coin scored high enough but failed a safety check (size or liquidity)."

    # ------------------------------------------------------------------
    def why_no_shorts(
        self, session: Session, scan: ScanResult, cannot_short: Objection = _no_objection
    ) -> str:
        """The same sentence for the short-selling test."""
        rule = entry_rule(self._params, Side.SHORT)
        regime = scan.regime.regime.value
        if rule.blocked_in(regime):
            return "the market is rising, and shorts are only tried when it is not."
        for score, points in self._ranked(scan, Side.SHORT):
            bars = load_bars(session, score.symbol, scan.timeframe)
            if self._tradeable(bars) and not cannot_short(score.symbol):
                return (
                    f"no coin is weak enough. The closest is {score.symbol} with a short "
                    f"score of {points:.0f}, and this market needs {rule.limits[regime]:.0f}."
                )
        return "no coin that is traded enough can be shorted."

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

        rule = EntryRule(Side.LONG, sig.watchlist_top_n, {regime: cutoff})
        entries = self._build(session, scan, rule, actionable=False, block_reason=why)
        log.info("watchlist: %d near-miss candidate(s) — %s", len(entries), why)
        return entries

    # ------------------------------------------------------------------
    def _ranked(self, scan: ScanResult, side: Side) -> list[tuple[AssetScore, float]]:
        """Every scored coin with its score for this side, best first."""
        scored = [(s, side_score(s, self._params, side)) for s in scan.scores]
        return sorted(scored, key=lambda pair: pair[1], reverse=True)

    def _tradeable(self, df: pd.DataFrame) -> bool:
        """Does this coin trade enough to be opened at any size?"""
        allowed, _, _ = check_capacity(df, 0.0, self._params.liquidity_gate)
        return allowed

    # ------------------------------------------------------------------
    def _build(
        self,
        session: Session,
        scan: ScanResult,
        rule: EntryRule,
        actionable: bool,
        block_reason: str = "",
        objection: Objection = _no_objection,
    ) -> list[TradeSignal]:
        """Shared construction path for signals and watchlist entries."""
        sig = self._params.signals
        risk = self._params.risk
        side = rule.side
        regime = scan.regime.regime.value
        # A short claims no confidence at all: nothing measured so far
        # supports a number, and printing one would suggest otherwise.
        confidence_mult = (
            sig.regime_confidence_mult[regime] if actionable and side is Side.LONG else 0.0
        )

        out: list[TradeSignal] = []
        places = rule.top_n
        for score, points in self._ranked(scan, side):
            # Best first, so the first one that falls short ends the search.
            if places == 0 or not rule.allows(points, regime):
                break

            df = load_bars(session, score.symbol, scan.timeframe)
            if rule.tradeable_only and not self._tradeable(df):
                log.debug("%s: too thin to %s, skipped", score.symbol, side.value)
                continue
            if problem := objection(score.symbol):
                log.info("%s: %s, passed over", score.symbol, problem)
                self.last_passed_over.append((score.symbol, problem))
                continue
            places -= 1
            entry = float(df["close"].iloc[-1])
            bar_atr = atr(df, sig.atr_period)
            if not is_usable_atr(bar_atr):
                log.debug("%s: no valid ATR, skipped", score.symbol)
                continue

            levels = trade_levels(
                side, entry, bar_atr, sig.stop_atr_mult, sig.target_risk_reward
            )
            if levels is None:
                log.debug("%s: stop or target at or below zero, skipped", score.symbol)
                continue
            stop, target = levels

            sized = size_position(entry, stop, risk.paper_capital_usd, risk, side)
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

            reasoning = self._reasons(score, points, regime, rule)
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
                    side=side,
                    created_at=datetime.now(timezone.utc),
                    regime=regime,
                    entry_price=entry,
                    stop_price=stop,
                    target_price=target,
                    risk_reward=sig.target_risk_reward,
                    composite_score=points,
                    confidence=round(points / 100 * confidence_mult, 3),
                    position_size_usd=size_usd,
                    position_fraction=size_usd / risk.paper_capital_usd,
                    expected_holding_bars=sig.expected_holding_bars,
                    reasoning=reasoning,
                    actionable=actionable,
                )
            )
        return out

    # ------------------------------------------------------------------
    def _reasons(
        self, score: AssetScore, points: float, regime: str, rule: EntryRule
    ) -> list[str]:
        """Why this coin qualified, strongest evidence for THIS side first."""
        sig = self._params.signals
        limit = rule.limits[regime]
        shape = f"{sig.stop_atr_mult} x ATR({sig.atr_period}); target at {sig.target_risk_reward}R"
        if rule.side is Side.LONG:
            top = sorted(score.factor_scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
            return [
                f"Composite {points:.0f} (rank {score.rank}) in "
                f"{regime.upper()} regime (threshold {limit:.0f})",
                *[f"{name} score {value:.0f}/100" for name, value in top],
                f"Stop = entry - {shape}",
            ]
        weak = {k: v for k, v in score.factor_scores.items() if turned_over(k, self._params)}
        kept = {k: v for k, v in score.factor_scores.items() if k not in weak}
        return [
            f"Short score {points:.0f} of 100 in {regime.upper()} regime (needs {limit:.0f})",
            *[
                f"{name} score {value:.0f}/100 (low is good for a short)"
                for name, value in sorted(weak.items(), key=lambda kv: kv[1])[:3]
            ],
            *[f"{name} score {value:.0f}/100 (high is good for a short)"
              for name, value in kept.items()],
            f"Stop = entry + {shape}",
        ]
