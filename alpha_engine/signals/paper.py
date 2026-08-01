"""Paper-trading ledger: signals become tracked simulated positions.

Exit rules are IDENTICAL to the backtest engine's, deliberately:
stop first on ambiguous bars, then target, then time stop. A ledger
managed more optimistically than the backtester would make live results
incomparable to research results, which defeats its purpose.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_engine.backtesting.data import load_bars
from alpha_engine.config import Parameters, get_parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.database.models import Asset, PaperTrade
from alpha_engine.risk.sizing import portfolio_capacity
from alpha_engine.signals.schemas import TradeSignal

log = get_logger(__name__)


class PaperTrader:
    """Opens and manages simulated positions from signals."""

    def __init__(self, params: Parameters | None = None) -> None:
        self._params = params or get_parameters()

    # ------------------------------------------------------------------
    def open_positions(self, session: Session) -> list[PaperTrade]:
        """All currently open paper trades."""
        return list(
            session.scalars(select(PaperTrade).where(PaperTrade.status == "open"))
        )

    # ------------------------------------------------------------------
    def open_from_signals(
        self, session: Session, signals: list[TradeSignal]
    ) -> list[PaperTrade]:
        """Open paper positions for signals that pass portfolio limits.

        Dedupe rule: at most one open position per asset — a fresh signal
        for an already-open symbol is recorded nowhere (the original
        thesis is still being tested).
        """
        risk = self._params.risk
        opened: list[PaperTrade] = []
        current = self.open_positions(session)
        open_symbols = {
            session.get(Asset, t.asset_id).symbol for t in current
        }
        exposure = sum(t.size_usd for t in current)

        for signal in signals:
            if not signal.actionable:
                # Watchlist entries are analysis, not trades. Guarding here
                # as well as at the call site: a non-actionable idea must
                # never reach the ledger by any path.
                continue
            if signal.symbol in open_symbols:
                log.info("%s: position already open, signal skipped", signal.symbol)
                continue
            allowed, reason = portfolio_capacity(
                len(current) + len(opened), exposure, risk.paper_capital_usd, risk
            )
            if not allowed:
                log.info("%s: %s — signal skipped", signal.symbol, reason)
                continue

            asset = session.scalar(select(Asset).where(Asset.symbol == signal.symbol))
            if asset is None:
                continue
            trade = PaperTrade(
                asset_id=asset.id,
                opened_at=signal.created_at,
                entry_price=signal.entry_price,
                stop_price=signal.stop_price,
                target_price=signal.target_price,
                quantity=signal.position_size_usd / signal.entry_price,
                size_usd=signal.position_size_usd,
                regime_at_entry=signal.regime,
                composite_at_entry=signal.composite_score,
                confidence=signal.confidence,
                reasoning="\n".join(signal.reasoning),
            )
            session.add(trade)
            opened.append(trade)
            exposure += trade.size_usd
            open_symbols.add(signal.symbol)

        session.commit()
        if opened:
            log.info("paper: opened %d position(s)", len(opened))
        return opened

    # ------------------------------------------------------------------
    def update(self, session: Session, timeframe: str | None = None) -> list[PaperTrade]:
        """Manage all open positions against bars newer than entry.

        Applies, per new bar in order: stop (low touches), target (high
        touches), time stop. Returns positions closed by this update.
        """
        tf = timeframe or self._params.scoring.timeframe
        max_hold = self._params.risk.max_holding_bars
        closed: list[PaperTrade] = []

        for trade in self.open_positions(session):
            asset = session.get(Asset, trade.asset_id)
            try:
                df = load_bars(session, asset.symbol, tf)
            except ValueError:
                continue
            opened_at = trade.opened_at
            if opened_at.tzinfo is None:  # sqlite drops tzinfo; stored as UTC
                opened_at = opened_at.replace(tzinfo=timezone.utc)
            new_bars = df[df["ts"] > opened_at]

            # Recount from zero every update: new_bars always spans the
            # full period since entry, so this is idempotent across runs.
            bars_held = 0
            for bars_held, (_, bar) in enumerate(new_bars.iterrows(), start=1):
                exit_price: float | None = None
                reason = ""
                if float(bar["low"]) <= trade.stop_price:
                    exit_price, reason = trade.stop_price, "stop"
                elif float(bar["high"]) >= trade.target_price:
                    exit_price, reason = trade.target_price, "target"
                elif bars_held >= max_hold:
                    exit_price, reason = float(bar["close"]), "time"

                if exit_price is not None:
                    self._close(trade, exit_price, bar["ts"], reason, bars_held)
                    closed.append(trade)
                    break
            else:
                trade.bars_held = bars_held

        session.commit()
        if closed:
            log.info("paper: closed %d position(s)", len(closed))
        return closed

    # ------------------------------------------------------------------
    @staticmethod
    def _close(
        trade: PaperTrade,
        exit_price: float,
        ts: datetime,
        reason: str,
        bars_held: int,
    ) -> None:
        trade.status = "closed"
        trade.closed_at = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
        trade.exit_price = exit_price
        trade.exit_reason = reason
        trade.bars_held = bars_held
        trade.pnl_usd = (exit_price - trade.entry_price) * trade.quantity

    # ------------------------------------------------------------------
    def ledger_stats(self, session: Session) -> dict[str, float]:
        """Aggregate performance of all closed paper trades."""
        rows = list(
            session.scalars(select(PaperTrade).where(PaperTrade.status == "closed"))
        )
        stats: dict[str, float] = {
            "closed": float(len(rows)),
            "open": float(len(self.open_positions(session))),
            "total_pnl_usd": 0.0,
            "win_rate": 0.0,
        }
        if rows:
            wins = [t for t in rows if (t.pnl_usd or 0) > 0]
            stats["total_pnl_usd"] = sum(t.pnl_usd or 0 for t in rows)
            stats["win_rate"] = len(wins) / len(rows)
        return stats
