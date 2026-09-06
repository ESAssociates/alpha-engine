"""Paper-trading ledger: signals become tracked simulated positions.

Fidelity rules — identical to the backtest engine, on purpose:

- A signal forms on a bar CLOSE and fills at the NEXT bar's OPEN. You
  cannot buy at a price that has already printed, and a ledger that
  pretends otherwise reports profits nobody could have captured.
- Slippage always moves price against the trader; fees are charged on
  both sides. Cost parameters are read from ``backtest`` config so
  there is exactly ONE cost model in the platform — paper results and
  backtest results stay directly comparable by construction.
- If a bar touches both stop and target, the STOP is assumed hit first.
- Stop and target are re-derived from the ACTUAL fill so the declared
  risk/reward geometry survives any gap between close and open.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_engine.backtesting.data import load_bars
from alpha_engine.config import Parameters, get_parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.database.models import Asset, PaperTrade, SignalLog
from alpha_engine.risk.concentration import check_concentration
from alpha_engine.risk.sizing import portfolio_capacity
from alpha_engine.signals.schemas import TradeSignal

log = get_logger(__name__)


class PaperTrader:
    """Opens and manages simulated positions from signals."""

    def __init__(self, params: Parameters | None = None) -> None:
        self._params = params or get_parameters()
        #: (symbol, reason) for signals the last call declined to open.
        self.last_skips: list[tuple[str, str]] = []
        costs = self._params.backtest
        self._fee = costs.fee_bps_per_side / 10_000.0
        self._slip = costs.slippage_bps / 10_000.0

    # ------------------------------------------------------------------
    def open_positions(self, session: Session) -> list[PaperTrade]:
        """Filled positions currently being managed."""
        return list(
            session.scalars(select(PaperTrade).where(PaperTrade.status == "open"))
        )

    def pending_positions(self, session: Session) -> list[PaperTrade]:
        """Signals awaiting their next-open fill."""
        return list(
            session.scalars(select(PaperTrade).where(PaperTrade.status == "pending"))
        )

    def live_positions(self, session: Session) -> list[PaperTrade]:
        """Everything committed but not yet realized (pending + open)."""
        return list(
            session.scalars(
                select(PaperTrade).where(PaperTrade.status.in_(("pending", "open")))
            )
        )

    # ------------------------------------------------------------------
    def open_from_signals(
        self, session: Session, signals: list[TradeSignal]
    ) -> list[PaperTrade]:
        """Record signals as PENDING positions, to be filled next bar.

        Dedupe rule: at most one live position per asset — a fresh signal
        for a symbol already pending or open is ignored, because the
        original thesis is still being tested.
        """
        risk = self._params.risk
        opened: list[PaperTrade] = []
        # Why each qualified signal was NOT taken. "signals: 1 | paper
        # opened: 0" reads like a defect when it is a risk control doing
        # its job, so the reason is captured rather than only logged.
        self.last_skips: list[tuple[str, str]] = []
        current = self.live_positions(session)
        live_symbols = {session.get(Asset, t.asset_id).symbol for t in current}
        exposure = sum(t.size_usd for t in current)

        for signal in signals:
            if not signal.actionable:
                # Watchlist entries are analysis, not trades. Guarded here
                # as well as at the call site: a non-actionable idea must
                # never reach the ledger by any path.
                continue
            if signal.symbol in live_symbols:
                log.info("%s: position already live, signal skipped", signal.symbol)
                self.last_skips.append((signal.symbol, "already live"))
                self._log_signal(session, signal, taken=False, reason="already live")
                continue
            allowed, reason = portfolio_capacity(
                len(current) + len(opened), exposure, risk.paper_capital_usd, risk
            )
            if not allowed:
                log.info("%s: %s — signal skipped", signal.symbol, reason)
                self.last_skips.append((signal.symbol, reason))
                self._log_signal(session, signal, taken=False, reason=reason)
                continue

            asset = session.scalar(select(Asset).where(Asset.symbol == signal.symbol))
            if asset is None:
                continue

            # Portfolio-level risk: would this duplicate an existing bet?
            diversifying, why = self._check_concentration(
                session, signal.symbol, live_symbols
            )
            if not diversifying:
                log.info("%s: %s — signal skipped", signal.symbol, why)
                self.last_skips.append((signal.symbol, why))
                self._log_signal(session, signal, taken=False, reason=why)
                continue
            if why:
                log.info("%s: %s", signal.symbol, why)
            trade = PaperTrade(
                asset_id=asset.id,
                status="pending",
                opened_at=signal.created_at,
                signal_price=signal.entry_price,
                entry_price=0.0,          # unknown until the next bar opens
                stop_price=signal.stop_price,
                target_price=signal.target_price,
                quantity=0.0,
                size_usd=signal.position_size_usd,
                regime_at_entry=signal.regime,
                composite_at_entry=signal.composite_score,
                confidence=signal.confidence,
                reasoning="\n".join(signal.reasoning),
            )
            session.add(trade)
            opened.append(trade)
            self._log_signal(session, signal, taken=True, reason="")
            # Admit this position to the book BEFORE judging the next
            # signal, so the concentration and exposure gates see trades
            # opened earlier in this same cycle.
            exposure += trade.size_usd
            live_symbols.add(signal.symbol)

        session.commit()
        if opened:
            log.info("paper: %d signal(s) queued for next-open fill", len(opened))
        return opened

    # ------------------------------------------------------------------
    def _check_concentration(
        self, session: Session, symbol: str, held: set[str]
    ) -> tuple[bool, str]:
        """Reject a candidate that merely duplicates an open exposure."""
        conc = self._params.concentration
        if not conc.enabled or not held:
            return True, ""

        tf = self._params.scoring.timeframe
        try:
            candidate = load_bars(session, symbol, tf).set_index("ts")["close"]
        except ValueError:
            return True, ""

        held_closes: dict[str, pd.Series] = {}
        for other in held:
            try:
                held_closes[other] = load_bars(session, other, tf).set_index("ts")["close"]
            except ValueError:
                continue
        return check_concentration(candidate, held_closes, conc)

    # ------------------------------------------------------------------
    def update(self, session: Session, timeframe: str | None = None) -> list[PaperTrade]:
        """Fill pending signals, then manage open positions.

        Returns positions closed by this update.
        """
        tf = timeframe or self._params.scoring.timeframe
        closed: list[PaperTrade] = []

        now = datetime.now(timezone.utc)
        max_pending = timedelta(hours=self._params.risk.max_pending_hours)

        for trade in self.pending_positions(session):
            asset = session.get(Asset, trade.asset_id)
            try:
                df = load_bars(session, asset.symbol, tf)
            except ValueError:
                df = None

            if df is not None and self._try_fill(trade, df, asset.symbol):
                continue

            # Never filled and too old: expire rather than hold exposure
            # hostage and block future signals on this symbol forever.
            if now - _aware(trade.opened_at) > max_pending:
                trade.status = "expired"
                trade.closed_at = now
                trade.exit_reason = "expired"
                trade.pnl_usd = 0.0
                log.info(
                    "%s: pending signal expired after %dh without a fill",
                    asset.symbol, self._params.risk.max_pending_hours,
                )

        for trade in self.open_positions(session):
            asset = session.get(Asset, trade.asset_id)
            try:
                df = load_bars(session, asset.symbol, tf)
            except ValueError:
                continue
            if self._manage(trade, df):
                closed.append(trade)

        session.commit()
        if closed:
            log.info("paper: closed %d position(s)", len(closed))
        return closed

    # ------------------------------------------------------------------
    def _try_fill(self, trade: PaperTrade, df: pd.DataFrame, symbol: str) -> bool:
        """Fill a pending trade at the first bar opening after the signal."""
        after = df[df["ts"] > _aware(trade.opened_at)]
        if after.empty:
            return False  # next bar has not printed yet; stay pending

        bar = after.iloc[0]
        fill = float(bar["open"]) * (1 + self._slip)
        if fill <= 0:
            return False

        # Preserve declared geometry relative to the achieved fill.
        risk_per_unit = trade.signal_price - trade.stop_price
        reward_per_unit = trade.target_price - trade.signal_price
        if risk_per_unit <= 0:
            # Administrative rejection, not a trading outcome. Marked
            # "invalid" (not "closed") so performance statistics exclude
            # it — counting a non-event as a losing trade would depress
            # win rate and expectancy with noise.
            trade.status = "invalid"
            trade.closed_at = datetime.now(timezone.utc)
            trade.exit_reason = "invalid"
            trade.pnl_usd = 0.0
            return False

        quantity = trade.size_usd / fill
        trade.entry_price = fill
        trade.quantity = quantity
        trade.stop_price = fill - risk_per_unit
        trade.target_price = fill + reward_per_unit
        trade.fees_usd = quantity * fill * self._fee
        trade.status = "open"
        trade.bars_held = 0

        gap_pct = (fill / trade.signal_price - 1) * 100
        log.info(
            "%s filled at %.6f (signal %.6f, gap %+.2f%%, entry fee $%.2f)",
            symbol, fill, trade.signal_price, gap_pct, trade.fees_usd,
        )
        return True

    # ------------------------------------------------------------------
    def _manage(self, trade: PaperTrade, df: pd.DataFrame) -> bool:
        """Walk bars after entry; close on stop, target, or time. """
        max_hold = self._params.risk.max_holding_bars
        fill_ts = _aware(trade.opened_at)
        # Bars strictly after the signal; the first of them is the fill bar,
        # which is also eligible to stop us out on the same bar.
        after = df[df["ts"] > fill_ts]
        if after.empty:
            return False

        bars_held = 0
        for _, bar in after.iterrows():
            bars_held += 1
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
                return True

        trade.bars_held = bars_held
        return False

    # ------------------------------------------------------------------
    def _close(
        self,
        trade: PaperTrade,
        exit_price: float,
        ts: datetime,
        reason: str,
        bars_held: int,
    ) -> None:
        """Realize a position net of exit slippage and both-side fees."""
        fill = exit_price * (1 - self._slip)
        exit_fee = trade.quantity * fill * self._fee
        gross = (fill - trade.entry_price) * trade.quantity

        trade.status = "closed"
        trade.closed_at = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
        trade.exit_price = fill
        trade.exit_reason = reason
        trade.bars_held = bars_held
        trade.fees_usd = (trade.fees_usd or 0.0) + exit_fee
        trade.pnl_usd = gross - trade.fees_usd

    # ------------------------------------------------------------------
    def ledger_stats(self, session: Session) -> dict[str, float]:
        """Aggregate ledger performance — realized AND unrealized.

        Reporting realized profit alone is structurally flattering, and
        the bias is not small. Winners leave the book when they touch
        their target; losers sit open drifting toward their stop. A
        headline that counts only closed trades therefore reports the
        winners early and the losers never, and it looks better the
        longer the losers are held.

        Open positions are marked to the latest close so the message can
        state both numbers. Marks use the last stored bar, so they are as
        stale as the most recent ingestion — acceptable for a paper
        ledger, and stated rather than hidden.
        """
        rows = list(
            session.scalars(select(PaperTrade).where(PaperTrade.status == "closed"))
        )
        # Only "closed" counts as a trading outcome; "expired" and
        # "invalid" are administrative and excluded by that filter.
        open_rows = self.open_positions(session)
        stats: dict[str, float] = {
            "closed": float(len(rows)),
            "open": float(len(open_rows)),
            "pending": float(len(self.pending_positions(session))),
            "total_pnl_usd": 0.0,
            "total_fees_usd": 0.0,
            "win_rate": 0.0,
            "unrealized_pnl_usd": 0.0,
            "marked_positions": 0.0,
            "zero_cost_trades": 0.0,
        }
        if rows:
            wins = [t for t in rows if (t.pnl_usd or 0) > 0]
            stats["total_pnl_usd"] = sum(t.pnl_usd or 0 for t in rows)
            stats["total_fees_usd"] = sum(t.fees_usd or 0 for t in rows)
            stats["win_rate"] = len(wins) / len(rows)
            # Trades carrying no cost at all predate the fidelity fix and
            # are recorded GROSS. Counting them silently would overstate
            # net performance, so they are surfaced instead.
            stats["zero_cost_trades"] = float(
                sum(1 for t in rows if not (t.fees_usd or 0.0))
            )

        unrealized, marked = self._mark_to_market(session, open_rows)
        stats["unrealized_pnl_usd"] = unrealized
        stats["marked_positions"] = float(marked)
        stats["net_pnl_usd"] = stats["total_pnl_usd"] + unrealized
        return stats

    # ------------------------------------------------------------------
    def _log_signal(
        self, session: Session, signal: TradeSignal, *, taken: bool, reason: str
    ) -> None:
        """Write the decision down, whichever way it went.

        Called for every actionable signal, so the journal records the
        declined ones too. Failures here are swallowed deliberately: a
        record-keeping problem must never stop a trade from being placed
        or a cycle from completing.
        """
        try:
            session.add(SignalLog(
                ts=signal.created_at,
                symbol=signal.symbol,
                actionable=signal.actionable,
                taken=taken,
                decline_reason=reason,
                entry_price=signal.entry_price,
                stop_price=signal.stop_price,
                target_price=signal.target_price,
                risk_reward=signal.risk_reward,
                position_size_usd=signal.position_size_usd,
                position_fraction=signal.position_fraction,
                expected_holding_bars=signal.expected_holding_bars,
                confidence=signal.confidence,
                composite_score=signal.composite_score,
                regime=signal.regime,
                reasoning="\n".join(signal.reasoning),
            ))
        except Exception:
            log.warning("could not journal signal for %s", signal.symbol)

    # ------------------------------------------------------------------
    def open_position_marks(self, session: Session) -> list[tuple[str, float]]:
        """Per-position unrealized P&L, newest first.

        The summary said "2 open" and never named them, which left the
        reader unable to connect the ledger line to the positions it
        describes. Returned as a list so the caller decides how much to
        show.
        """
        marks: list[tuple[str, float]] = []
        tf = self._params.scoring.timeframe
        for trade in self.open_positions(session):
            asset = session.get(Asset, trade.asset_id)
            if asset is None or not trade.quantity or not trade.entry_price:
                continue
            try:
                df = load_bars(session, asset.symbol, tf)
            except Exception:  # a missing symbol must not break the summary
                continue
            if df.empty:
                continue
            mark = float(df["close"].iloc[-1])
            # The exit fee is charged against the mark: a position closed
            # here would pay it, so excluding it flatters every holding.
            exit_fee = trade.quantity * mark * self._fee
            marks.append(
                (asset.symbol, (mark - trade.entry_price) * trade.quantity - exit_fee)
            )
        return marks

    def _mark_to_market(
        self, session: Session, open_rows: list[PaperTrade]
    ) -> tuple[float, int]:
        """Total unrealized P&L and how many positions could be priced.

        A position whose symbol has no bars is skipped rather than valued
        at zero, and the count is returned so the caller can say how many
        were actually marked.
        """
        if not open_rows:
            return 0.0, 0
        marks = self.open_position_marks(session)
        return sum(pnl for _, pnl in marks), len(marks)

def _aware(dt: datetime) -> datetime:
    """SQLite drops tzinfo; restore UTC so comparisons are safe."""
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
