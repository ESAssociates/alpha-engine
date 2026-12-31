"""Paper-trading ledger: signals become tracked simulated positions.

Fidelity rules — identical to the backtest engine, on purpose:

- A signal forms on a bar CLOSE and is traded at the first price that can
  still be had. With a live price that is the price now, minutes after the
  close. Without one, the trade waits for the next bar's OPEN. You cannot
  buy at a price that has already printed, and a ledger that pretends
  otherwise reports profits nobody could have captured.
- A trade is judged only on prices from after it began. On its first day
  that takes the finer candles. Where they leave a doubt, the stop is
  assumed hit and the target is not.
- Slippage always moves price against the trader; fees are charged on
  both sides. Cost parameters are read from ``backtest`` config so
  there is exactly ONE cost model in the platform — paper results and
  backtest results stay directly comparable by construction.
- If a bar touches both stop and target, the STOP is assumed hit first.
- Stop and target are re-derived from the ACTUAL fill so the declared
  risk/reward geometry survives any gap between close and open.

Shorts are kept in a SEPARATE book. They are an experiment, and an
experiment must not change the record it is compared with. So shorts have
their own position limit and their own statistics, they give way to buys
when the two together would use too much capital, and a buy is never
refused because of an open short on some other coin.

Today's unfinished candle may be supplied. Its opening price is final once the
day has begun, so a waiting trade can start on time instead of a day later,
at the same price. Its latest price values the open trades. Exits still wait
for the day to end: closing one early would free the coin while the signal
that opened it is still standing, and it would be opened again at once.

Until 31 December 2026 every trade waited for the next open, up to a day
after its message. ``started_at`` is empty for those and set for the rest.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_engine.backtesting.data import load_bars
from alpha_engine.config import Parameters, get_parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.core.side import (
    Side,
    entry_fill,
    exit_fill,
    funding_cost,
    geometry_ok,
    gross_pnl,
    risk_per_unit,
    stop_hit,
    stop_price,
    target_hit,
    target_price,
)
from alpha_engine.database.models import Asset, PaperTrade, SignalLog
from alpha_engine.market_data.quality import TIMEFRAME_DELTAS
from alpha_engine.market_data.schemas import Candle
from alpha_engine.risk.concentration import check_concentration
from alpha_engine.risk.sizing import portfolio_capacity
from alpha_engine.signals.schemas import OpenTrade, TradeSignal

log = get_logger(__name__)


@dataclass(frozen=True)
class _LivedBar:
    """One finished bar, as a particular trade lived through it.

    ``low`` and ``high`` cover every price the trade MAY have seen, and decide
    whether the stop was hit. ``sure_low`` and ``sure_high`` cover only prices
    it certainly saw, and decide the target. They differ on the first day
    alone, when part of the bar was over before the trade began.
    """

    ts: datetime
    close: float
    low: float
    high: float
    sure_low: float
    sure_high: float


class PaperTrader:
    """Opens and manages simulated positions from signals."""

    def __init__(
        self, params: Parameters | None = None, today: dict[str, Candle] | None = None
    ) -> None:
        """Args:
        params: Configuration root.
        today: Unfinished candle per coin, if the caller has just fetched it.
        """
        self._params = params or get_parameters()
        self._today = today or {}
        #: (symbol, reason) for signals the last call declined to open.
        self.last_skips: list[tuple[str, str]] = []
        #: Trades that got their real entry price in the last update, and when.
        self.last_started: list[tuple[PaperTrade, datetime]] = []
        costs = self._params.backtest
        self._fee = costs.fee_bps_per_side / 10_000.0
        self._slip = costs.slippage_bps / 10_000.0
        self._funding = costs.short_funding_bps_per_day

    # ------------------------------------------------------------------
    # Every reader below takes an optional ``side``; None means both books.

    @staticmethod
    def _with_status(
        session: Session, statuses: tuple[str, ...], side: Side | None
    ) -> list[PaperTrade]:
        query = select(PaperTrade).where(PaperTrade.status.in_(statuses))
        if side is not None:
            query = query.where(PaperTrade.side == side.value)
        return list(session.scalars(query))

    def open_positions(self, session: Session, side: Side | None = None) -> list[PaperTrade]:
        """Filled positions currently being managed."""
        return self._with_status(session, ("open",), side)

    def pending_positions(self, session: Session, side: Side | None = None) -> list[PaperTrade]:
        """Signals awaiting their next-open fill."""
        return self._with_status(session, ("pending",), side)

    def live_positions(self, session: Session, side: Side | None = None) -> list[PaperTrade]:
        """Everything committed but not yet realized (pending + open)."""
        return self._with_status(session, ("pending", "open"), side)

    def with_symbols(
        self, session: Session, trades: list[PaperTrade]
    ) -> list[tuple[PaperTrade, str]]:
        """Each trade with the symbol of its coin."""
        return [(t, session.get(Asset, t.asset_id).symbol) for t in trades]

    # ------------------------------------------------------------------
    def open_from_signals(
        self, session: Session, signals: list[TradeSignal]
    ) -> list[PaperTrade]:
        """Open a paper position for each signal the risk limits allow.

        A signal offered at a live price begins at once, at that price. Any
        other is recorded as PENDING and begins at the next bar's open.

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
        held: dict[Side, set[str]] = {}
        count: dict[Side, int] = {}
        exposure: dict[Side, float] = {}
        for side in Side:
            book = self.live_positions(session, side)
            held[side] = {session.get(Asset, t.asset_id).symbol for t in book}
            count[side] = len(book)
            exposure[side] = sum(t.size_usd for t in book)

        for signal in signals:
            if not signal.actionable:
                # Watchlist entries are analysis, not trades. Guarded here
                # as well as at the call site: a non-actionable idea must
                # never reach the ledger by any path.
                continue
            side = signal.side
            if any(signal.symbol in symbols for symbols in held.values()):
                self.decline(session, signal, "already live")
                continue
            # A buy looks only at the buy book. A short must also leave room
            # for the buys, so it counts the money both books are using.
            in_use = exposure[side] if side is Side.LONG else sum(exposure.values())
            allowed, reason = portfolio_capacity(
                count[side], in_use, risk.paper_capital_usd, risk
            )
            if not allowed:
                self.decline(session, signal, reason)
                continue

            asset = session.scalar(select(Asset).where(Asset.symbol == signal.symbol))
            if asset is None:
                continue

            # Portfolio-level risk: would this duplicate an existing bet?
            # Compared within its own book, where every position gains and
            # loses in the same direction and a high correlation really does
            # mean "the same bet twice".
            diversifying, why = self._check_concentration(
                session, signal.symbol, held[side]
            )
            if not diversifying:
                self.decline(session, signal, why)
                continue
            if why:
                log.info("%s: %s", signal.symbol, why)
            trade = PaperTrade(
                asset_id=asset.id,
                side=side.value,
                status="pending",
                opened_at=signal.created_at,
                signal_price=signal.entry_price,
                entry_price=0.0,          # unknown until the trade begins
                stop_price=signal.stop_price,
                target_price=signal.target_price,
                quantity=0.0,
                size_usd=signal.position_size_usd,
                regime_at_entry=signal.regime,
                composite_at_entry=signal.composite_score,
                confidence=signal.confidence,
                reasoning="\n".join(signal.reasoning),
            )
            if signal.is_live:
                trade.started_at = signal.created_at
                if not self._begin(trade, signal.entry_price, signal.symbol):
                    self.decline(session, signal, "the stop or target would be below zero")
                    continue
            session.add(trade)
            opened.append(trade)
            self._log_signal(session, signal, taken=True, reason="")
            # Admit this position to the book BEFORE judging the next
            # signal, so the concentration and exposure gates see trades
            # opened earlier in this same cycle.
            count[side] += 1
            exposure[side] += trade.size_usd
            held[side].add(signal.symbol)

        session.commit()
        if opened:
            log.info("paper: %d signal(s) opened", len(opened))
        return opened

    def decline(self, session: Session, signal: TradeSignal, reason: str) -> None:
        """Write down that a signal was not taken, and why."""
        log.info("%s: %s — signal skipped", signal.symbol, reason)
        self.last_skips.append((signal.symbol, reason))
        self._log_signal(session, signal, taken=False, reason=reason)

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
        self.last_started = []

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
            if self._manage(trade, self._lived_bars(session, trade, asset.symbol, df)):
                closed.append(trade)

        session.commit()
        if closed:
            log.info("paper: closed %d position(s)", len(closed))
        return closed

    # ------------------------------------------------------------------
    def _try_fill(self, trade: PaperTrade, df: pd.DataFrame, symbol: str) -> bool:
        """Fill a pending trade at the first bar opening after the signal."""
        signalled = _aware(trade.opened_at)
        after = df[df["ts"] > signalled]
        today = self._today.get(symbol)
        if not after.empty:
            started, opening = after.iloc[0]["ts"], float(after.iloc[0]["open"])
        elif today is not None and today.ts > signalled:
            started, opening = today.ts, today.open
        else:
            return False  # the next bar has not begun yet; stay pending

        if not self._begin(trade, opening, symbol):
            return False
        self.last_started.append((trade, started))
        return True

    # ------------------------------------------------------------------
    def _begin(self, trade: PaperTrade, price: float, symbol: str) -> bool:
        """Turn a trade into an open position at ``price``."""
        side = Side(trade.side)
        fill = entry_fill(side, price, self._slip)
        if fill <= 0:
            return False

        # Preserve declared geometry relative to the achieved fill.
        risk = risk_per_unit(side, trade.signal_price, trade.stop_price)
        reward = gross_pnl(side, trade.signal_price, trade.target_price, 1.0)
        stop = stop_price(side, fill, risk)
        target = target_price(side, fill, reward)
        if risk <= 0 or not geometry_ok(side, fill, stop, target):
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
        trade.stop_price = stop
        trade.target_price = target
        trade.fees_usd = quantity * fill * self._fee
        trade.status = "open"
        trade.bars_held = 0

        gap_pct = (fill / trade.signal_price - 1) * 100
        log.info(
            "%s %s filled at %.6f (signal %.6f, gap %+.2f%%, entry fee $%.2f)",
            symbol, side.value, fill, trade.signal_price, gap_pct, trade.fees_usd,
        )
        return True

    # ------------------------------------------------------------------
    def _lived_bars(
        self, session: Session, trade: PaperTrade, symbol: str, df: pd.DataFrame
    ) -> list[_LivedBar]:
        """Every finished bar this trade has lived through, oldest first."""
        # Bars strictly after the signal. For a trade that waited, the first
        # of them is the fill bar, which can also stop it out.
        after = df[df["ts"] > _aware(trade.opened_at)]
        bars = [
            _LivedBar(ts, close, low, high, low, high)
            for ts, low, high, close in zip(
                after["ts"], after["low"].astype(float), after["high"].astype(float),
                after["close"].astype(float), strict=True,
            )
        ]
        first = self._first_day(session, trade, symbol, df)
        return bars if first is None else [first, *bars]

    def _first_day(
        self, session: Session, trade: PaperTrade, symbol: str, df: pd.DataFrame
    ) -> _LivedBar | None:
        """The day a live-priced trade began, without the part before it did.

        A daily candle says how high the price went, not when. If the high
        came before the trade began, it must not stop the trade out; if the
        low did, it must not count as a win. The finer candles tell the two
        apart. The one already running when the trade began is a doubt, so
        it counts for the stop only.

        None if the trade waited for an open, or its first day is not over.
        """
        if trade.started_at is None:
            return None
        started = _aware(trade.started_at)
        day = self._bar_start(started)
        whole = df[df["ts"] == day]
        if whole.empty:
            return None
        low, high = float(whole["low"].iloc[0]), float(whole["high"].iloc[0])
        close, entry = float(whole["close"].iloc[0]), trade.entry_price

        finer = self._finer_timeframe()
        parts = pd.DataFrame()
        if finer is not None:
            with suppress(ValueError):
                parts = load_bars(session, symbol, finer)
        if not parts.empty:
            end = day + TIMEFRAME_DELTAS[self._params.scoring.timeframe]
            parts = parts[(parts["ts"] >= day) & (parts["ts"] < end)]
        if parts.empty or parts["high"].max() < high or parts["low"].min() > low:
            # Missing or incomplete, so any price of that day may have come
            # after the start, and none of them certainly did.
            return _LivedBar(day, close, low, high, entry, entry)

        maybe = parts[parts["ts"] + TIMEFRAME_DELTAS[finer] > started]
        surely = parts[parts["ts"] >= started]
        return _LivedBar(
            day, close,
            low=min([entry, *maybe["low"]]), high=max([entry, *maybe["high"]]),
            sure_low=min([entry, *surely["low"]]), sure_high=max([entry, *surely["high"]]),
        )

    def _finer_timeframe(self) -> str | None:
        """The finest stored candles below the scored timeframe, if any."""
        whole = TIMEFRAME_DELTAS[self._params.scoring.timeframe]
        finer = [t for t in self._params.market_data.timeframes if TIMEFRAME_DELTAS[t] < whole]
        return min(finer, key=lambda t: TIMEFRAME_DELTAS[t]) if finer else None

    def _bar_start(self, moment: datetime) -> datetime:
        """Opening time of the scored bar that contains ``moment``."""
        timeframe = self._params.scoring.timeframe
        return next_start(moment, timeframe) - TIMEFRAME_DELTAS[timeframe]

    def began(self, trade: PaperTrade) -> datetime:
        """When a trade began, or will begin if it is still waiting."""
        if trade.started_at is not None:
            return _aware(trade.started_at)
        return next_start(_aware(trade.opened_at), self._params.scoring.timeframe)

    # ------------------------------------------------------------------
    def _manage(self, trade: PaperTrade, bars: list[_LivedBar]) -> bool:
        """Walk the bars since entry; close on stop, target, or time."""
        if not bars:
            return False
        max_hold = self._params.risk.max_holding_bars
        side = Side(trade.side)
        for held, bar in enumerate(bars, start=1):
            exit_price: float | None = None
            reason = ""
            if stop_hit(side, bar.low, bar.high, trade.stop_price):
                exit_price, reason = trade.stop_price, "stop"
            elif target_hit(side, bar.sure_low, bar.sure_high, trade.target_price):
                exit_price, reason = trade.target_price, "target"
            elif held >= max_hold:
                exit_price, reason = bar.close, "time"

            if exit_price is not None:
                self._close(trade, exit_price, bar.ts, reason, held)
                return True

        trade.bars_held = len(bars)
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
        """Realize a position net of slippage, both-side fees and funding."""
        side = Side(trade.side)
        fill = exit_fill(side, exit_price, self._slip)
        exit_costs = trade.quantity * fill * self._fee + self._funding_so_far(trade, ts)
        gross = gross_pnl(side, trade.entry_price, fill, trade.quantity)

        trade.status = "closed"
        # A bar carries the time it OPENED, which on a trade's first day is
        # before the trade began.
        trade.closed_at = max(_aware(ts), self.began(trade))
        trade.exit_price = fill
        trade.exit_reason = reason
        trade.bars_held = bars_held
        trade.fees_usd = (trade.fees_usd or 0.0) + exit_costs
        trade.pnl_usd = gross - trade.fees_usd

    def _funding_so_far(self, trade: PaperTrade, until: datetime) -> float:
        """Cost of holding a short up to ``until``; zero for a buy."""
        return funding_cost(
            Side(trade.side), trade.quantity * trade.entry_price,
            self.began(trade), _aware(until), self._funding,
        )

    # ------------------------------------------------------------------
    def ledger_stats(self, session: Session, side: Side | None = None) -> dict[str, float]:
        """Aggregate ledger performance — realized AND unrealized.

        ``side`` limits it to one book. The two are reported apart, because
        an average of a tested buy rule and an experimental short rule would
        describe neither.

        Reporting realized profit alone is structurally flattering, and
        the bias is not small. Winners leave the book when they touch
        their target; losers sit open drifting toward their stop. A
        headline that counts only closed trades therefore reports the
        winners early and the losers never, and it looks better the
        longer the losers are held.

        Open positions are marked to the price now, when today's candle was
        supplied, and otherwise to the last stored close.
        """
        rows = self._with_status(session, ("closed",), side)
        # Only "closed" counts as a trading outcome; "expired" and
        # "invalid" are administrative and excluded by that filter.
        open_rows = self.open_positions(session, side)
        stats: dict[str, float] = {
            "closed": float(len(rows)),
            "open": float(len(open_rows)),
            "pending": float(len(self.pending_positions(session, side))),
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

        unrealized, marked = self._mark_to_market(session, open_rows, side)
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
                side=signal.side.value,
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
    def open_trades(self, session: Session, side: Side | None = None) -> list[OpenTrade]:
        """Every running trade with its levels and what it has earned so far.

        The summary once said "2 open" and never named them, which left the
        reader unable to connect the ledger line to the positions it describes.
        """
        found: list[OpenTrade] = []
        tf = self._params.scoring.timeframe
        for trade in self.open_positions(session, side):
            asset = session.get(Asset, trade.asset_id)
            if asset is None or not trade.quantity or not trade.entry_price:
                continue
            try:
                df = load_bars(session, asset.symbol, tf)
            except Exception:  # a missing symbol must not break the summary
                continue
            if df.empty:
                continue
            mark, marked_at = float(df["close"].iloc[-1]), df["ts"].iloc[-1]
            today = self._today.get(asset.symbol)
            if today is not None and today.ts > marked_at:
                mark, marked_at = today.close, today.ts
            elif marked_at < self._bar_start(self.began(trade)):
                # Every stored price is older than the trade. Using one would
                # invent a profit or a loss from before it existed.
                mark, marked_at = trade.entry_price, self.began(trade)
            # The exit fee is charged against the mark: a position closed
            # here would pay it, so excluding it flatters every holding. A
            # short would also owe the funding it has run up so far.
            exit_costs = trade.quantity * mark * self._fee + self._funding_so_far(
                trade, marked_at
            )
            gross = gross_pnl(Side(trade.side), trade.entry_price, mark, trade.quantity)
            found.append(
                OpenTrade(
                    symbol=asset.symbol, entry=trade.entry_price, now=mark,
                    stop=trade.stop_price, target=trade.target_price,
                    pnl_usd=gross - exit_costs,
                )
            )
        return found

    def _mark_to_market(
        self, session: Session, open_rows: list[PaperTrade], side: Side | None
    ) -> tuple[float, int]:
        """Total unrealized P&L and how many positions could be priced.

        A position whose symbol has no bars is skipped rather than valued
        at zero, and the count is returned so the caller can say how many
        were actually marked.
        """
        if not open_rows:
            return 0.0, 0
        trades = self.open_trades(session, side)
        return sum(t.pnl_usd for t in trades), len(trades)


def next_start(signalled: datetime, timeframe: str) -> datetime:
    """When a trade signalled at this moment will start: the next bar's open."""
    step = TIMEFRAME_DELTAS[timeframe]
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    return epoch + ((signalled - epoch) // step + 1) * step


def _aware(dt: datetime) -> datetime:
    """SQLite drops tzinfo; restore UTC so comparisons are safe."""
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
