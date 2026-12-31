"""The full automated research cycle.

    ingest -> scan -> signals -> paper open -> paper update -> notify

Each stage is optional-failure-isolated where sensible: a Telegram outage
never loses research output (it's all in the database), and ingestion
failures still allow scanning yesterday's data. If Binance cannot be reached,
trades are still recorded and the message says that its prices are missing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_engine.config import Parameters, get_parameters, get_settings
from alpha_engine.core.logging import get_logger
from alpha_engine.core.side import Side
from alpha_engine.database.models import SignalLog
from alpha_engine.market_data.binance import BinanceReader
from alpha_engine.market_data.ingestion import IngestionService
from alpha_engine.market_data.schemas import BinanceMarket, Candle
from alpha_engine.notifications.cards import CardWriter
from alpha_engine.notifications.on_demand import SignalsNow, format_signals_now
from alpha_engine.notifications.policy import (
    record_watchlist_sent,
    should_send_watchlist,
)
from alpha_engine.notifications.telegram import (
    BinanceNews,
    ShortBook,
    TelegramNotifier,
    format_cycle_summary,
    format_position_event,
)
from alpha_engine.scoring.engine import ScoringEngine
from alpha_engine.scoring.schemas import ScanResult
from alpha_engine.signals.generator import SignalGenerator
from alpha_engine.signals.paper import PaperTrader
from alpha_engine.signals.rules import at_live_price
from alpha_engine.signals.schemas import OpenTrade, TradeSignal
from alpha_engine.signals.venues import short_problem

log = get_logger(__name__)


class CycleSummary(BaseModel):
    """What one full cycle did. The plain counts are buys; shorts are apart."""

    ingested: bool
    regime: str
    n_scored: int
    n_signals: int
    n_watchlist: int = 0
    n_paper_opened: int
    n_paper_closed: int
    n_shorts_opened: int = 0
    n_shorts_closed: int = 0
    ledger: dict[str, float] = Field(default_factory=dict)
    notified: bool = False


@dataclass(frozen=True)
class _Findings:
    """What one look at the market found, before anything is recorded."""

    scan: ScanResult
    generator: SignalGenerator
    market: BinanceMarket
    today: dict[str, Candle]
    signals: list[TradeSignal]
    watchlist: list[TradeSignal]
    offered: list[TradeSignal]
    """The signals at the price now."""
    refused: list[tuple[TradeSignal, str]]
    """Those that cannot be offered at the price now, and why."""
    cannot_short: Callable[[str], str]
    """Why Binance cannot short a coin, or "" (also when unknown)."""


class Pipeline:
    """Chains all stages of the automated cycle."""

    def __init__(
        self,
        ingestion: IngestionService | None = None,
        notifier: TelegramNotifier | None = None,
        params: Parameters | None = None,
        binance: BinanceReader | None = None,
    ) -> None:
        """Args:
        ingestion: Optional; None skips the ingestion stage (offline runs).
        notifier: Defaults to env-configured Telegram notifier.
        params: Configuration root.
        binance: Optional; gives every recommendation at Binance's prices too.
        """
        self._params = params or get_parameters()
        self._ingestion = ingestion
        self._notifier = notifier or TelegramNotifier()
        self._binance = binance

    def run(self, session: Session) -> CycleSummary:
        """Execute one full cycle and return what happened."""
        ingested = False
        if self._ingestion is not None:
            run = self._ingestion.run(session)
            ingested = run.status == "success"

        found = self._look(session, live=ingested)
        scan, generator, market = found.scan, found.generator, found.market
        today, offered, cannot_short = found.today, found.offered, found.cannot_short
        watchlist = found.watchlist
        buys = [s for s in found.signals if s.side is Side.LONG]
        shorts = [s for s in found.signals if s.side is Side.SHORT]

        trader = PaperTrader(self._params, today=today)
        closed = trader.update(session)          # fill pending, manage open
        opened = trader.open_from_signals(session, offered)
        for signal, problem in found.refused:
            trader.decline(session, signal, problem)
        session.commit()
        ledger = trader.ledger_stats(session, Side.LONG)

        # ---- decide what is worth saying ------------------------------
        declined = dict(trader.last_skips)
        short_symbols = {s.symbol for s in shorts}
        opened_buys = [t for t in opened if t.side == Side.LONG.value]
        closed_buys = [t for t in closed if t.side == Side.LONG.value]
        short_book = self._short_book(
            session, trader,
            opened=len(opened) - len(opened_buys), closed=len(closed) - len(closed_buys),
            trades=[
                t.model_copy(update={"note": cannot_short(t.symbol)})
                for t in trader.open_trades(session, Side.SHORT)
            ],
        )
        idle = not trader.live_positions(session, Side.SHORT)
        if short_book and self._params.shorts.enabled and idle:
            blocked = [(s.symbol, declined[s.symbol]) for s in shorts if s.symbol in declined]
            short_book.idle_reason = (
                f"{blocked[0][0]} qualified, but {blocked[0][1]}."
                if blocked
                else generator.why_no_shorts(session, scan, cannot_short)
            )
        # Watchlist repeats are not worth sending. On change, or once daily.
        watch_symbols = [w.symbol for w in watchlist]
        send_watch, why = should_send_watchlist(session, watch_symbols)
        watch_included = bool(watchlist and send_watch)
        if watchlist:
            log.info("watchlist %s: %s", "notified" if watch_included else "suppressed", why)

        cards = self._cards(market)
        news = None if self._binance is None else BinanceNews(
            longs=[
                s.symbol for s in offered
                if s.side is Side.LONG and s.symbol not in declined and cards.has_futures(s)
            ],
            passed_over=generator.last_passed_over,
            spot_problem=market.spot_problem,
            futures_problem=market.futures_problem,
        )
        summary = format_cycle_summary(
            scan.regime, len(scan.scores), len(buys),
            len(opened_buys), len(closed_buys), ledger, len(watchlist),
            watchlist_note="" if watch_included else " (unchanged)",
            skips=[(sym, why) for sym, why in trader.last_skips if sym not in short_symbols],
            holding=trader.open_trades(session, Side.LONG),
            no_buys="" if buys else generator.why_no_buys(scan),
            shorts=short_book,
            binance=news,
            display=self._params.display,
        )
        messages = [summary + self._price_warning(ingested, scan.regime.as_of)]

        # Buys and position events are always newsworthy.
        # A declined buy still gets a card — it is research output —
        # but the card must say no position was opened. One that could not be
        # priced gets none: its numbers would be the old ones.
        #
        # The same few coins stay weakest for weeks, so a short is announced
        # once, when it opens. Repeats and refusals are in the journal.
        entries = {
            symbol: trade.entry_price
            for trade, symbol in trader.with_symbols(session, opened)
            if trade.status == "open"
        }
        messages.extend(
            cards.for_signal(s, entries.get(s.symbol), declined.get(s.symbol, ""))
            for s in offered
            if s.side is Side.LONG or s.symbol not in declined
        )
        for trade, began in trader.last_started:
            [(_, symbol)] = trader.with_symbols(session, [trade])
            messages.append(
                cards.for_started(session, trade, symbol, began, self._price(today, symbol))
            )
        messages.extend(format_position_event(t, session) for t in closed)
        if watch_included:
            messages.extend(
                cards.for_signal(at_live_price(w, self._price(today, w.symbol))[0] or w)
                for w in watchlist
            )

        sent = self._notifier.send_many(messages)

        # Record delivery state ONLY after the send succeeded. A failed
        # send must leave the watchlist eligible to be sent again.
        if watch_included and sent > 0:
            record_watchlist_sent(session, watch_symbols)
        elif watch_included:
            log.warning("watchlist send failed; state not recorded, will retry")

        summary = CycleSummary(
            ingested=ingested,
            regime=scan.regime.regime.value,
            n_scored=len(scan.scores),
            n_signals=len(buys),
            n_watchlist=len(watchlist),
            n_paper_opened=len(opened_buys),
            n_paper_closed=len(closed_buys),
            n_shorts_opened=len(opened) - len(opened_buys),
            n_shorts_closed=len(closed) - len(closed_buys),
            ledger=ledger,
            notified=sent > 0,
        )
        log.info("cycle done: %s", summary.model_dump())
        return summary

    # ------------------------------------------------------------------
    def signals_now(self, session: Session) -> list[str]:
        """What could be traded at this moment: a summary, then one card each.

        For somebody who asks between two scans. Nothing is recorded, and
        nothing is shown that the paper record itself would not trade: a coin
        must qualify now, and the record must be in that trade or about to
        start it. One that was left out is named, with the reason.
        """
        found = self._look(session, live=True, quick=True)
        trader = PaperTrader(self._params, today=found.today)
        record = {
            (symbol, trade.side): trade
            for trade, symbol in trader.with_symbols(session, trader.live_positions(session))
        }
        shown = [s for s in found.offered if (s.symbol, s.side.value) in record]
        left_out = [
            (s.symbol, self._why_left_out(session, s)) for s in found.offered if s not in shown
        ]
        left_out += [(s.symbol, why) for s, why in found.refused]
        left_out += found.generator.last_passed_over
        named = {s.symbol for s in shown} | {symbol for symbol, _ in left_out}

        why_none = {
            Side.LONG: found.generator.why_no_buys(found.scan),
            Side.SHORT: (
                found.generator.why_no_shorts(session, found.scan, found.cannot_short)
                if self._params.shorts.enabled else "shorts are switched off."
            ),
        }
        # Those sentences are about coins that do not qualify.
        why_none |= {s.side: "every coin that qualifies was left out." for s in found.signals}

        cards = self._cards(found.market)
        news = SignalsNow(
            buys=[s.symbol for s in shown if s.side is Side.LONG],
            shorts=[s.symbol for s in shown if s.side is Side.SHORT],
            no_buys=why_none[Side.LONG],
            no_shorts=why_none[Side.SHORT],
            left_out=left_out,
            running=sorted(symbol for symbol, _ in record if symbol not in named),
            spot_problem=found.market.spot_problem,
            futures_problem=found.market.futures_problem,
        )
        return [
            format_signals_now(news, self._params.display)
            + self._price_warning(True, found.scan.regime.as_of),
            *(
                cards.for_now(s, trade, trader.began(trade))
                for s in shown
                for trade in [record[s.symbol, s.side.value]]
            ),
        ]

    @staticmethod
    def _why_left_out(session: Session, signal: TradeSignal) -> str:
        """The reason in the journal, for a coin that qualifies but is not traded."""
        newest = session.scalars(
            select(SignalLog)
            .where(SignalLog.symbol == signal.symbol, SignalLog.side == signal.side.value)
            .order_by(SignalLog.ts.desc())
            .limit(1)
        ).first()
        if newest is None or newest.taken:
            return "new, my next scan decides"
        return newest.decline_reason

    # ------------------------------------------------------------------
    def _look(self, session: Session, live: bool, quick: bool = False) -> _Findings:
        """Score the stored days and offer what qualifies at the price now.

        Args:
            session: Open DB session.
            live: False when there are no live prices to ask for. The trades
                then wait for the next daily open instead.
            quick: Leave out what only a scheduled scan needs: storing the
                scores for later study, and the watchlist.
        """
        generator = SignalGenerator(self._params)
        scan = ScoringEngine(self._params).scan(session, persist=not quick)
        market = BinanceMarket()
        if live and self._binance is not None:
            market = self._binance.read()

        def cannot_short(symbol: str) -> str:
            price = self._price(self._ingestion.today, symbol) if live else None
            return short_problem(market, symbol, price, self._params)

        signals = generator.generate(session, scan, cannot_short)
        # The watchlist is about buys that almost qualified, so an open short
        # must not hide it.
        watchlist = [] if quick else generator.watchlist(
            session, scan, n_signals=sum(s.side is Side.LONG for s in signals)
        )
        # Coins are chosen from finished days, but offered at the price now.
        today: dict[str, Candle] = {}
        if live:
            today = self._ingestion.refresh_today(
                session, {s.symbol for s in [*signals, *watchlist]}
            )
        offered, refused = self._at_live_prices(signals, today)
        return _Findings(
            scan=scan, generator=generator, market=market, today=today, signals=signals,
            watchlist=watchlist, offered=offered, refused=refused, cannot_short=cannot_short,
        )

    def _cards(self, market: BinanceMarket) -> CardWriter:
        return CardWriter(
            self._params, source=get_settings().exchange_id.capitalize(),
            market=None if self._binance is None else market,
        )

    # ------------------------------------------------------------------
    def _at_live_prices(
        self, signals: list[TradeSignal], today: dict[str, Candle]
    ) -> tuple[list[TradeSignal], list[tuple[TradeSignal, str]]]:
        """(signals at the price now, signals that cannot be offered and why)."""
        if self._ingestion is None:
            return signals, []
        offered: list[TradeSignal] = []
        refused: list[tuple[TradeSignal, str]] = []
        for signal in signals:
            live, problem = at_live_price(signal, self._price(today, signal.symbol))
            if live is None:
                refused.append((signal, problem))
            else:
                offered.append(live)
        return offered, refused

    @staticmethod
    def _price(today: dict[str, Candle], symbol: str) -> float | None:
        """What a coin costs right now, if the exchange just told us."""
        candle = today.get(symbol)
        return candle.close if candle is not None else None

    # ------------------------------------------------------------------
    def _short_book(
        self,
        session: Session,
        trader: PaperTrader,
        opened: int,
        closed: int,
        trades: list[OpenTrade],
    ) -> ShortBook | None:
        """Figures for the short-selling test, or None when there is nothing.

        Shown while the test is on, and afterwards for as long as a trade
        from it is still on record: switching it off must not hide losses.
        """
        stats = trader.ledger_stats(session, Side.SHORT)
        has_history = any(stats[key] for key in ("open", "pending", "closed"))
        if not self._params.shorts.enabled and not has_history:
            return None
        pending = trader.pending_positions(session, Side.SHORT)
        return ShortBook(
            opened=opened, closed=closed, stats=stats, trades=trades,
            waiting=[symbol for _, symbol in trader.with_symbols(session, pending)],
        )

    # ------------------------------------------------------------------
    def _price_warning(self, ingested: bool, newest_bar: datetime) -> str:
        """A line for the message when this cycle used old prices, else "".

        The cycle deliberately survives a failed download and scans what is
        stored. That is right for one missed run and wrong if it goes on
        quietly for weeks, so the message has to say it is happening.
        """
        lines: list[str] = []
        if self._ingestion is not None and not ingested:
            lines.append("WARNING: new prices could not be downloaded this time")
        if newest_bar.tzinfo is None:
            newest_bar = newest_bar.replace(tzinfo=timezone.utc)
        age = datetime.now(timezone.utc) - newest_bar
        if age > timedelta(hours=self._params.market_data.max_price_age_hours):
            lines.append(
                f"WARNING: newest price is from {newest_bar:%d %b %Y}, "
                f"so everything below is out of date"
            )
        return "".join(f"\n{line}" for line in lines)
