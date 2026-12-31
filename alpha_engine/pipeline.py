"""The full automated research cycle.

    ingest -> scan -> signals -> paper open -> paper update -> notify

Each stage is optional-failure-isolated where sensible: a Telegram outage
never loses research output (it's all in the database), and ingestion
failures still allow scanning yesterday's data.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from alpha_engine.config import Parameters, get_parameters
from alpha_engine.core.display import format_time
from alpha_engine.core.logging import get_logger
from alpha_engine.core.side import Side
from alpha_engine.market_data.ingestion import IngestionService
from alpha_engine.notifications.policy import (
    record_watchlist_sent,
    should_send_watchlist,
)
from alpha_engine.notifications.telegram import (
    ShortBook,
    TelegramNotifier,
    format_cycle_summary,
    format_position_event,
    format_signal,
    format_trade_started,
)
from alpha_engine.scoring.engine import ScoringEngine
from alpha_engine.signals.generator import SignalGenerator
from alpha_engine.signals.paper import PaperTrader, next_start
from alpha_engine.signals.schemas import TradeSignal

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


class Pipeline:
    """Chains all stages of the automated cycle."""

    def __init__(
        self,
        ingestion: IngestionService | None = None,
        notifier: TelegramNotifier | None = None,
        params: Parameters | None = None,
    ) -> None:
        """Args:
        ingestion: Optional; None skips the ingestion stage (offline runs).
        notifier: Defaults to env-configured Telegram notifier.
        params: Configuration root.
        """
        self._params = params or get_parameters()
        self._ingestion = ingestion
        self._notifier = notifier or TelegramNotifier()

    def run(self, session: Session) -> CycleSummary:
        """Execute one full cycle and return what happened."""
        ingested = False
        if self._ingestion is not None:
            run = self._ingestion.run(session)
            ingested = run.status == "success"

        generator = SignalGenerator(self._params)
        scan = ScoringEngine(self._params).scan(session)
        signals: list[TradeSignal] = generator.generate(session, scan)
        buys = [s for s in signals if s.side is Side.LONG]
        shorts = [s for s in signals if s.side is Side.SHORT]
        # The watchlist is about buys that almost qualified, so an open short
        # must not hide it.
        watchlist: list[TradeSignal] = generator.watchlist(
            session, scan, n_signals=len(buys)
        )

        today = self._ingestion.today if self._ingestion is not None else {}
        trader = PaperTrader(self._params, today=today)
        closed = trader.update(session)          # fill pending, manage open
        opened = trader.open_from_signals(session, signals)
        ledger = trader.ledger_stats(session, Side.LONG)

        # ---- decide what is worth saying ------------------------------
        declined = dict(trader.last_skips)
        short_symbols = {s.symbol for s in shorts}
        opened_buys = [t for t in opened if t.side == Side.LONG.value]
        closed_buys = [t for t in closed if t.side == Side.LONG.value]
        short_book = self._short_book(
            session, trader,
            opened=len(opened) - len(opened_buys), closed=len(closed) - len(closed_buys),
        )
        idle = not shorts and not trader.live_positions(session, Side.SHORT)
        if short_book and self._params.shorts.enabled and idle:
            short_book.idle_reason = generator.why_no_shorts(session, scan)
        summary = format_cycle_summary(
            scan.regime, len(scan.scores), len(buys),
            len(opened_buys), len(closed_buys), ledger, len(watchlist),
            skips=[(sym, why) for sym, why in trader.last_skips if sym not in short_symbols],
            open_marks=trader.open_position_marks(session, Side.LONG),
            no_buys="" if buys else generator.why_no_buys(scan),
            shorts=short_book,
            display=self._params.display,
        )
        summary += self._price_warning(ingested, scan.regime.as_of)
        messages = [summary]

        def card(signal: TradeSignal, **extra: str) -> str:
            """A card priced at this moment, with the time the trade begins."""
            quote = today.get(signal.symbol)
            begins = next_start(signal.created_at, self._params.scoring.timeframe)
            return format_signal(
                signal,
                price_now=quote.close if quote else None,
                starts=format_time(begins, self._params.display),
                **extra,
            )

        # Buys and position events are always newsworthy.
        # A declined buy still gets a card — it is research output —
        # but the card must say no position was opened.
        messages.extend(card(s, declined_reason=declined.get(s.symbol, "")) for s in buys)
        # The same few coins stay weakest for weeks, so a short is announced
        # once, when it opens. Repeats and refusals are in the journal.
        messages.extend(
            card(s, warning=self._params.shorts.warning)
            for s in shorts
            if s.symbol not in declined
        )
        messages.extend(
            format_trade_started(t, session, format_time(when, self._params.display))
            for t, when in trader.last_started
        )
        messages.extend(format_position_event(t, session) for t in closed)

        # Watchlist repeats are not. Send on change, or once daily.
        watch_symbols = [w.symbol for w in watchlist]
        send_watch, why = should_send_watchlist(session, watch_symbols)
        watch_included = bool(watchlist and send_watch)
        if watch_included:
            log.info("watchlist notified: %s", why)
            messages.extend(card(w) for w in watchlist)
        elif watchlist:
            log.info("watchlist suppressed: %s", why)
            messages[0] = summary + f"\nwatchlist unchanged ({len(watchlist)} names)"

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
    def _short_book(
        self, session: Session, trader: PaperTrader, opened: int, closed: int
    ) -> ShortBook | None:
        """Figures for the short-selling test, or None when there is nothing.

        Shown while the test is on, and afterwards for as long as a trade
        from it is still on record: switching it off must not hide losses.
        """
        stats = trader.ledger_stats(session, Side.SHORT)
        has_history = any(stats[key] for key in ("open", "pending", "closed"))
        if not self._params.shorts.enabled and not has_history:
            return None
        return ShortBook(
            opened=opened, closed=closed, stats=stats,
            marks=trader.open_position_marks(session, Side.SHORT),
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
