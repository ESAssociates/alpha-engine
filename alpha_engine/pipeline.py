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
from alpha_engine.core.logging import get_logger
from alpha_engine.market_data.ingestion import IngestionService
from alpha_engine.notifications.policy import (
    record_watchlist_sent,
    should_send_watchlist,
)
from alpha_engine.notifications.telegram import (
    TelegramNotifier,
    format_cycle_summary,
    format_position_event,
    format_signal,
)
from alpha_engine.scoring.engine import ScoringEngine
from alpha_engine.signals.generator import SignalGenerator
from alpha_engine.signals.paper import PaperTrader
from alpha_engine.signals.schemas import TradeSignal

log = get_logger(__name__)


class CycleSummary(BaseModel):
    """What one full cycle did."""

    ingested: bool
    regime: str
    n_scored: int
    n_signals: int
    n_watchlist: int = 0
    n_paper_opened: int
    n_paper_closed: int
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
        watchlist: list[TradeSignal] = generator.watchlist(
            session, scan, n_signals=len(signals)
        )

        trader = PaperTrader(self._params)
        closed = trader.update(session)          # fill pending, manage open
        opened = trader.open_from_signals(session, signals)
        ledger = trader.ledger_stats(session)

        # ---- decide what is worth saying ------------------------------
        summary = format_cycle_summary(
            scan.regime, len(scan.scores), len(signals),
            len(opened), len(closed), ledger, len(watchlist),
            skips=trader.last_skips,
            open_marks=trader.open_position_marks(session),
        )
        summary += self._price_warning(ingested, scan.regime.as_of)
        messages = [summary]

        # Signals and position events are always newsworthy.
        # A declined signal still gets a card — it is research output —
        # but the card must say no position was opened.
        declined = dict(trader.last_skips)
        messages.extend(
            format_signal(s, declined_reason=declined.get(s.symbol, ""))
            for s in signals
        )
        messages.extend(format_position_event(t, session) for t in closed)

        # Watchlist repeats are not. Send on change, or once daily.
        watch_symbols = [w.symbol for w in watchlist]
        send_watch, why = should_send_watchlist(session, watch_symbols)
        watch_included = bool(watchlist and send_watch)
        if watch_included:
            log.info("watchlist notified: %s", why)
            messages.extend(format_signal(w) for w in watchlist)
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
            n_signals=len(signals),
            n_watchlist=len(watchlist),
            n_paper_opened=len(opened),
            n_paper_closed=len(closed),
            ledger=ledger,
            notified=sent > 0,
        )
        log.info("cycle done: %s", summary.model_dump())
        return summary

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
