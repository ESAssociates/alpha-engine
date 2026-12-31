"""Chooses the right card for a signal or a trade, and fills it in.

A trade that is recommended is shown at Binance's prices, for spot and for
futures. Everything else is not something to act on, and gets the plain card.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from alpha_engine.config import Parameters
from alpha_engine.core.display import format_price, format_time
from alpha_engine.core.side import Side, gross_pnl, risk_per_unit
from alpha_engine.database.models import PaperTrade
from alpha_engine.market_data.quality import TIMEFRAME_DELTAS
from alpha_engine.market_data.schemas import BinanceMarket
from alpha_engine.notifications.binance_card import format_recommendation
from alpha_engine.notifications.telegram import format_signal, format_trade_started
from alpha_engine.signals.paper import next_start
from alpha_engine.signals.rules import at_live_price
from alpha_engine.signals.schemas import TradeSignal
from alpha_engine.signals.venues import binance_offer


class CardWriter:
    """Writes the cards of one cycle."""

    def __init__(self, params: Parameters, source: str, market: BinanceMarket | None) -> None:
        """Args:
        params: Configuration root.
        source: The scanned exchange, whose prices the record follows.
        market: What Binance offers, or None when it is not used.
        """
        self._params = params
        self._source = source
        self._market = market

    def has_futures(self, signal: TradeSignal) -> bool:
        """Can this signal also be traded as a Binance future?"""
        if self._market is None:
            return False
        return binance_offer(self._market, signal, self._params).futures.trade is not None

    def for_signal(
        self, signal: TradeSignal, entry: float | None = None, declined_reason: str = ""
    ) -> str:
        """A card with the recorded entry, or when the trade will begin.

        Args:
            signal: Any signal, also from the watchlist.
            entry: The recorded entry, when a paper trade was opened.
            declined_reason: Why none was opened, when it was refused.
        """
        recommended = signal.actionable and not declined_reason
        if recommended and self._market is not None:
            return self._recommendation(
                self._market, signal,
                f"My own record follows {self._source}'s prices: {_numbers(signal, entry)}.",
            )
        begins = next_start(signal.created_at, self._params.scoring.timeframe)
        return format_signal(
            signal,
            declined_reason=declined_reason,
            warning=self._warning(signal.side) if recommended else "",
            entry=entry,
            when=self._time(signal.created_at),
            starts=self._time(begins),
        )

    def for_started(
        self, session: Session, trade: PaperTrade, symbol: str, began: datetime,
        price: float | None,
    ) -> str:
        """A trade that had to wait, now that it has begun.

        It was announced without a price, so this is the first card that can
        be followed. It is therefore written like a new recommendation.
        """
        if self._market is not None and trade.status == "open":
            offered, _ = at_live_price(self._as_signal(trade, symbol), price)
            if offered is not None:
                return self._recommendation(
                    self._market, offered.model_copy(update={"chosen_at_close": None}),
                    f"My own record follows {self._source}'s prices: "
                    f"{_numbers(offered, trade.entry_price)}. It began at {self._time(began)}.",
                )
        return format_trade_started(trade, session, self._time(began))

    def for_now(self, signal: TradeSignal, trade: PaperTrade, began: datetime) -> str:
        """A trade that somebody asked for between two scans.

        Args:
            signal: The trade as it would be started now.
            trade: The paper trade on the same coin, running or waiting.
            began: When that one began, or will begin.
        """
        if trade.status == "open":
            record = (
                f"My own record has been in this trade since {self._time(began)}, "
                f"from {format_price(trade.entry_price)}."
            )
        else:
            record = f"My own record starts this trade at {self._time(began)}."
        if self._market is None:
            return f"{self.for_signal(signal)}\n{record}"
        return self._recommendation(
            self._market, signal,
            f"At {self._source}'s price the same trade is: {_numbers(signal)}. {record}",
        )

    # ------------------------------------------------------------------
    def _recommendation(self, market: BinanceMarket, signal: TradeSignal, record: str) -> str:
        bar = TIMEFRAME_DELTAS[self._params.scoring.timeframe]
        days = signal.expected_holding_bars * bar / timedelta(days=1)
        return format_recommendation(
            signal, binance_offer(market, signal, self._params),
            when=self._time(signal.created_at), hold=f"about {days:.0f} days",
            record=record, warning=self._warning(signal.side),
        )

    def _as_signal(self, trade: PaperTrade, symbol: str) -> TradeSignal:
        """The recorded trade, in the form that prices are worked out from."""
        side = Side(trade.side)
        reward = gross_pnl(side, trade.entry_price, trade.target_price, 1.0)
        return TradeSignal(
            symbol=symbol, side=side, created_at=datetime.now(timezone.utc),
            regime=trade.regime_at_entry,
            entry_price=trade.entry_price, stop_price=trade.stop_price,
            target_price=trade.target_price,
            risk_reward=reward / risk_per_unit(side, trade.entry_price, trade.stop_price),
            composite_score=trade.composite_at_entry, confidence=trade.confidence,
            position_size_usd=trade.size_usd,
            position_fraction=trade.size_usd / self._params.risk.paper_capital_usd,
            expected_holding_bars=self._params.signals.expected_holding_bars,
            reasoning=trade.reasoning.split("\n"),
        )

    def _warning(self, side: Side) -> str:
        book = self._params.signals if side is Side.LONG else self._params.shorts
        return book.warning

    def _time(self, moment: datetime) -> str:
        return format_time(moment, self._params.display)


def _numbers(signal: TradeSignal, entry: float | None = None) -> str:
    """The trade at the scanned exchange's price.

    ``entry`` is what the ledger recorded, after a small trading cost. The stop
    and target move with it, so the card and the record agree to the last digit.
    """
    moved = 0.0 if entry is None else entry - signal.entry_price
    return (
        f"entry {format_price(signal.entry_price + moved)}, "
        f"stop {format_price(signal.stop_price + moved)}, "
        f"target {format_price(signal.target_price + moved)}, "
        f"size ${signal.position_size_usd:,.0f} of paper money"
    )
