"""One recommendation, given twice: for spot and for Binance futures.

A card is read on a phone by somebody who may act on it, so each half can be
typed into the app as it stands, and whatever could cost more than the stop
suggests is said in the half it belongs to.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from alpha_engine.core.display import format_on_tick, format_price
from alpha_engine.core.side import Side
from alpha_engine.notifications.telegram import NOT_ADVICE, reason_lines
from alpha_engine.signals.schemas import TradeSignal
from alpha_engine.signals.venues import Answer, BinanceOffer, FuturesTrade, Trade


def format_recommendation(
    signal: TradeSignal,
    offer: BinanceOffer,
    *,
    entry: float | None,
    when: str,
    hold: str,
    source: str,
    warning: str = "",
    began: str = "",
) -> str:
    """A recommended trade, as it would be made on Binance.

    Args:
        signal: The trade, at the live price of the scanned exchange.
        offer: The same trade at Binance's prices.
        entry: The recorded entry of the paper trade, if it was opened.
        when: When the prices were read.
        hold: How long the trade is expected to last.
        source: The scanned exchange, whose prices the record follows.
        warning: Printed first, so nobody has to scroll to find it.
        began: When the paper trade began, if that was not just now.
    """
    is_short = signal.side is Side.SHORT
    moved = 0.0 if entry is None else entry - signal.entry_price
    both = offer.spot.trade is not None and offer.futures.trade is not None
    sections = [
        [
            f"PAPER TEST — {'SHORT' if is_short else 'BUY'} {signal.symbol}",
            warning,
            "A short earns if the price falls and loses if it rises." if is_short else "",
        ],
        _spot(signal, offer.spot, when),
        _futures(signal, offer.futures, when),
        [
            f"size  {signal.position_fraction:.0%} of the money you set aside for this."
            + (" Take spot or futures, not both." if both else ""),
            f"hold  {hold}",
            "why:",
            *reason_lines(signal),
        ],
        [
            f"My own record follows {source}'s prices: "
            f"entry {format_price(signal.entry_price + moved)}, "
            f"stop {format_price(signal.stop_price + moved)}, "
            f"target {format_price(signal.target_price + moved)}, "
            f"size ${signal.position_size_usd:,.0f} of paper money."
            + (f" It began at {began}." if began else ""),
            NOT_ADVICE,
        ],
    ]
    return "\n\n".join("\n".join(line for line in part if line) for part in sections)


def _spot(signal: TradeSignal, answer: Answer, when: str) -> list[str]:
    """The trade on spot, or why there is none."""
    if answer.refusal:
        return [f"SPOT: no trade. {answer.refusal}."]
    title = f"SPOT: buy {signal.symbol}"
    if answer.trade is None:
        return [title, _unread(answer)]
    return [title, *_levels(answer.trade, format_price, when)]


def _futures(signal: TradeSignal, answer: Answer, when: str) -> list[str]:
    """The trade on futures, with what a contract adds to its cost and danger."""
    action = "short (sell first)" if signal.side is Side.SHORT else "long (buy first)"
    trade = answer.trade
    if answer.refusal:
        return [f"BINANCE FUTURES: no trade. {answer.refusal}."]
    if not isinstance(trade, FuturesTrade):
        return [f"BINANCE FUTURES: {signal.symbol}, {action}", _unread(answer)]

    def on_tick(price: float) -> str:
        return format_on_tick(price, trade.tick)

    pays = trade.funding_per_day < 0
    funding = (
        f"funding  you {'pay' if pays else 'receive'} about "
        f"{abs(trade.funding_per_day):.2%} of the trade a day. It changes often."
    )
    if pays and -trade.funding_per_day > trade.funding_counted:
        counted = f"counts only {trade.funding_counted:.2%}" if trade.funding_counted else (
            "does not count it"
        )
        funding += f" My record {counted}."
    return [
        f"BINANCE FUTURES: {trade.symbol}, {action}",
        f"(its prices are for {trade.units:,} {signal.symbol})" if trade.units > 1 else "",
        *_levels(trade, on_tick, when),
        f"leverage  1x, which means none. Above {trade.max_leverage}x, Binance may close the "
        f"trade before your stop.",
        funding,
        f"smallest order  ${trade.min_order_usd:,.2f}. To keep to the size below you need at "
        f"least ${math.ceil(trade.min_capital_usd):,} set aside.",
    ]


def _levels(trade: Trade, show: Callable[[float], str], when: str) -> list[str]:
    """Entry, stop and target, with how far away the last two are."""

    def away(price: float) -> str:
        change = price / trade.entry - 1
        return f"{abs(change):.1%} {'above' if change > 0 else 'below'} entry"

    return [
        f"entry   {show(trade.entry)}  (price at {when})",
        f"stop    {show(trade.stop)}  ({away(trade.stop)}: take the loss)",
        f"target  {show(trade.target)}  ({away(trade.target)}: take the profit)",
    ]


def _unread(answer: Answer) -> str:
    return (
        f"I could not read the price on Binance: {answer.unread}. The numbers are in my "
        f"record below. Check them against the price in your app."
    )
