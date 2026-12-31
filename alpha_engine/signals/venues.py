"""Where a signal can be traded on Binance, and at which numbers.

A signal says: this coin, up or down, stop this far away. This module turns it
into something that can be typed into Binance, once for each market.

    spot       the coin itself; it can only be bought
    futures    a contract on its price; it can be bought, or sold first

Nothing here decides whether a trade is good, with one exception: a short that
cannot be made on Binance is no use to somebody who trades there, so it should
not take a place from one that can.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import TypeVar

from alpha_engine.config import Parameters
from alpha_engine.config.settings import BinanceParams
from alpha_engine.core.side import Side, risk_per_unit
from alpha_engine.market_data.quality import TIMEFRAME_DELTAS
from alpha_engine.market_data.schemas import BinanceMarket, FuturesContract, Listing
from alpha_engine.signals.rules import at_live_price
from alpha_engine.signals.schemas import TradeSignal

_L = TypeVar("_L", bound=Listing)

NO_SHORT_ON_SPOT = "On spot you can only buy, and this trade earns when the price falls"


@dataclass(frozen=True)
class Trade:
    """A signal at one market's own price."""

    symbol: str
    entry: float
    stop: float
    target: float


@dataclass(frozen=True)
class FuturesTrade(Trade):
    """The same, with everything a futures contract adds."""

    units: int
    tick: Decimal
    #: Share of the trade received each day. Below zero it is paid.
    funding_per_day: float
    #: The daily cost that the paper record charges.
    funding_counted: float
    max_leverage: int
    min_order_usd: float
    #: Money needed for the smallest order to be the recommended share of it.
    min_capital_usd: float


@dataclass(frozen=True)
class Answer:
    """What one market says to a signal. Exactly one of the three is set."""

    trade: Trade | None = None
    refusal: str = ""
    """Why the trade cannot be made there."""
    unread: str = ""
    """Why nobody knows: the market could not be read."""


@dataclass(frozen=True)
class BinanceOffer:
    """Both halves of one recommendation."""

    spot: Answer
    futures: Answer


# ----------------------------------------------------------------------


def binance_offer(
    market: BinanceMarket, signal: TradeSignal, params: Parameters
) -> BinanceOffer:
    """The signal as a spot trade and as a futures trade."""
    return BinanceOffer(
        spot=_on_spot(market, signal, params), futures=_on_futures(market, signal, params)
    )


def short_problem(
    market: BinanceMarket, coin: str, price: float | None, params: Parameters
) -> str:
    """Why this coin cannot be shorted on Binance, or "" when it can.

    Also "" when the contracts could not be read: unknown is not impossible.
    """
    if market.futures is None:
        return ""
    return _find_contract(market.futures, coin, price, params)[1]


def max_leverage(stop_distance: float, params: BinanceParams) -> int:
    """The most leverage that still lets the stop be reached first.

    At a leverage of 5, a trade of $100 is backed by $20. Binance closes it by
    force once losses have eaten those $20 down to the maintenance margin. With
    no leverage that point is too far away to matter.
    """
    return max(1, int(1 / (params.stop_buffer * stop_distance + params.maintenance_margin)))


# ----------------------------------------------------------------------


def _on_spot(market: BinanceMarket, signal: TradeSignal, params: Parameters) -> Answer:
    if signal.side is Side.SHORT:
        return Answer(refusal=NO_SHORT_ON_SPOT)
    if market.spot is None:
        return Answer(unread=market.spot_problem)
    listing, problem = _find(market.spot, signal.symbol, signal.entry_price, params.binance)
    if listing is None:
        return Answer(refusal=problem or f"{signal.symbol} is not sold on Binance spot")
    trade, problem = _at(listing, signal)
    return Answer(trade=trade, refusal=problem)


def _on_futures(market: BinanceMarket, signal: TradeSignal, params: Parameters) -> Answer:
    if market.futures is None:
        return Answer(unread=market.futures_problem)
    contract, problem = _find_contract(
        market.futures, signal.symbol, signal.entry_price, params
    )
    if contract is None:
        return Answer(refusal=problem)
    trade, problem = _at(contract, signal)
    if trade is None:
        return Answer(refusal=problem)

    per_day = contract.funding_rate * 24 / contract.funding_hours
    is_short = signal.side is Side.SHORT
    stop_distance = risk_per_unit(signal.side, trade.entry, trade.stop) / trade.entry
    return Answer(
        trade=FuturesTrade(
            symbol=trade.symbol, entry=trade.entry, stop=trade.stop, target=trade.target,
            units=contract.units,
            tick=contract.tick,
            # Above zero, buyers pay it and short sellers receive it.
            funding_per_day=-signal.side.sign * per_day,
            funding_counted=(
                params.backtest.short_funding_bps_per_day / 10_000.0 if is_short else 0.0
            ),
            max_leverage=max_leverage(stop_distance, params.binance),
            min_order_usd=contract.min_order_usd,
            min_capital_usd=contract.min_order_usd / signal.position_fraction,
        )
    )


def _find(
    listings: Mapping[str, _L], coin: str, price: float | None, params: BinanceParams
) -> tuple[_L | None, str]:
    """The listing of a coin, unless it is another coin with the same name."""
    listing = listings.get(coin)
    if listing is None:
        return None, ""
    if price is not None:
        gap = abs(listing.price / listing.units / price - 1)
        if gap > params.max_price_gap:
            return None, (
                f"{coin} costs {gap:.0%} more or less on Binance, "
                f"so that may be a different coin with the same name"
            )
    return listing, ""


def _find_contract(
    contracts: Mapping[str, FuturesContract], coin: str, price: float | None, params: Parameters
) -> tuple[FuturesContract | None, str]:
    """A contract that will still exist when the trade ends, or why there is none."""
    contract, problem = _find(contracts, coin, price, params.binance)
    if contract is None:
        return None, problem or f"Binance has no futures contract for {coin}"
    longest = TIMEFRAME_DELTAS[params.scoring.timeframe] * params.risk.max_holding_bars
    if contract.ends_at <= datetime.now(timezone.utc) + longest:
        return None, f"Binance removes its {coin} contract on {contract.ends_at:%d %b %Y}"
    return contract, ""


def _at(listing: Listing, signal: TradeSignal) -> tuple[Trade | None, str]:
    """The signal's entry, stop and target, moved to this market's price."""
    moved, problem = at_live_price(signal, listing.price / listing.units)
    if moved is None:
        return None, f"On Binance, {problem}"
    return (
        Trade(
            symbol=listing.symbol,
            entry=listing.price,
            stop=moved.stop_price * listing.units,
            target=moved.target_price * listing.units,
        ),
        "",
    )
