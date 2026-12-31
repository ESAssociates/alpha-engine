"""The message for somebody who asks what can be traded right now."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field

from alpha_engine.config.settings import DisplayParams
from alpha_engine.core.display import format_time


class SignalsNow(BaseModel):
    """What qualifies at this moment."""

    buys: list[str] = Field(default_factory=list)
    shorts: list[str] = Field(default_factory=list)
    no_buys: str = ""
    no_shorts: str = ""
    """One sentence each, printed only when there are none."""
    left_out: list[tuple[str, str]] = Field(default_factory=list)
    """Coins that qualify but are not recommended, and why."""
    running: list[str] = Field(default_factory=list)
    """Trades in the record that would not be started today."""
    spot_problem: str = ""
    futures_problem: str = ""
    """Why Binance could not be read, when it could not."""


def format_signals_now(news: SignalsNow, display: DisplayParams) -> str:
    """The summary that goes ahead of the cards."""
    lines = [
        "SIGNALS RIGHT NOW",
        format_time(datetime.now(timezone.utc), display),
        "",
        f"SPOT: {_count(news.buys, 'buy')}" if news.buys
        else f"SPOT: nothing to buy, because {news.no_buys}",
        f"BINANCE FUTURES: {_count(news.shorts, 'short')}" if news.shorts
        else f"BINANCE FUTURES: nothing to short, because {news.no_shorts}",
    ]
    if news.buys:
        lines.append("Each buy can be made on spot or on futures. Take one, not both.")
    for market, problem in (("spot", news.spot_problem), ("futures", news.futures_problem)):
        if problem:
            lines.append(f"WARNING: Binance's {market} prices could not be read: {problem}.")
    if news.left_out:
        lines.append(
            "Left out: " + "; ".join(f"{symbol} ({why})" for symbol, why in news.left_out)
        )
    if news.running:
        lines.append(
            f"Still running, but too late to start now: {', '.join(news.running)}"
        )
    return "\n".join(lines)


def _count(symbols: list[str], action: str) -> str:
    each = "One message for each." if len(symbols) > 1 else "See the next message."
    return f"{len(symbols)} to {action}: {', '.join(symbols)}. {each}"
