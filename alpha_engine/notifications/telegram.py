"""Telegram delivery of research output.

Formatting is pure functions (unit-testable, no network). Sending is a
thin httpx wrapper that degrades gracefully: if no bot token or chat id
is configured the notifier logs and returns False — a missing Telegram
setup must never break the research cycle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from alpha_engine.config import get_settings
from alpha_engine.config.settings import DisplayParams
from alpha_engine.core.display import format_dollars, format_price
from alpha_engine.core.logging import get_logger
from alpha_engine.core.side import Side, risk_per_unit
from alpha_engine.notifications.policy import heartbeat_line
from alpha_engine.scoring.schemas import RegimeState
from alpha_engine.signals.schemas import OpenTrade, TradeSignal

log = get_logger(__name__)

_API = "https://api.telegram.org"
NOT_ADVICE = "Research signal, not financial advice."
_MAX_LEN = 4000  # Telegram hard limit is 4096; margin for safety
_MAX_CAPTION = 1024  # Telegram's own limit for a file caption


# ---------------------------------------------------------------- formatting


def _levels(signal: TradeSignal, entry: float | None, when: str) -> list[str]:
    """Price, entry, stop and target lines.

    ``entry`` is what the ledger recorded: the live price less a small trading
    cost. The stop and target move with it, so the card and the record agree
    to the last digit.
    """
    lines: list[str] = []
    note = "the last daily close, NOT a live price"
    if signal.is_live:
        lines.append(f"live price {format_price(signal.entry_price)}" + (f" at {when}" if when else ""))
        note = ""
    moved = 0.0
    if entry is not None:
        moved = entry - signal.entry_price
        note = f"the live price after a {abs(moved) / signal.entry_price:.2%} trading cost"
    if signal.side is Side.SHORT:
        at_stop, at_target = "above entry: the loss", "below entry: the profit"
    else:
        at_stop, at_target = "below entry: the loss", "above entry: the profit"
    return [
        *lines,
        f"entry   {format_price(signal.entry_price + moved)}" + (f"  ({note})" if note else ""),
        f"stop    {format_price(signal.stop_price + moved)}  ({at_stop} is taken here)",
        f"target  {format_price(signal.target_price + moved)}  ({at_target} is taken here, "
        f"R:R {signal.risk_reward:.1f})",
    ]


def reason_lines(signal: TradeSignal) -> list[str]:
    """Why the coin was chosen, starting with which price that was based on."""
    reasons = list(signal.reasoning)
    if signal.chosen_at_close is not None:
        change = signal.entry_price / signal.chosen_at_close - 1
        since = "has not moved" if abs(change) < 0.0005 else (
            f"has {'risen' if change > 0 else 'fallen'} {abs(change):.1%}"
        )
        reasons.append(
            f"Chosen from the last daily close, {format_price(signal.chosen_at_close)}; "
            f"the price {since} since"
        )
    return [f"  - {r}" for r in reasons]


def _start_line(starts: str) -> list[str]:
    """For a trade without a live price: when it begins, and at what price."""
    if not starts:
        return []
    return [f"starts  {starts}, at the price at that moment. I will send the exact numbers then."]


def format_signal(
    signal: TradeSignal,
    declined_reason: str = "",
    warning: str = "",
    entry: float | None = None,
    when: str = "",
    starts: str = "",
) -> str:
    """One trade card as plain text (actionable or watchlist).

    ``declined_reason`` marks a signal that QUALIFIED but was not taken.
    Without it the card is indistinguishable from a position that was
    actually opened: same entry, same stop, same target, same size — and
    a reader has no way to tell a trade from a hypothetical.

    ``warning`` is printed at the top of a trade that is recommended. It looks
    like any other trade in the chat, so the card says what it is first.

    ``entry`` is the recorded entry of a trade that has begun and ``when`` the
    time of its price. ``starts`` is for a trade that has not begun yet.
    """
    levels = _levels(signal, entry, when)
    if signal.side is Side.SHORT:
        return _format_short(signal, declined_reason, warning, levels, starts)
    if not signal.actionable:
        header = f"[WATCHLIST] {signal.symbol} — not actionable this regime"
    elif declined_reason:
        header = f"[NOT TAKEN] {signal.symbol} — LONG qualified but was declined"
    else:
        header = f"{signal.symbol} — LONG  (confidence {signal.confidence:.0%})"
    waits = signal.actionable and not declined_reason and not signal.is_live
    lines = [
        header,
        *([warning] if warning else []),
        *(_start_line(starts) if waits else []),
        *levels,
        f"size    ${signal.position_size_usd:,.0f} ({signal.position_fraction:.0%} of capital)",
        f"hold    ~{signal.expected_holding_bars} bars",
        "why:",
        *reason_lines(signal),
    ]
    if declined_reason:
        lines.append(f"NOT OPENED: {declined_reason}")
        lines.append("These are the levels it WOULD have used. No position exists.")
    lines.append(NOT_ADVICE)
    return "\n".join(lines)


def _format_short(
    signal: TradeSignal, declined_reason: str, warning: str, levels: list[str], starts: str
) -> str:
    """A short card. Says in words which way each price is."""
    status = f"NOT OPENED: {declined_reason}" if declined_reason else ""
    waits = not declined_reason and not signal.is_live
    lines = [
        f"PAPER TEST — SHORT {signal.symbol}",
        warning,
        "A short earns if the price falls and loses if it rises.",
        *(_start_line(starts) if waits else []),
        *levels,
        f"size    ${signal.position_size_usd:,.0f} ({signal.position_fraction:.0%} of paper capital)",
        f"hold    ~{signal.expected_holding_bars} bars",
        "why:",
        *reason_lines(signal),
        status,
        NOT_ADVICE,
    ]
    return "\n".join(line for line in lines if line)


def _trade_name(trade, session) -> tuple[str, Side]:
    """How a paper trade is called in messages, and its direction."""
    from alpha_engine.database.models import Asset

    asset = session.get(Asset, trade.asset_id)
    symbol = asset.symbol if asset else "?"
    side = Side(trade.side or Side.LONG.value)
    return (f"{symbol} short (paper test)" if side is Side.SHORT else symbol), side


def format_trade_started(trade, session, started: str) -> str:
    """The real entry, stop and target, sent once the trade has them.

    The card that announced it could only estimate these. Without this
    message the owner never saw the numbers the result is judged by.
    """
    label, side = _trade_name(trade, session)
    at_stop, at_target = ("above", "below") if side is Side.SHORT else ("below", "above")
    return "\n".join(
        [
            f"STARTED {label} — paper trade",
            f"entry   {format_price(trade.entry_price)}",
            f"stop    {format_price(trade.stop_price)}  ({at_stop} entry: the loss is taken here)",
            f"target  {format_price(trade.target_price)}  ({at_target} entry: the profit is "
            f"taken here)",
            f"size    ${trade.size_usd:,.0f}",
            f"started {started}. These numbers are final.",
        ]
    )


def format_position_event(trade, session) -> str:
    """A closed paper position — always newsworthy, never suppressed."""
    label, side = _trade_name(trade, session)
    pnl = trade.pnl_usd or 0.0
    risk = risk_per_unit(side, trade.entry_price, trade.stop_price) * (trade.quantity or 0.0)
    r_mult = pnl / risk if risk > 0 else 0.0
    verdict = "WIN" if pnl > 0 else "LOSS"
    return "\n".join(
        [
            f"CLOSED {label} — {verdict} ({trade.exit_reason})",
            f"entry  {format_price(trade.entry_price)}",
            f"exit   {format_price(trade.exit_price)}",
            f"pnl    ${pnl:,.2f}  ({r_mult:+.2f}R)",
            f"fees   ${trade.fees_usd or 0:,.2f}",
            f"held   {trade.bars_held} bars",
        ]
    )



def format_cycle_summary(
    regime: RegimeState,
    n_scored: int,
    n_signals: int,
    n_opened: int,
    n_closed: int,
    ledger: dict[str, float],
    n_watchlist: int = 0,
    watchlist_note: str = "",
    skips: list[tuple[str, str]] | None = None,
    holding: list[OpenTrade] | None = None,
    no_buys: str = "",
    shorts: ShortBook | None = None,
    binance: BinanceNews | None = None,
    display: DisplayParams | None = None,
) -> str:
    """Header message summarizing one full cycle.

    Every number up to the ledger line describes the BUY book only. Shorts
    get their own lines, so neither record can hide behind the other. With
    ``binance`` the two are also given headings: spot, and futures.
    """
    watch = f" | watchlist: {n_watchlist}{watchlist_note}" if n_watchlist else ""
    pending = ledger.get("pending", 0)
    pending_txt = f", {pending:.0f} pending fill" if pending else ""
    fees = ledger.get("total_fees_usd", 0)
    realized = ledger.get("total_pnl_usd", 0)
    unrealized = ledger.get("unrealized_pnl_usd", 0)
    marked = ledger.get("marked_positions", 0)
    closed = ledger.get("closed", 0)
    # Three trades is not a track record. Saying so in the message is
    # cheaper than letting a 100% win rate look like evidence.
    caveat = f"  [{closed:.0f} trades — not yet meaningful]" if closed < 30 else ""

    lines = [
        "Alpha Engine cycle complete",
        heartbeat_line(display=display),
        f"regime: {regime.description}",
    ]
    if binance is not None:
        lines += ["", "SPOT (you can only buy)", *_not_read("spot", binance.spot_problem)]
    if no_buys:
        lines.append(f"NOT BUYING: {no_buys}")
    lines += [
        f"scored: {n_scored} assets | signals: {n_signals}{watch} | "
        f"paper opened: {n_opened} | closed: {n_closed}",
        f"ledger: {ledger.get('open', 0):.0f} open{pending_txt}, {closed:.0f} closed, "
        f"win rate {ledger.get('win_rate', 0):.0%}, realized ${realized:,.2f} "
        f"(after ${fees:,.2f} costs){caveat}",
    ]
    # Open positions are shown alongside realized profit, never folded
    # into it. Winners close at their target and losers stay open, so a
    # realized-only headline reports the wins early and the losses never.
    if marked:
        lines.append(
            f"unrealized: ${unrealized:,.2f} on {marked:.0f} marked | "
            f"net ${realized + unrealized:,.2f}"
        )
    lines += _open_trades("holding", holding)
    if ledger.get("zero_cost_trades", 0):
        lines.append(
            f"warning: {ledger['zero_cost_trades']:.0f} closed trade(s) carry "
            f"no costs — recorded before the fee fix, so shown GROSS"
        )
    # A qualified signal that was declined is not a failure, but silence
    # about it looks like one.
    if skips:
        lines.append(f"not opened: {_first_few(skips)}")

    if binance is not None:
        lines += [
            "", "BINANCE FUTURES (you can buy, or sell first)",
            *_not_read("futures", binance.futures_problem), _futures_longs(binance, n_signals),
        ]
    if shorts is not None:
        lines.append(format_short_book(shorts))
    if binance is not None and binance.passed_over:
        lines.append(f"weak, but cannot be shorted: {_first_few(binance.passed_over)}")
    return "\n".join(lines)


def _open_trades(title: str, trades: list[OpenTrade] | None) -> list[str]:
    """One line for each running trade, with every number it is judged by."""
    if not trades:
        return []
    return [
        f"{title}:",
        *(
            f"  {t.symbol}: entry {format_price(t.entry)}, now {format_price(t.now)}, "
            f"stop {format_price(t.stop)}, target {format_price(t.target)}, "
            f"so far {format_dollars(t.pnl_usd)}" + (f" ({t.note})" if t.note else "")
            for t in trades
        ),
    ]


def _first_few(reasons: list[tuple[str, str]], limit: int = 3) -> str:
    """For example: HYPE (the book is full); SOL (already live) +2 more."""
    shown = "; ".join(f"{symbol} ({why})" for symbol, why in reasons[:limit])
    return shown + (f" +{len(reasons) - limit} more" if len(reasons) > limit else "")


class BinanceNews(BaseModel):
    """What the summary says about Binance, besides the two books."""

    longs: list[str] = Field(default_factory=list)
    """Coins recommended this time that can also be bought as a future."""
    passed_over: list[tuple[str, str]] = Field(default_factory=list)
    """Coins weak enough to short, and why Binance cannot short them."""
    spot_problem: str = ""
    futures_problem: str = ""
    """Why that half could not be read, when it could not."""


def _not_read(market: str, problem: str) -> list[str]:
    return [f"WARNING: Binance's {market} prices could not be read: {problem}."] if problem else []


def _futures_longs(news: BinanceNews, n_signals: int) -> str:
    if news.longs:
        return f"long: {', '.join(news.longs)}. Same trades as spot, so take one or the other."
    return f"long: none{', for the same reason as spot' if not n_signals else ' this time'}."


class ShortBook(BaseModel):
    """What the short-selling test did this cycle, and where it stands."""

    opened: int = 0
    closed: int = 0
    stats: dict[str, float] = Field(default_factory=dict)
    trades: list[OpenTrade] = Field(default_factory=list)
    waiting: list[str] = Field(default_factory=list)
    """Coins whose trade has not begun yet."""
    idle_reason: str = ""
    """Why nothing is being shorted, when nothing is."""


def format_short_book(book: ShortBook) -> str:
    """The short-selling test, kept apart from the buys."""
    s = book.stats
    parts = [f"{s.get('open', 0):.0f} open"]
    if s.get("pending", 0):
        names = f" ({', '.join(book.waiting)})" if book.waiting else ""
        parts.append(f"{s['pending']:.0f} waiting to start{names}")
    parts.append(f"{s.get('closed', 0):.0f} closed")
    if s.get("closed", 0):
        parts.append(f"win rate {s.get('win_rate', 0):.0%}")
        parts.append(f"realized ${s.get('total_pnl_usd', 0):,.2f}")
    if s.get("marked_positions", 0):
        parts.append(f"open ones now ${s.get('unrealized_pnl_usd', 0):,.2f}")
    lines = ["shorts (paper test only): " + ", ".join(parts)]
    if book.opened or book.closed:
        lines.append(f"this time: {book.opened} new, {book.closed} closed")
    if book.idle_reason:
        lines.append(f"NOT SHORTING: {book.idle_reason}")
    return "\n".join([*lines, *_open_trades("short on", book.trades)])


# ---------------------------------------------------------------- sending


class TelegramNotifier:
    """Sends messages to the configured chat; disabled if unconfigured."""

    def __init__(self, token: str | None = None, chat_id: str | None = None) -> None:
        settings = get_settings()
        self._token = token if token is not None else settings.telegram_bot_token
        self._chat_id = chat_id if chat_id is not None else settings.telegram_chat_id

    @property
    def enabled(self) -> bool:
        return bool(self._token and self._chat_id)

    def send(self, text: str) -> bool:
        """Send one message. Returns True on success, False otherwise."""
        if not self.enabled:
            log.info("telegram not configured; message skipped")
            return False
        try:
            for chunk in _chunks(text, _MAX_LEN):
                self._post("sendMessage", data={"chat_id": self._chat_id, "text": chunk})
            return True
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            log.error("telegram send failed: %s", self._redact(exc))
            return False

    def send_document(self, path: Path, caption: str = "", silent: bool = True) -> bool:
        """Send a file to the chat. Returns True on success, False otherwise.

        Used to keep a copy of the trade record somewhere that does not
        depend on the machine the model runs on. Silent by default: a
        backup is worth having, not worth a buzz.
        """
        if not self.enabled:
            log.info("telegram not configured; file not sent")
            return False
        content = path.read_bytes()
        try:
            self._post(
                "sendDocument",
                data={
                    "chat_id": self._chat_id,
                    "caption": caption[:_MAX_CAPTION],
                    "disable_notification": "true" if silent else "false",
                },
                files={"document": (path.name, content)},
            )
            return True
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            log.error("telegram file send failed: %s", self._redact(exc))
            return False

    def find_chats(self) -> list[tuple[str, str]]:
        """Chats that recently messaged the bot, as (chat id, name).

        Saves the owner from hunting for a numeric id: post anything in the
        group, and the id is in the bot's recent updates.

        Raises:
            httpx.HTTPError: With the token removed, if Telegram refuses.
        """
        try:
            payload = self._post("getUpdates", data={}).json()
        except httpx.HTTPStatusError as exc:
            raise httpx.HTTPError(f"it answered {exc.response.status_code}") from None
        except httpx.HTTPError as exc:
            raise httpx.HTTPError(self._redact(exc)) from None
        chats: dict[str, str] = {}
        for update in payload.get("result", []):
            for body in update.values():
                chat = body.get("chat") if isinstance(body, dict) else None
                if isinstance(chat, dict) and "id" in chat:
                    name = chat.get("title") or chat.get("first_name") or "private chat"
                    chats[str(chat["id"])] = str(name)
        return list(chats.items())

    # ------------------------------------------------------------------
    @retry(
        retry=retry_if_exception_type(httpx.TransportError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, max=10),
        reraise=True,
    )
    def _post(self, method: str, **kwargs: Any) -> httpx.Response:
        """Call one Bot API method, retrying only on connection trouble."""
        resp = httpx.post(f"{_API}/bot{self._token}/{method}", timeout=30.0, **kwargs)
        resp.raise_for_status()
        return resp

    def _redact(self, exc: Exception) -> str:
        """The error text without the bot token.

        Telegram puts the token in the web address, and httpx puts the web
        address in its error messages. GitHub masks secrets in its logs; a
        normal server does not, so anyone reading the log could take over
        the bot.
        """
        text = str(exc)
        return text.replace(self._token, "***") if self._token else text

    def send_many(self, messages: list[str]) -> int:
        """Send messages in order; returns how many succeeded."""
        return sum(1 for m in messages if self.send(m))


def _chunks(text: str, limit: int) -> list[str]:
    """Split on line boundaries so no chunk exceeds the Telegram limit."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for line in text.split("\n"):
        if size + len(line) + 1 > limit and current:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks
