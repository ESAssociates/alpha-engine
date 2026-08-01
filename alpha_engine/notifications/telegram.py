"""Telegram delivery of research output.

Formatting is pure functions (unit-testable, no network). Sending is a
thin httpx wrapper that degrades gracefully: if no bot token or chat id
is configured the notifier logs and returns False — a missing Telegram
setup must never break the research cycle.
"""

from __future__ import annotations

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from alpha_engine.config import get_settings
from alpha_engine.core.logging import get_logger
from alpha_engine.scoring.schemas import RegimeState
from alpha_engine.signals.schemas import TradeSignal

log = get_logger(__name__)

_API = "https://api.telegram.org"
_MAX_LEN = 4000  # Telegram hard limit is 4096; margin for safety


# ---------------------------------------------------------------- formatting


def format_signal(signal: TradeSignal) -> str:
    """One trade card as plain text (actionable or watchlist)."""
    if signal.actionable:
        header = f"{signal.symbol} — LONG  (confidence {signal.confidence:.0%})"
    else:
        header = f"[WATCHLIST] {signal.symbol} — not actionable this regime"
    lines = [
        header,
        f"entry   {signal.entry_price:,.4f}",
        f"stop    {signal.stop_price:,.4f}",
        f"target  {signal.target_price:,.4f}  (R:R {signal.risk_reward:.1f})",
        f"size    ${signal.position_size_usd:,.0f} ({signal.position_fraction:.0%} of capital)",
        f"hold    ~{signal.expected_holding_bars} bars",
        "why:",
        *[f"  - {r}" for r in signal.reasoning],
        "Research signal, not financial advice.",
    ]
    return "\n".join(lines)


def format_watchlist_note(n: int, regime: str) -> str:
    """Explains why watchlist entries exist, so they are never misread."""
    return (
        f"{n} watchlist candidate(s) — these passed every test EXCEPT the "
        f"{regime.upper()} regime gate. They are not trades and are not "
        f"being paper-traded; they are tracked so the buy list is ready if "
        f"conditions change."
    )


def format_cycle_summary(
    regime: RegimeState,
    n_scored: int,
    n_signals: int,
    n_opened: int,
    n_closed: int,
    ledger: dict[str, float],
    n_watchlist: int = 0,
) -> str:
    """Header message summarizing one full cycle."""
    watch = f" | watchlist: {n_watchlist}" if n_watchlist else ""
    return "\n".join(
        [
            "Alpha Engine cycle complete",
            f"regime: {regime.description}",
            f"scored: {n_scored} assets | signals: {n_signals}{watch} | "
            f"paper opened: {n_opened} | closed: {n_closed}",
            f"ledger: {ledger.get('open', 0):.0f} open, "
            f"{ledger.get('closed', 0):.0f} closed, "
            f"win rate {ledger.get('win_rate', 0):.0%}, "
            f"total pnl ${ledger.get('total_pnl_usd', 0):,.2f}",
        ]
    )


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

        @retry(
            retry=retry_if_exception_type(httpx.TransportError),
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, max=10),
            reraise=True,
        )
        def _post(chunk: str) -> None:
            resp = httpx.post(
                f"{_API}/bot{self._token}/sendMessage",
                data={"chat_id": self._chat_id, "text": chunk},
                timeout=15.0,
            )
            resp.raise_for_status()

        try:
            for chunk in _chunks(text, _MAX_LEN):
                _post(chunk)
            return True
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            log.error("telegram send failed: %s", exc)
            return False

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
