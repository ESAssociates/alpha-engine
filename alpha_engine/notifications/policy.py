"""When to speak, and when to stay quiet.

Alert fatigue is a real failure mode: six identical messages a day are
worse than none, because they train the reader to swipe past the channel
entirely — including the day something actually changes.

Policy:
- Actionable signals ALWAYS notify. They are rare and consequential.
- Position events (filled, stopped, target hit) ALWAYS notify.
- Watchlist cards notify only when the SET of symbols changes, or once
  per calendar day as a digest, whichever comes first.
- Every message carries a heartbeat line, so a silent day is
  unambiguous: no message at all means the system did not run.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_engine.config.settings import DisplayParams
from alpha_engine.core.display import format_time
from alpha_engine.database.models import NotificationState

WATCHLIST_KEY = "watchlist_fingerprint"
DIGEST_KEY = "last_digest_date"


def _get(session: Session, key: str) -> str | None:
    row = session.scalar(
        select(NotificationState).where(NotificationState.key == key)
    )
    return row.value if row else None


def _set(session: Session, key: str, value: str) -> None:
    row = session.scalar(
        select(NotificationState).where(NotificationState.key == key)
    )
    now = datetime.now(timezone.utc)
    if row is None:
        session.add(NotificationState(key=key, value=value, updated_at=now))
    else:
        row.value = value
        row.updated_at = now


def watchlist_fingerprint(symbols: list[str]) -> str:
    """Stable identity of a watchlist, independent of ordering."""
    joined = ",".join(sorted(symbols))
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


def should_send_watchlist(
    session: Session, symbols: list[str], now: datetime | None = None
) -> tuple[bool, str]:
    """Decide whether watchlist cards are worth sending.

    Pure decision — writes NOTHING. State is recorded separately by
    :func:`record_watchlist_sent`, and only after delivery succeeds.
    Committing before the send would mark an undelivered message as
    delivered, silently suppressing it until the next calendar day.

    Returns:
        (send, reason) — reason explains the decision for the log.
    """
    current = datetime.now(timezone.utc) if now is None else now
    today = current.date().isoformat()

    fingerprint = watchlist_fingerprint(symbols)
    previous = _get(session, WATCHLIST_KEY)
    last_digest = _get(session, DIGEST_KEY)

    if previous != fingerprint:
        return True, "watchlist composition changed"
    if last_digest != today:
        return True, "daily digest"
    return False, "unchanged since last message today"


def record_watchlist_sent(
    session: Session, symbols: list[str], now: datetime | None = None
) -> None:
    """Persist delivery state. Call ONLY after a successful send."""
    current = datetime.now(timezone.utc) if now is None else now
    _set(session, WATCHLIST_KEY, watchlist_fingerprint(symbols))
    _set(session, DIGEST_KEY, current.date().isoformat())
    session.commit()


def heartbeat_line(
    now: datetime | None = None, display: DisplayParams | None = None
) -> str:
    """Timestamp every message so a missing run is visible as absence."""
    current = datetime.now(timezone.utc) if now is None else now
    if display is None:
        return f"run: {current:%Y-%m-%d %H:%M UTC}"
    return f"run: {format_time(current, display)}"
