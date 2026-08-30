"""Alert policy: speak on change, once daily otherwise, never repeat."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from alpha_engine.notifications.policy import (
    heartbeat_line,
    record_watchlist_sent,
    should_send_watchlist,
    watchlist_fingerprint,
)

DAY1 = datetime(2026, 8, 27, 6, 0, tzinfo=timezone.utc)


def test_fingerprint_ignores_ordering() -> None:
    assert watchlist_fingerprint(["BTC", "ETH"]) == watchlist_fingerprint(["ETH", "BTC"])


def test_fingerprint_detects_membership_change() -> None:
    assert watchlist_fingerprint(["BTC", "ETH"]) != watchlist_fingerprint(["BTC", "SOL"])


def test_first_ever_watchlist_is_sent(session) -> None:
    send, reason = should_send_watchlist(session, ["BTC"], now=DAY1)
    assert send
    assert "changed" in reason


def test_identical_watchlist_same_day_is_suppressed(session) -> None:
    should_send_watchlist(session, ["BTC", "ETH"], now=DAY1)
    record_watchlist_sent(session, ["BTC", "ETH"], now=DAY1)
    send, reason = should_send_watchlist(
        session, ["BTC", "ETH"], now=DAY1 + timedelta(hours=4)
    )
    assert not send
    assert "unchanged" in reason


def test_changed_watchlist_is_sent_immediately(session) -> None:
    should_send_watchlist(session, ["BTC", "ETH"], now=DAY1)
    record_watchlist_sent(session, ["BTC", "ETH"], now=DAY1)
    send, reason = should_send_watchlist(
        session, ["BTC", "SOL"], now=DAY1 + timedelta(hours=1)
    )
    assert send
    assert "changed" in reason


def test_unchanged_watchlist_resends_next_day_as_digest(session) -> None:
    should_send_watchlist(session, ["BTC"], now=DAY1)
    record_watchlist_sent(session, ["BTC"], now=DAY1)
    send, reason = should_send_watchlist(
        session, ["BTC"], now=DAY1 + timedelta(days=1)
    )
    assert send
    assert "digest" in reason


def test_six_cycles_in_one_day_produce_one_watchlist_message(session) -> None:
    """The alert-fatigue regression: 6 cycles must not mean 6 messages."""
    midnight = DAY1.replace(hour=0)
    sends = []
    for i in range(6):        # 00:00 .. 20:00, all the same calendar day
        when = midnight + timedelta(hours=4 * i)
        send, _ = should_send_watchlist(session, ["BTC", "ETH"], now=when)
        sends.append(send)
        if send:
            record_watchlist_sent(session, ["BTC", "ETH"], now=when)
    assert sum(sends) == 1


def test_heartbeat_is_present_and_timestamped() -> None:
    line = heartbeat_line(now=DAY1)
    assert "2026-08-27" in line
    assert "UTC" in line


def test_state_not_recorded_until_delivery_confirmed(session) -> None:
    """C-3 regression: a failed send must leave the watchlist eligible."""
    symbols = ["BTC", "ETH"]
    send, _ = should_send_watchlist(session, symbols, now=DAY1)
    assert send
    # Simulate delivery failure: record_watchlist_sent is NOT called.
    send_again, reason = should_send_watchlist(session, symbols, now=DAY1)
    assert send_again, "undelivered watchlist must remain eligible"
    assert "changed" in reason


def test_state_recorded_after_successful_delivery(session) -> None:
    symbols = ["BTC", "ETH"]
    assert should_send_watchlist(session, symbols, now=DAY1)[0]
    record_watchlist_sent(session, symbols, now=DAY1)
    send, reason = should_send_watchlist(session, symbols, now=DAY1)
    assert not send
    assert "unchanged" in reason


def test_decision_function_writes_nothing(session) -> None:
    """should_send_watchlist must be pure — no side effects."""
    from alpha_engine.database.models import NotificationState

    should_send_watchlist(session, ["BTC"], now=DAY1)
    should_send_watchlist(session, ["BTC"], now=DAY1)
    assert session.query(NotificationState).count() == 0
