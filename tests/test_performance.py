"""Ledger performance analytics and email notifier degradation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from alpha_engine.database.models import PaperTrade
from alpha_engine.database.repository import upsert_asset
from alpha_engine.notifications.email import EmailNotifier
from alpha_engine.reporting.performance import compute_performance

T0 = datetime(2026, 1, 5, tzinfo=timezone.utc)  # a Monday


def add_trade(
    session,
    symbol: str,
    pnl: float,
    *,
    entry: float = 100.0,
    stop: float = 90.0,
    qty: float = 10.0,
    day_offset: int = 0,
    reason: str = "target",
    status: str = "closed",
) -> PaperTrade:
    asset = upsert_asset(session, symbol=symbol, name=symbol)
    opened = T0 + timedelta(days=day_offset)
    trade = PaperTrade(
        asset_id=asset.id,
        status=status,
        opened_at=opened,
        entry_price=entry,
        stop_price=stop,
        target_price=entry * 1.2,
        quantity=qty,
        size_usd=entry * qty,
        regime_at_entry="bull",
        composite_at_entry=85.0,
        confidence=0.85,
        bars_held=5,
        closed_at=opened + timedelta(days=5) if status == "closed" else None,
        exit_price=entry + pnl / qty if status == "closed" else None,
        exit_reason=reason if status == "closed" else "",
        pnl_usd=pnl if status == "closed" else None,
    )
    session.add(trade)
    session.commit()
    return trade


def test_empty_ledger_is_safe(session) -> None:
    perf = compute_performance(session, 10_000.0)
    assert perf.n_closed == 0
    assert perf.total_pnl_usd == 0.0
    assert perf.weekly == []
    assert not perf.sample_is_meaningful


def test_core_stats_hand_computed(session) -> None:
    add_trade(session, "AAA", 200.0)
    add_trade(session, "BBB", 100.0, day_offset=1)
    add_trade(session, "CCC", -50.0, day_offset=2, reason="stop")
    add_trade(session, "DDD", -100.0, day_offset=3, reason="stop")

    perf = compute_performance(session, 10_000.0)
    assert perf.n_closed == 4
    assert perf.total_pnl_usd == pytest.approx(150.0)
    assert perf.return_pct == pytest.approx(1.5)
    assert perf.win_rate == pytest.approx(0.5)
    assert perf.profit_factor == pytest.approx(300 / 150)
    assert perf.expectancy_usd == pytest.approx(37.5)
    assert perf.avg_winner_usd == pytest.approx(150.0)
    assert perf.avg_loser_usd == pytest.approx(-75.0)
    assert perf.best_trade_usd == pytest.approx(200.0)
    assert perf.worst_trade_usd == pytest.approx(-100.0)


def test_r_multiple_and_expectancy_r(session) -> None:
    # entry 100, stop 90, qty 10 -> risk $100; +$200 pnl = +2R
    add_trade(session, "AAA", 200.0)
    perf = compute_performance(session, 10_000.0)
    assert perf.closed_trades[0].r_multiple == pytest.approx(2.0)
    assert perf.expectancy_r == pytest.approx(2.0)


def test_max_drawdown_hand_computed(session) -> None:
    add_trade(session, "AAA", 1_000.0)                       # 11,000 peak
    add_trade(session, "BBB", -2_200.0, day_offset=1, reason="stop")  # 8,800
    perf = compute_performance(session, 10_000.0)
    assert perf.max_drawdown_pct == pytest.approx(20.0)      # 2200/11000


def test_weekly_buckets_and_cumulative(session) -> None:
    add_trade(session, "AAA", 100.0, day_offset=0)    # week 1
    add_trade(session, "BBB", 50.0, day_offset=1)     # week 1
    add_trade(session, "CCC", -30.0, day_offset=14, reason="stop")  # later week

    perf = compute_performance(session, 10_000.0)
    assert len(perf.weekly) == 2
    assert perf.weekly[0].n_closed == 2
    assert perf.weekly[0].pnl_usd == pytest.approx(150.0)
    assert perf.weekly[-1].cumulative_pnl_usd == pytest.approx(120.0)


def test_exit_reason_mix(session) -> None:
    add_trade(session, "AAA", 100.0, reason="target")
    add_trade(session, "BBB", -50.0, day_offset=1, reason="stop")
    add_trade(session, "CCC", -10.0, day_offset=2, reason="time")
    perf = compute_performance(session, 10_000.0)
    assert perf.exit_reason_counts == {"target": 1, "stop": 1, "time": 1}


def test_open_trades_reported_separately(session) -> None:
    add_trade(session, "AAA", 100.0)
    add_trade(session, "OPN", 0.0, day_offset=1, status="open")
    perf = compute_performance(session, 10_000.0)
    assert perf.n_open == 1
    assert perf.n_closed == 1
    assert perf.open_trades[0].symbol == "OPN"


def test_sample_size_honesty_flag(session) -> None:
    for i in range(19):
        add_trade(session, f"A{i}", 10.0, day_offset=i)
    assert not compute_performance(session, 10_000.0).sample_is_meaningful
    add_trade(session, "A19", 10.0, day_offset=19)
    assert compute_performance(session, 10_000.0).sample_is_meaningful


# ---------------------------------------------------------------- email


def test_email_notifier_disabled_without_config() -> None:
    notifier = EmailNotifier(host="", port=465, user="", password="", recipient="")
    assert not notifier.enabled
    assert notifier.send_html("subject", "<p>body</p>") is False


def test_email_notifier_enabled_when_fully_configured() -> None:
    notifier = EmailNotifier(
        host="smtp.example.com", port=465, user="a@b.c",
        password="secret", recipient="d@e.f",
    )
    assert notifier.enabled


def test_email_notifier_needs_every_field() -> None:
    partial = EmailNotifier(
        host="smtp.example.com", port=465, user="a@b.c",
        password="", recipient="d@e.f",
    )
    assert not partial.enabled
