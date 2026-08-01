"""Telegram formatting (pure) and notifier degradation (no network)."""

from __future__ import annotations

from datetime import datetime, timezone

from alpha_engine.notifications.telegram import (
    TelegramNotifier,
    _chunks,
    format_cycle_summary,
    format_signal,
)
from alpha_engine.scoring.schemas import Regime, RegimeState
from alpha_engine.signals.schemas import TradeSignal

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def sample_signal() -> TradeSignal:
    return TradeSignal(
        symbol="BTC", created_at=T0, regime="bull",
        entry_price=50_000.0, stop_price=47_000.0, target_price=56_000.0,
        risk_reward=2.0, composite_score=88.0, confidence=0.88,
        position_size_usd=1_000.0, position_fraction=0.10,
        expected_holding_bars=20,
        reasoning=["Composite 88 (rank 1)", "trend score 95/100"],
    )


def sample_regime() -> RegimeState:
    return RegimeState(
        regime=Regime.BULL, close=50_000, sma_fast=48_000, sma_slow=45_000, as_of=T0
    )


def test_format_signal_contains_all_trade_card_fields() -> None:
    text = format_signal(sample_signal())
    for token in ["BTC", "LONG", "50,000", "47,000", "56,000",
                  "R:R 2.0", "$1,000", "88%", "not financial advice"]:
        assert token in text, f"missing {token!r}"


def test_format_cycle_summary() -> None:
    text = format_cycle_summary(
        sample_regime(), 42, 3, 2, 1,
        {"open": 4.0, "closed": 10.0, "win_rate": 0.6, "total_pnl_usd": 123.45},
    )
    assert "BULL" in text
    assert "scored: 42" in text
    assert "win rate 60%" in text
    assert "$123.45" in text


def test_notifier_disabled_without_config() -> None:
    notifier = TelegramNotifier(token="", chat_id="")
    assert not notifier.enabled
    assert notifier.send("hello") is False
    assert notifier.send_many(["a", "b"]) == 0


def test_chunks_respect_limit_and_preserve_content() -> None:
    text = "\n".join(f"line {i}" for i in range(200))
    chunks = _chunks(text, 100)
    assert all(len(c) <= 100 for c in chunks)
    assert "\n".join(chunks) == text


def test_chunks_short_text_single_chunk() -> None:
    assert _chunks("short", 100) == ["short"]
