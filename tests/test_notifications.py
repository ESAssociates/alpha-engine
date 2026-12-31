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
from alpha_engine.signals.rules import at_live_price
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


def zro_short() -> TradeSignal:
    """The card that prompted this: chosen at 0.568, read while it traded at 0.602."""
    from alpha_engine.core.side import Side

    return TradeSignal(
        symbol="ZRO", side=Side.SHORT, created_at=T0, regime="bear",
        entry_price=0.568, stop_price=0.676, target_price=0.352,
        risk_reward=2.0, composite_score=74.5, confidence=0.0,
        position_size_usd=526.0, position_fraction=0.053, expected_holding_bars=20,
        reasoning=["Short score 75 of 100"],
    )


def test_a_card_offers_the_live_price_not_the_old_close() -> None:
    live, _ = at_live_price(zro_short(), 0.602)
    card = format_signal(live, entry=0.602 * 0.9995, when="31 Dec, 5:49 PM India time")
    assert "live price 0.6020 at 31 Dec, 5:49 PM India time" in card
    assert "entry   0.6017  (the live price after a 0.05% trading cost)" in card
    assert "stop    0.7097  (above entry: the loss is taken here)" in card
    assert "target  0.3857  (below entry: the profit is taken here, R:R 2.0)" in card
    assert "Chosen from the last daily close, 0.5680; the price has risen 6.0% since" in card
    assert "starts" not in card


def test_a_buy_card_moves_with_the_price_too() -> None:
    live, _ = at_live_price(sample_signal(), 49_000.0)
    card = format_signal(live, when="now", starts="tomorrow")
    assert "live price 49,000.0000 at now" in card
    assert "entry   49,000.0000\n" in card
    assert "stop    46,000.0000  (below entry: the loss is taken here)" in card
    assert "target  55,000.0000  (above entry: the profit is taken here" in card
    assert "the price has fallen 2.0% since" in card
    assert "starts" not in card
    still, _ = at_live_price(sample_signal(), 50_001.0)
    assert "the price has not moved since" in format_signal(still)


def test_a_card_without_a_live_price_says_so() -> None:
    card = format_signal(zro_short(), starts="tomorrow")
    assert "entry   0.5680  (the last daily close, NOT a live price)" in card
    assert "live price" not in card.split("entry")[0]


def test_only_a_trade_that_waits_says_when_it_starts() -> None:
    """A watchlist coin or a refused signal never starts."""
    watch = sample_signal().model_copy(update={"actionable": False})
    assert "starts" not in format_signal(watch, starts="tomorrow")
    assert "starts" not in format_signal(sample_signal(), "book is full", starts="tomorrow")
    assert "starts" not in format_signal(zro_short(), "book is full", starts="tomorrow")
    assert "starts" in format_signal(sample_signal(), starts="tomorrow")
    assert "starts" in format_signal(zro_short(), starts="tomorrow")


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


# ---------------------------------------------------------------- talking to Telegram


TOKEN = "123456:SECRET-token_value"


def _fake_telegram(monkeypatch, handler):
    """Route the notifier's httpx.post through ``handler`` instead of the internet."""
    import httpx

    seen: list[httpx.Request] = []

    def post(url, timeout=None, **kwargs):
        def record(request: httpx.Request) -> httpx.Response:
            request.read()
            seen.append(request)
            return handler(request)

        with httpx.Client(transport=httpx.MockTransport(record)) as client:
            return client.post(url, **kwargs)

    monkeypatch.setattr("alpha_engine.notifications.telegram.httpx.post", post)
    return seen


def test_a_refused_message_never_logs_the_bot_token(monkeypatch, caplog) -> None:
    """httpx puts the full address in its error, and the token is in the address.

    GitHub masks secrets in its logs. An ordinary server does not.
    """
    import logging

    import httpx

    _fake_telegram(monkeypatch, lambda r: httpx.Response(401, json={"ok": False}))
    with caplog.at_level(logging.ERROR):
        assert TelegramNotifier(token=TOKEN, chat_id="1").send("hi") is False
    assert "401" in caplog.text
    assert TOKEN not in caplog.text
    assert "SECRET" not in caplog.text


def test_a_file_is_sent_quietly_with_its_name_and_caption(monkeypatch, tmp_path) -> None:
    import httpx

    seen = _fake_telegram(monkeypatch, lambda r: httpx.Response(200, json={"ok": True}))
    record = tmp_path / "paper-trades-2026-12-31.csv"
    record.write_text("symbol,status\nBTC,closed\n", encoding="utf-8")

    assert TelegramNotifier(token=TOKEN, chat_id="42").send_document(record, caption="Backup")
    body = seen[0].content.decode()
    assert seen[0].url.path.endswith("/sendDocument")
    assert 'filename="paper-trades-2026-12-31.csv"' in body
    assert "BTC,closed" in body
    assert "Backup" in body
    assert "true" in body                      # disable_notification


def test_a_refused_file_reports_failure(monkeypatch, tmp_path) -> None:
    import httpx

    _fake_telegram(monkeypatch, lambda r: httpx.Response(400, json={"ok": False}))
    record = tmp_path / "x.csv"
    record.write_text("x", encoding="utf-8")
    assert TelegramNotifier(token=TOKEN, chat_id="42").send_document(record) is False


def test_the_chat_id_is_found_from_recent_messages(monkeypatch) -> None:
    import httpx

    updates = {"ok": True, "result": [
        {"update_id": 1, "message": {"chat": {"id": -100123, "title": "Shubh.crypto"}}},
        {"update_id": 2, "message": {"chat": {"id": -100123, "title": "Shubh.crypto"}}},
        {"update_id": 3, "channel_post": {"chat": {"id": -200, "title": "Another"}}},
        {"update_id": 4, "message": {"chat": {"id": 7, "first_name": "Shubham"}}},
    ]}
    _fake_telegram(monkeypatch, lambda r: httpx.Response(200, json=updates))
    assert TelegramNotifier(token=TOKEN, chat_id="").find_chats() == [
        ("-100123", "Shubh.crypto"), ("-200", "Another"), ("7", "Shubham"),
    ]


def test_a_wrong_token_is_reported_without_repeating_it(monkeypatch) -> None:
    import httpx
    import pytest

    _fake_telegram(monkeypatch, lambda r: httpx.Response(401, json={"ok": False}))
    with pytest.raises(httpx.HTTPError) as caught:
        TelegramNotifier(token=TOKEN, chat_id="").find_chats()
    assert "SECRET" not in str(caught.value)
