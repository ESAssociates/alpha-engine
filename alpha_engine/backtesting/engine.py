"""Event-driven backtest engine.

Integrity rules (non-negotiable):
- Signals form on bar close; fills happen at the NEXT bar's open.
- Slippage always moves the price against the trader; fees on every side.
- If one bar touches both stop and target, the STOP is assumed hit first.
- Stops are evaluated against the entry bar too (the fill bar's low, or
  its high for a short).
- The engine, not the strategy, owns position sizing and exits.
- Longs and shorts run through the same code. Only the arithmetic in
  ``core.side`` knows which way round a trade is.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from alpha_engine.backtesting.metrics import compute_metrics
from alpha_engine.backtesting.schemas import (
    BacktestResult,
    EquityPoint,
    Signal,
    SignalAction,
    TradeRecord,
)
from alpha_engine.backtesting.strategy import Strategy
from alpha_engine.config.settings import BacktestParams
from alpha_engine.core.logging import get_logger
from alpha_engine.core.side import (
    Side,
    entry_fill,
    exit_fill,
    funding_cost,
    gross_pnl,
    risk_per_unit,
    stop_hit,
    target_hit,
)

log = get_logger(__name__)

REQUIRED_COLUMNS = ("ts", "open", "high", "low", "close", "volume")


@dataclass
class _OpenPosition:
    """Internal mutable state for the single open position."""

    entry_index: int
    entry_ts: pd.Timestamp
    entry_price: float
    quantity: float
    stop_price: float
    target_price: float | None
    entry_fee: float
    side: Side


class Backtester:
    """Simulates one strategy on one asset's bar series."""

    def __init__(self, params: BacktestParams) -> None:
        self._p = params
        self._fee = params.fee_bps_per_side / 10_000.0
        self._slip = params.slippage_bps / 10_000.0

    # ------------------------------------------------------------------
    def run(
        self,
        df: pd.DataFrame,
        strategy: Strategy,
        symbol: str = "",
        timeframe: str = "",
    ) -> BacktestResult:
        """Run the simulation over ``df`` (columns per REQUIRED_COLUMNS).

        Returns:
            BacktestResult with trades, equity curve, and metrics.
        """
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        df = df.reset_index(drop=True)

        equity = self._p.initial_capital_usd
        position: _OpenPosition | None = None
        pending: Signal | None = None
        pending_exit = False
        trades: list[TradeRecord] = []
        curve: list[EquityPoint] = []

        for i in range(len(df)):
            bar = df.iloc[i]

            # -- 1. execute pending orders at this bar's open -------------
            if pending_exit and position is not None:
                equity, trade = self._close(
                    position, float(bar["open"]), bar["ts"], i, equity, "signal"
                )
                trades.append(trade)
                position = None
            pending_exit = False

            if pending is not None and position is None:
                position, equity = self._open(pending, bar, i, equity)
            pending = None

            # -- 2. manage the open position intrabar ---------------------
            if position is not None:
                exit_price, reason = self._intrabar_exit(position, bar, i)
                if exit_price is not None:
                    equity, trade = self._close(
                        position, exit_price, bar["ts"], i, equity, reason, priced=True
                    )
                    trades.append(trade)
                    position = None

            # -- 3. strategy decision on bar close ------------------------
            signal = strategy.on_bar(df.iloc[: i + 1], in_position=position is not None)
            if signal is not None:
                if signal.action.side is not None and position is None:
                    pending = signal
                elif signal.action is SignalAction.EXIT and position is not None:
                    pending_exit = True

            # -- 4. mark to market ---------------------------------------
            unrealized = 0.0
            if position is not None:
                unrealized = gross_pnl(
                    position.side, position.entry_price, float(bar["close"]), position.quantity
                )
            curve.append(EquityPoint(ts=bar["ts"], equity=equity + unrealized))

        # -- close any open position at the final close -------------------
        if position is not None:
            last = df.iloc[-1]
            equity, trade = self._close(
                position, float(last["close"]), last["ts"], len(df) - 1, equity, "end_of_data"
            )
            trades.append(trade)
            if curve:
                curve[-1] = EquityPoint(ts=last["ts"], equity=equity)

        metrics = compute_metrics(
            trades, curve, self._p.initial_capital_usd, self._p.annualization_days
        )
        return BacktestResult(
            symbol=symbol,
            timeframe=timeframe,
            strategy_name=strategy.name,
            start_ts=df["ts"].iloc[0] if len(df) else None,
            end_ts=df["ts"].iloc[-1] if len(df) else None,
            initial_capital=self._p.initial_capital_usd,
            final_equity=equity,
            trades=trades,
            equity_curve=curve,
            metrics=metrics,
        )

    # ------------------------------------------------------------------
    def _open(
        self, signal: Signal, bar: pd.Series, i: int, equity: float
    ) -> tuple[_OpenPosition | None, float]:
        """Fill an entry at this bar's open with slippage; size by risk."""
        side = signal.action.side
        fill = entry_fill(side, float(bar["open"]), self._slip)
        stop = float(signal.stop_price)  # validated non-None for entries
        per_unit_risk = risk_per_unit(side, fill, stop)
        if per_unit_risk <= 0:
            log.debug("entry skipped at %s: price opened beyond the stop", bar["ts"])
            return None, equity

        risk_budget = equity * self._p.risk_per_trade_fraction
        qty_by_risk = risk_budget / per_unit_risk
        qty_by_cap = (equity * self._p.max_position_fraction) / fill
        qty = min(qty_by_risk, qty_by_cap)
        if qty <= 0:
            return None, equity

        fee = qty * fill * self._fee
        equity -= fee
        return (
            _OpenPosition(
                entry_index=i,
                entry_ts=bar["ts"],
                entry_price=fill,
                quantity=qty,
                stop_price=stop,
                target_price=signal.target_price,
                entry_fee=fee,
                side=side,
            ),
            equity,
        )

    # ------------------------------------------------------------------
    def _intrabar_exit(
        self, pos: _OpenPosition, bar: pd.Series, i: int
    ) -> tuple[float | None, str]:
        """Stop first, then target, then time stop. Conservative by design."""
        low, high = float(bar["low"]), float(bar["high"])
        if stop_hit(pos.side, low, high, pos.stop_price):
            return exit_fill(pos.side, pos.stop_price, self._slip), "stop"
        if pos.target_price is not None and target_hit(pos.side, low, high, pos.target_price):
            return exit_fill(pos.side, pos.target_price, self._slip), "target"
        if i - pos.entry_index >= self._p.max_holding_bars:
            return exit_fill(pos.side, float(bar["close"]), self._slip), "time"
        return None, ""

    # ------------------------------------------------------------------
    def _close(
        self,
        pos: _OpenPosition,
        price: float,
        ts: pd.Timestamp,
        i: int,
        equity: float,
        reason: str,
        priced: bool = False,
    ) -> tuple[float, TradeRecord]:
        """Realize a position at ``price`` (slippage applied unless priced)."""
        fill = price if priced else exit_fill(pos.side, price, self._slip)
        exit_fee = pos.quantity * fill * self._fee
        exit_fee += funding_cost(
            pos.side,
            pos.quantity * pos.entry_price,
            pos.entry_ts,
            ts,
            self._p.short_funding_bps_per_day,
        )
        gross = gross_pnl(pos.side, pos.entry_price, fill, pos.quantity)
        net = gross - exit_fee  # entry fee already deducted from equity
        equity += net
        trade = TradeRecord(
            entry_ts=pos.entry_ts,
            exit_ts=ts,
            entry_price=pos.entry_price,
            exit_price=fill,
            quantity=pos.quantity,
            pnl_usd=net - pos.entry_fee,
            fees_usd=pos.entry_fee + exit_fee,
            bars_held=i - pos.entry_index,
            exit_reason=reason,
            stop_price=pos.stop_price,
            target_price=pos.target_price,
            side=pos.side,
        )
        return equity, trade
