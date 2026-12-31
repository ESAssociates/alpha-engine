"""Typed objects flowing through the backtest engine."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, model_validator

from alpha_engine.core.side import Side, risk_per_unit


class SignalAction(str, Enum):
    """What a strategy asks the engine to do."""

    ENTER_LONG = "enter_long"
    ENTER_SHORT = "enter_short"
    EXIT = "exit"

    @property
    def side(self) -> Side | None:
        """Direction of an entry; None for an exit."""
        return {
            SignalAction.ENTER_LONG: Side.LONG,
            SignalAction.ENTER_SHORT: Side.SHORT,
        }.get(self)


class Signal(BaseModel):
    """A strategy decision made on a bar close, executed at next open.

    ``stop_price`` is mandatory for entries: a trade without a defined
    invalidation point is not a researchable trade.
    """

    action: SignalAction
    stop_price: float | None = Field(default=None, gt=0)
    target_price: float | None = Field(default=None, gt=0)
    reason: str = ""

    @model_validator(mode="after")
    def _entries_need_stop(self) -> Signal:
        if self.action.side is not None and self.stop_price is None:
            raise ValueError(f"{self.action.name} signals must define stop_price")
        return self


class TradeRecord(BaseModel):
    """One completed round-trip trade."""

    entry_ts: datetime
    exit_ts: datetime
    entry_price: float
    exit_price: float
    quantity: float
    pnl_usd: float          # net of fees, slippage and funding
    fees_usd: float         # trading fees plus any funding paid on a short
    bars_held: int
    exit_reason: str        # "stop" | "target" | "signal" | "time" | "end_of_data"
    stop_price: float
    target_price: float | None = None
    side: Side = Side.LONG

    @property
    def is_winner(self) -> bool:
        return self.pnl_usd > 0

    @property
    def r_multiple(self) -> float:
        """PnL expressed in units of initial risk (entry -> stop distance)."""
        risk = risk_per_unit(self.side, self.entry_price, self.stop_price) * self.quantity
        return self.pnl_usd / risk if risk > 0 else 0.0


class EquityPoint(BaseModel):
    """Mark-to-market equity after processing one bar."""

    ts: datetime
    equity: float


class BacktestMetrics(BaseModel):
    """Aggregate performance statistics for one backtest."""

    n_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    expectancy_usd: float = 0.0
    avg_winner_usd: float = 0.0
    avg_loser_usd: float = 0.0
    avg_bars_held: float = 0.0
    total_return_pct: float = 0.0
    cagr_pct: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    max_drawdown_pct: float = 0.0
    total_fees_usd: float = 0.0


class BacktestResult(BaseModel):
    """Everything produced by one engine run."""

    symbol: str
    timeframe: str
    strategy_name: str
    start_ts: datetime | None = None
    end_ts: datetime | None = None
    initial_capital: float
    final_equity: float
    trades: list[TradeRecord] = Field(default_factory=list)
    equity_curve: list[EquityPoint] = Field(default_factory=list)
    metrics: BacktestMetrics = Field(default_factory=BacktestMetrics)
