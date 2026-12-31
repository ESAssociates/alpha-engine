"""Paper-ledger performance analytics.

This is the platform judging itself. Every closed paper trade is scored
against the stop and target its signal declared, so the resulting
statistics describe the strategy as it was actually specified — not a
retrospectively flattered version of it.

Weekly buckets exist because a swing system produces few trades: daily
PnL is noise, and monthly hides too much. Weeks are the smallest window
where the numbers start meaning something — though it is worth saying
plainly that even 20 trades is a small sample, and early results should
be read as "not yet evidence" rather than "working" or "broken".
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_engine.core.side import Side, risk_per_unit
from alpha_engine.database.models import Asset, PaperTrade


class WeekStats(BaseModel):
    """Performance for one ISO week."""

    week: str                 # "2026-W31"
    n_closed: int
    wins: int
    losses: int
    pnl_usd: float
    cumulative_pnl_usd: float


class TradeRow(BaseModel):
    """One closed paper trade, flattened for reporting."""

    symbol: str
    side: Side = Side.LONG
    opened_at: datetime
    closed_at: datetime
    entry_price: float
    exit_price: float
    stop_price: float
    target_price: float
    pnl_usd: float
    r_multiple: float
    bars_held: int
    exit_reason: str
    regime_at_entry: str
    composite_at_entry: float


class LedgerPerformance(BaseModel):
    """Full performance picture of the paper ledger."""

    generated_at: datetime
    n_open: int = 0
    n_pending: int = 0
    n_non_events: int = 0
    n_closed: int = 0
    total_fees_usd: float = 0.0
    starting_capital: float = 0.0
    total_pnl_usd: float = 0.0
    return_pct: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    expectancy_usd: float = 0.0
    expectancy_r: float = 0.0
    avg_winner_usd: float = 0.0
    avg_loser_usd: float = 0.0
    avg_bars_held: float = 0.0
    max_drawdown_pct: float = 0.0
    best_trade_usd: float = 0.0
    worst_trade_usd: float = 0.0
    exit_reason_counts: dict[str, int] = Field(default_factory=dict)
    weekly: list[WeekStats] = Field(default_factory=list)
    closed_trades: list[TradeRow] = Field(default_factory=list)
    open_trades: list[TradeRow] = Field(default_factory=list)

    @property
    def sample_is_meaningful(self) -> bool:
        """Below ~20 closed trades, statistics are anecdotes."""
        return self.n_closed >= 20


def _aware(dt: datetime | None) -> datetime | None:
    """SQLite drops tzinfo; restore UTC so arithmetic is safe."""
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _row(trade: PaperTrade, symbol: str) -> TradeRow:
    side = Side(trade.side)
    qty = trade.quantity or 0.0
    risk_usd = risk_per_unit(side, trade.entry_price, trade.stop_price) * qty
    pnl = trade.pnl_usd or 0.0
    return TradeRow(
        symbol=symbol,
        side=side,
        opened_at=_aware(trade.opened_at),
        closed_at=_aware(trade.closed_at) or _aware(trade.opened_at),
        entry_price=trade.entry_price,
        exit_price=trade.exit_price if trade.exit_price is not None else trade.entry_price,
        stop_price=trade.stop_price,
        target_price=trade.target_price,
        pnl_usd=pnl,
        r_multiple=(pnl / risk_usd) if risk_usd > 0 else 0.0,
        bars_held=trade.bars_held,
        exit_reason=trade.exit_reason or "open",
        regime_at_entry=trade.regime_at_entry,
        composite_at_entry=trade.composite_at_entry,
    )


def compute_performance(
    session: Session, starting_capital: float, side: Side = Side.LONG
) -> LedgerPerformance:
    """Summarize one book of the paper-trading ledger.

    Args:
        session: Open DB session.
        starting_capital: Simulated capital the ledger began with.
        side: Which book. Buys and shorts are never averaged together.
    """
    symbols = {a.id: a.symbol for a in session.scalars(select(Asset))}
    all_trades = list(
        session.scalars(select(PaperTrade).where(PaperTrade.side == side.value))
    )
    closed = sorted(
        [t for t in all_trades if t.status == "closed"],
        key=lambda t: _aware(t.closed_at) or _aware(t.opened_at),
    )
    # Pending trades are committed decisions awaiting their next-open
    # fill; showing them as "open" would misstate exposure, hiding them
    # entirely would lose them from the report.
    open_now = [t for t in all_trades if t.status == "open"]
    pending = [t for t in all_trades if t.status == "pending"]
    # "expired" and "invalid" are administrative non-events. Counting them
    # as trades would depress win rate and expectancy with noise that has
    # nothing to do with the strategy's merit.
    non_events = [t for t in all_trades if t.status in ("expired", "invalid")]

    perf = LedgerPerformance(
        generated_at=datetime.now(timezone.utc),
        n_open=len(open_now),
        n_pending=len(pending),
        n_non_events=len(non_events),
        n_closed=len(closed),
        starting_capital=starting_capital,
        open_trades=[_row(t, symbols.get(t.asset_id, "?")) for t in open_now],
        closed_trades=[_row(t, symbols.get(t.asset_id, "?")) for t in closed],
    )
    if not closed:
        return perf

    pnls = [t.pnl_usd or 0.0 for t in closed]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))

    perf.total_pnl_usd = sum(pnls)
    perf.return_pct = perf.total_pnl_usd / starting_capital * 100
    perf.win_rate = len(wins) / len(pnls)
    perf.profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")
    perf.expectancy_usd = perf.total_pnl_usd / len(pnls)
    perf.expectancy_r = sum(r.r_multiple for r in perf.closed_trades) / len(pnls)
    perf.avg_winner_usd = gross_profit / len(wins) if wins else 0.0
    perf.avg_loser_usd = -gross_loss / len(losses) if losses else 0.0
    perf.avg_bars_held = sum(t.bars_held for t in closed) / len(closed)
    perf.best_trade_usd = max(pnls)
    perf.worst_trade_usd = min(pnls)
    perf.total_fees_usd = sum(t.fees_usd or 0.0 for t in closed)

    reasons: dict[str, int] = defaultdict(int)
    for t in closed:
        reasons[t.exit_reason or "unknown"] += 1
    perf.exit_reason_counts = dict(reasons)

    # Equity path over closed trades -> drawdown
    equity = starting_capital
    peak = starting_capital
    max_dd = 0.0
    for pnl in pnls:
        equity += pnl
        peak = max(peak, equity)
        if peak > 0:
            max_dd = max(max_dd, (peak - equity) / peak)
    perf.max_drawdown_pct = max_dd * 100

    # Weekly buckets
    by_week: dict[str, list[float]] = defaultdict(list)
    for trade in closed:
        ts = _aware(trade.closed_at) or _aware(trade.opened_at)
        iso = ts.isocalendar()
        by_week[f"{iso.year}-W{iso.week:02d}"].append(trade.pnl_usd or 0.0)

    cumulative = 0.0
    for week in sorted(by_week):
        week_pnls = by_week[week]
        cumulative += sum(week_pnls)
        perf.weekly.append(
            WeekStats(
                week=week,
                n_closed=len(week_pnls),
                wins=sum(1 for p in week_pnls if p > 0),
                losses=sum(1 for p in week_pnls if p <= 0),
                pnl_usd=sum(week_pnls),
                cumulative_pnl_usd=cumulative,
            )
        )
    return perf
