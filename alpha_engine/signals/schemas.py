"""The trade signal: a complete, self-justifying research card.

Nothing here is advice — a signal is a statement of evidence: "these
factors, in this regime, produced this score, and here is the exact
risk framework under which the setup was evaluated."
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, model_validator

from alpha_engine.core.side import Side, geometry_ok


class TradeSignal(BaseModel):
    """One fully-specified swing setup, long or short."""

    symbol: str
    #: Shorts are a paper-only experiment; see ``shorts`` in settings.yaml.
    side: Side = Side.LONG
    created_at: datetime
    regime: str

    entry_price: float = Field(gt=0)
    stop_price: float = Field(gt=0)
    target_price: float = Field(gt=0)
    risk_reward: float = Field(gt=0)

    composite_score: float = Field(ge=0, le=100)
    confidence: float = Field(ge=0, le=1)

    position_size_usd: float = Field(ge=0)
    position_fraction: float = Field(ge=0, le=1)
    expected_holding_bars: int = Field(ge=1)

    #: Human-readable evidence, most important first.
    reasoning: list[str] = Field(default_factory=list)

    #: Set once the signal is offered at a live price: the daily close it was
    #: chosen from. Until then the entry, stop and target belong to that close.
    chosen_at_close: float | None = None

    #: False when the regime gate blocked the trade. Watchlist entries
    #: carry full analysis but must never be traded or paper-traded.
    actionable: bool = True

    @property
    def is_live(self) -> bool:
        """True when the entry is what the coin costs now, not an old close."""
        return self.chosen_at_close is not None

    @model_validator(mode="after")
    def _geometry_sane(self) -> TradeSignal:
        if not geometry_ok(self.side, self.entry_price, self.stop_price, self.target_price):
            order = (
                "stop < entry < target" if self.side is Side.LONG else "target < entry < stop"
            )
            raise ValueError(f"{self.side.value} signal requires {order}")
        return self


class OpenTrade(BaseModel):
    """A paper trade that is running, valued at the newest price."""

    symbol: str
    entry: float
    now: float
    stop: float
    target: float
    pnl_usd: float
    #: Something the reader should know about it.
    note: str = ""
