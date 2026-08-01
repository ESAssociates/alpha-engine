"""The trade signal: a complete, self-justifying research card.

Nothing here is advice — a signal is a statement of evidence: "these
factors, in this regime, produced this score, and here is the exact
risk framework under which the setup was evaluated."
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, model_validator


class TradeSignal(BaseModel):
    """One fully-specified long swing setup."""

    symbol: str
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

    #: False when the regime gate blocked the trade. Watchlist entries
    #: carry full analysis but must never be traded or paper-traded.
    actionable: bool = True

    @model_validator(mode="after")
    def _geometry_sane(self) -> TradeSignal:
        if not self.stop_price < self.entry_price < self.target_price:
            raise ValueError("long signal requires stop < entry < target")
        return self
