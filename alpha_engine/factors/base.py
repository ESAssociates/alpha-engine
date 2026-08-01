"""Factor interface.

A factor maps OHLCV history to one raw value per bar. Contract:

- Point-in-time: the value at row i may use rows 0..i ONLY. In practice
  this means rolling/shift operations exclusively — never ``.mean()`` over
  the whole series, never anything centered or forward-looking.
- Warmup rows are NaN, never fabricated.
- Raw values are comparable ACROSS assets at the same timestamp; the
  normalizer turns them into 0-100 percentile scores cross-sectionally.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Factor(ABC):
    """One independent, explainable scoring dimension."""

    #: Unique factor name used in config, registry, and reports.
    name: str = "factor"

    #: If False, smaller raw values earn HIGHER scores (e.g. volatility).
    higher_is_better: bool = True

    @abstractmethod
    def compute(self, df: pd.DataFrame) -> pd.Series:
        """Return one raw value per bar (NaN during warmup).

        Args:
            df: OHLCV frame with columns [ts, open, high, low, close, volume].
        """

    def latest(self, df: pd.DataFrame) -> float:
        """Convenience: the most recent raw value (may be NaN)."""
        series = self.compute(df)
        return float(series.iloc[-1]) if len(series) else float("nan")
