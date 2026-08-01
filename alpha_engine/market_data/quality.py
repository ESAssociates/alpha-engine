"""Data-quality validation for candle series.

Garbage in, garbage out: a factor computed on bad data is worse than no
factor at all, because it looks like evidence. Every series passes these
checks before it may enter the research database.

All thresholds come from ``config/settings.yaml`` (data_quality section).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from itertools import pairwise

from alpha_engine.config.settings import DataQualityParams
from alpha_engine.market_data.schemas import Candle, IssueSeverity, QualityIssue

# Timeframe string -> bar duration. Extend as new timeframes are added.
TIMEFRAME_DELTAS: dict[str, timedelta] = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
    "1w": timedelta(weeks=1),
}


def validate_series(
    candles: Sequence[Candle],
    timeframe: str,
    params: DataQualityParams,
    now: datetime | None = None,
) -> list[QualityIssue]:
    """Run all quality checks on an ascending-sorted candle series.

    Args:
        candles: Candles sorted ascending by ``ts``.
        timeframe: Timeframe string, must exist in ``TIMEFRAME_DELTAS``.
        params: Thresholds from configuration.
        now: Injection point for staleness checks in tests.

    Returns:
        List of issues found; empty list means the series is clean.
    """
    issues: list[QualityIssue] = []
    if not candles:
        issues.append(
            QualityIssue(
                code="EMPTY", severity=IssueSeverity.ERROR, message="series contains no candles"
            )
        )
        return issues

    delta = TIMEFRAME_DELTAS.get(timeframe)
    if delta is None:
        issues.append(
            QualityIssue(
                code="UNKNOWN_TIMEFRAME",
                severity=IssueSeverity.ERROR,
                message=f"unknown timeframe '{timeframe}'",
            )
        )
        return issues

    issues.extend(_check_ordering_and_duplicates(candles))
    issues.extend(_check_gaps(candles, delta, params.max_gap_bars))
    if params.enforce_ohlc_invariants:
        issues.extend(_check_ohlc_invariants(candles))
    issues.extend(_check_return_outliers(candles, params.max_abs_log_return))
    issues.extend(_check_staleness(candles, delta, params.staleness_intervals, now))
    return issues


def _check_ordering_and_duplicates(candles: Sequence[Candle]) -> list[QualityIssue]:
    """Series must be strictly ascending — duplicates corrupt factor math."""
    issues: list[QualityIssue] = []
    for prev, curr in pairwise(candles):
        if curr.ts == prev.ts:
            issues.append(
                QualityIssue(
                    code="DUPLICATE_TS",
                    severity=IssueSeverity.ERROR,
                    message=f"duplicate timestamp {curr.ts.isoformat()}",
                    ts=curr.ts,
                )
            )
        elif curr.ts < prev.ts:
            issues.append(
                QualityIssue(
                    code="OUT_OF_ORDER",
                    severity=IssueSeverity.ERROR,
                    message=f"timestamp {curr.ts.isoformat()} precedes {prev.ts.isoformat()}",
                    ts=curr.ts,
                )
            )
    return issues


def _check_gaps(
    candles: Sequence[Candle], delta: timedelta, max_gap_bars: int
) -> list[QualityIssue]:
    """Flag runs of missing bars longer than the configured tolerance."""
    issues: list[QualityIssue] = []
    for prev, curr in pairwise(candles):
        if curr.ts <= prev.ts:
            continue  # handled by ordering check
        missing = int((curr.ts - prev.ts) / delta) - 1
        if missing > max_gap_bars:
            issues.append(
                QualityIssue(
                    code="GAP",
                    severity=IssueSeverity.WARNING,
                    message=f"{missing} missing bars before {curr.ts.isoformat()}",
                    ts=curr.ts,
                )
            )
    return issues


def _check_ohlc_invariants(candles: Sequence[Candle]) -> list[QualityIssue]:
    """high must bound open/close/low; violations are data errors."""
    issues: list[QualityIssue] = []
    for c in candles:
        if not (c.high >= c.open and c.high >= c.close and c.high >= c.low <= min(c.open, c.close)):
            issues.append(
                QualityIssue(
                    code="OHLC_INVARIANT",
                    severity=IssueSeverity.ERROR,
                    message=(
                        f"invalid OHLC at {c.ts.isoformat()}: "
                        f"o={c.open} h={c.high} l={c.low} c={c.close}"
                    ),
                    ts=c.ts,
                )
            )
    return issues


def _check_return_outliers(
    candles: Sequence[Candle], max_abs_log_return: float
) -> list[QualityIssue]:
    """Flag single-bar log returns beyond the configured bound."""
    issues: list[QualityIssue] = []
    for prev, curr in pairwise(candles):
        if prev.close <= 0 or curr.close <= 0:
            continue  # positive-price constraint enforced by schema
        log_ret = abs(math.log(curr.close / prev.close))
        if log_ret > max_abs_log_return:
            issues.append(
                QualityIssue(
                    code="OUTLIER_RETURN",
                    severity=IssueSeverity.WARNING,
                    message=(
                        f"|log return| {log_ret:.3f} > {max_abs_log_return} "
                        f"at {curr.ts.isoformat()}"
                    ),
                    ts=curr.ts,
                )
            )
    return issues


def _check_staleness(
    candles: Sequence[Candle],
    delta: timedelta,
    staleness_intervals: int,
    now: datetime | None,
) -> list[QualityIssue]:
    """Flag series whose last bar is too old to be current."""
    current_time = now or datetime.now(timezone.utc)
    last = candles[-1].ts
    if current_time - last > delta * (staleness_intervals + 1):
        return [
            QualityIssue(
                code="STALE",
                severity=IssueSeverity.WARNING,
                message=f"last bar {last.isoformat()} is stale relative to {current_time.isoformat()}",
                ts=last,
            )
        ]
    return []


def has_blocking_errors(issues: Sequence[QualityIssue]) -> bool:
    """True if any issue is severe enough to exclude the series."""
    return any(i.severity is IssueSeverity.ERROR for i in issues)
