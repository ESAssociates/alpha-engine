"""Data-quality validators: every check has a positive and negative case."""

from datetime import timedelta

from alpha_engine.market_data.quality import has_blocking_errors, validate_series
from alpha_engine.market_data.schemas import Candle, IssueSeverity
from tests.conftest import T0, make_candles


def test_clean_series_passes(params) -> None:
    candles = make_candles(30)
    issues = validate_series(candles, "1d", params.data_quality, now=candles[-1].ts + timedelta(days=1))
    assert issues == []


def test_empty_series_is_error(params) -> None:
    issues = validate_series([], "1d", params.data_quality)
    assert issues[0].code == "EMPTY"
    assert has_blocking_errors(issues)


def test_unknown_timeframe_is_error(params) -> None:
    issues = validate_series(make_candles(5), "3d", params.data_quality)
    assert issues[0].code == "UNKNOWN_TIMEFRAME"


def test_gap_detected(params) -> None:
    candles = make_candles(10)
    gapped = candles[:5] + [c.model_copy(update={"ts": c.ts + timedelta(days=5)}) for c in candles[5:]]
    issues = validate_series(gapped, "1d", params.data_quality, now=gapped[-1].ts + timedelta(days=1))
    assert any(i.code == "GAP" for i in issues)


def test_small_gap_tolerated(params) -> None:
    candles = make_candles(10)
    # remove 2 bars (tolerance is 3)
    small_gap = candles[:5] + candles[7:]
    issues = validate_series(small_gap, "1d", params.data_quality, now=candles[-1].ts + timedelta(days=1))
    assert not any(i.code == "GAP" for i in issues)


def test_duplicate_timestamp_is_error(params) -> None:
    candles = make_candles(5)
    dup = candles + [candles[-1]]
    issues = validate_series(dup, "1d", params.data_quality, now=candles[-1].ts + timedelta(days=1))
    assert any(i.code == "DUPLICATE_TS" and i.severity is IssueSeverity.ERROR for i in issues)
    assert has_blocking_errors(issues)


def test_ohlc_invariant_violation_is_error(params) -> None:
    candles = make_candles(3)
    bad = candles[1].model_copy(update={"high": candles[1].low * 0.5})
    series = [candles[0], bad, candles[2]]
    issues = validate_series(series, "1d", params.data_quality, now=candles[-1].ts + timedelta(days=1))
    assert any(i.code == "OHLC_INVARIANT" for i in issues)


def test_return_outlier_flagged(params) -> None:
    candles = make_candles(5)
    spiked = candles[3].model_copy(update={"close": candles[2].close * 3.0, "high": candles[2].close * 3.1})
    series = candles[:3] + [spiked] + candles[4:]
    issues = validate_series(series, "1d", params.data_quality, now=candles[-1].ts + timedelta(days=1))
    assert any(i.code == "OUTLIER_RETURN" for i in issues)


def test_stale_series_flagged(params) -> None:
    candles = make_candles(5)
    now = candles[-1].ts + timedelta(days=10)
    issues = validate_series(candles, "1d", params.data_quality, now=now)
    assert any(i.code == "STALE" for i in issues)
    assert not has_blocking_errors(issues)  # stale is a warning, not a block
