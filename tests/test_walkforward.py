"""Walk-forward windows: leakage-free by construction."""

from itertools import pairwise

from alpha_engine.backtesting.walkforward import walkforward_windows
from alpha_engine.config.settings import WalkforwardParams


def params(train: int, test: int, step: int) -> WalkforwardParams:
    return WalkforwardParams(train_bars=train, test_bars=test, step_bars=step)


def test_windows_cover_data_without_leakage() -> None:
    windows = walkforward_windows(1000, params(500, 125, 125))
    assert len(windows) == 4
    for w in windows:
        assert w.train_end == w.train_start + 500
        assert w.test_end == w.train_end + 125   # test immediately follows train
        assert w.test_end <= 1000
    # consecutive test segments are contiguous and non-overlapping
    for a, b in pairwise(windows):
        assert b.train_end == a.train_end + 125


def test_too_little_data_yields_no_windows() -> None:
    assert walkforward_windows(100, params(500, 125, 125)) == []


def test_exact_fit_single_window() -> None:
    windows = walkforward_windows(625, params(500, 125, 125))
    assert len(windows) == 1
    assert windows[0] == (0, 500, 625)
