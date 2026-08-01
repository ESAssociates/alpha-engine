"""Walk-forward window generation.

Parameters may only ever be chosen on a train window and judged on the
test window that FOLLOWS it in time. Aggregating the out-of-sample test
segments approximates how the strategy would actually have been traded.
"""

from __future__ import annotations

from typing import NamedTuple

from alpha_engine.config.settings import WalkforwardParams


class Window(NamedTuple):
    """Index bounds (half-open) for one walk-forward fold."""

    train_start: int
    train_end: int   # == test_start
    test_end: int


def walkforward_windows(n_bars: int, params: WalkforwardParams) -> list[Window]:
    """Generate chronological train/test folds over ``n_bars`` bars.

    Guarantees:
    - Every test range starts exactly where its train range ends
      (no gap, no overlap, no leakage).
    - Test ranges never extend past the data.

    Returns:
        Possibly-empty list of Windows (empty if data is too short).
    """
    windows: list[Window] = []
    start = 0
    while True:
        train_end = start + params.train_bars
        test_end = train_end + params.test_bars
        if test_end > n_bars:
            break
        windows.append(Window(start, train_end, test_end))
        start += params.step_bars
    return windows
