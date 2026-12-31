"""The short-selling study must find an edge when there is one, and only then.

A study that always says "no evidence" is as useless as one that always finds
a winner. So it is run on two made-up markets: one where weak coins really do
keep falling, and one where the scores mean nothing. The controls are tested
too, because an unfair control can manufacture an edge out of nothing.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from alpha_engine.core.side import Side
from alpha_engine.research.panel import ScorePanel, short_scores, tradeable_mask
from alpha_engine.research.portfolio_backtest import (
    PooledResult,
    PooledTrade,
    run_composite_backtest,
)
from alpha_engine.research.short_study import (
    ShortArm,
    ShortStudy,
    _verdict,
    format_short_table,
    in_same_markets,
    run_short_study,
    weekly_range,
    without_best_month,
)
from alpha_engine.scoring.schemas import AssetScore
from alpha_engine.signals.rules import side_score

T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
N_COINS, N_DAYS = 12, 220


def make_panel(informative: bool, seed: int = 1, regime: str = "bear") -> ScorePanel:
    """Coins 0-3 fall steadily, the rest rise. Scores reveal that, or do not."""
    rng = np.random.default_rng(seed)
    days = pd.DatetimeIndex([T0 + timedelta(days=i) for i in range(N_DAYS)])
    drift = np.where(np.arange(N_COINS) < 4, -0.02, 0.01)
    names = [f"C{i:02d}" for i in range(N_COINS)]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(drift, 0.02, (N_DAYS, N_COINS)), axis=0)),
        index=days, columns=names,
    )
    order = np.arange(N_COINS) if informative else rng.permutation(N_COINS)
    # Eight points apart, with a little daily wobble that never changes the order.
    wobble = rng.uniform(-1, 1, (N_DAYS, N_COINS))
    scores = pd.DataFrame(5.0 + order * 8.0 + wobble, index=days, columns=names)
    bars = {}
    for name in names:
        c = close[name]
        frame = pd.DataFrame({"open": c.shift(1).fillna(c.iloc[0]), "close": c})
        frame["high"] = frame[["open", "close"]].max(axis=1) * 1.005
        frame["low"] = frame[["open", "close"]].min(axis=1) * 0.995
        frame["volume"] = 1e8 / c                      # $100m a day: always tradeable
        frame.index.name = "ts"
        bars[name] = frame
    return ScorePanel(
        composite=scores,
        rank=scores.rank(axis=1, ascending=False, method="min"),
        # One factor carries the whole score, so the short score is its reverse.
        factor_scores={"trend": scores}, factor_raw={}, close=close, bars=bars,
        regime=pd.Series(regime, index=days, dtype=object),
        n_eligible=pd.Series(N_COINS, index=days),
    )


@pytest.fixture(scope="module")
def studies(params_module):
    p = params_module.model_copy(deep=True)
    p.shorts.top_n = 3
    return {
        informative: run_short_study(make_panel(informative, seed=4), p, n_random=6)
        for informative in (True, False)
    }


def test_a_real_edge_is_found(studies) -> None:
    study = studies[True]
    assert study.rule.n_trades >= 30
    assert study.rule.expectancy_r > 0.5
    assert study.low_r > 0
    assert study.opposite.expectancy_r < 0             # the strong coins rose
    assert study.beats_random == 1.0
    assert study.verdict.startswith("the rule beat its controls")
    assert "not a reason to use real money" in study.verdict


def test_scores_that_mean_nothing_are_not_called_an_edge(studies) -> None:
    assert not studies[False].verdict.startswith("the rule beat its controls")


def test_nothing_is_shorted_where_the_rule_forbids_it(params) -> None:
    pooled = run_composite_backtest(make_panel(True, regime="bull"), params, side=Side.SHORT)
    assert pooled.n_trades == 0


def test_the_backtest_shorts_the_weakest_and_buys_the_strongest(params) -> None:
    p = params.model_copy(deep=True)
    p.shorts.top_n = p.signals.top_n = 1
    p.signals.min_composite = dict.fromkeys(p.signals.min_composite, 0.0)
    panel = make_panel(True)
    shorts = run_composite_backtest(panel, p, side=Side.SHORT)
    buys = run_composite_backtest(panel, p)
    assert {t.symbol for t in shorts.trades} == {"C00"}
    assert {t.symbol for t in buys.trades} == {f"C{N_COINS - 1:02d}"}
    assert shorts.expectancy_r > 0 and buys.expectancy_r > 0


def test_research_scores_equal_the_live_ones(params) -> None:
    """Two implementations, one table and one per coin. They must agree."""
    panel = make_panel(True)
    rng = np.random.default_rng(3)
    shape = panel.composite.shape
    panel.factor_scores = {
        name: pd.DataFrame(rng.uniform(0, 100, shape), panel.composite.index,
                           panel.composite.columns).mask(rng.random(shape) < 0.1)
        for name in params.scoring.weights
    }
    table = short_scores(panel, params)
    for day in (0, 100, N_DAYS - 1):
        for coin in panel.composite.columns:
            factors = {
                name: float(frame.iloc[day][coin])
                for name, frame in panel.factor_scores.items()
                if pd.notna(frame.iloc[day][coin])
            }
            live = AssetScore(symbol=coin, composite=50.0, factor_scores=factors, factor_raw={})
            assert table.iloc[day][coin] == pytest.approx(side_score(live, params, Side.SHORT))


def test_the_backtest_skips_thin_coins_as_the_live_gate_does(params) -> None:
    from alpha_engine.risk.liquidity_gate import check_capacity

    panel = make_panel(True)
    panel.bars["C00"]["volume"] = 1.0                       # the best short, but thin
    panel.bars["C01"].loc[panel.bars["C01"].index[120:], "volume"] = 1.0
    mask = tradeable_mask(panel, params)
    for coin in ("C00", "C01", "C02"):
        for day in (60, 125, 200):
            live, _, _ = check_capacity(
                panel.bars[coin].iloc[: day + 1], 0.0, params.liquidity_gate
            )
            assert bool(mask[coin].iloc[day]) is live
    p = params.model_copy(deep=True)
    p.shorts.top_n = 1
    traded = {t.symbol for t in run_composite_backtest(panel, p, side=Side.SHORT).trades}
    assert "C00" not in traded and "C02" in traded          # the place went to the next coin


def _trade(day: int, r: float) -> PooledTrade:
    ts = T0 + timedelta(days=day)
    return PooledTrade(
        symbol="X", entry_ts=ts, exit_ts=ts, r_multiple=r, bars_held=1,
        exit_reason="stop", regime="bear",
    )


def test_trades_of_one_week_count_as_one_piece_of_evidence() -> None:
    """Fifty winners from a single week are one lucky week, not fifty proofs."""
    one_week = [_trade(5, 1.0) for _ in range(50)] + [_trade(40, -1.0)]
    weeks, low, _ = weekly_range(one_week)
    assert weeks == 2
    assert low == pytest.approx(-1.0)                  # the good week may not repeat
    spread = [_trade(7 * i, 1.0 if i % 5 else -1.0) for i in range(50)]
    weeks, low, _ = weekly_range(spread)
    assert weeks == 50
    assert low > 0
    assert weekly_range([]) == (0, 0.0, 0.0)


def test_the_best_month_is_taken_out_whole() -> None:
    """January earned +10 of the +8 total. Without it, the rule loses."""
    trades = [_trade(d, 1.0) for d in range(10)] + [_trade(40 + d, -1.0) for d in range(2)]
    assert without_best_month(trades) == ("Jan 2025", -1.0)
    assert without_best_month(trades[:3]) == ("Jan 2025", 0.0)      # nothing else is left
    assert without_best_month([]) == ("", 0.0)


def test_a_control_is_judged_in_the_same_markets_as_the_rule() -> None:
    """The control lost only in mixed markets, where the rule hardly traded."""
    def result(**mean_r: tuple[int, float]) -> PooledResult:
        regimes = {
            k: {"n_trades": float(n), "mean_r": r, "win_rate": 0.5} for k, (n, r) in mean_r.items()
        }
        n = sum(int(v["n_trades"]) for v in regimes.values())
        total = sum(v["n_trades"] * v["mean_r"] for v in regimes.values())
        return PooledResult(n_trades=n, expectancy_r=total / n, by_regime=regimes)

    rule = result(bear=(90, 0.3), neutral=(10, 0.0))
    control = result(bear=(100, 0.3), neutral=(100, -0.5))
    assert control.expectancy_r == pytest.approx(-0.1)
    fair = in_same_markets(control, rule)
    assert fair.expectancy_r == pytest.approx(0.9 * 0.3 + 0.1 * -0.5)
    # A market state the control never met is left out, not counted as zero.
    assert in_same_markets(result(bear=(50, 0.2)), rule).expectancy_r == pytest.approx(0.2)


def test_the_study_applies_that_correction_to_its_controls(params) -> None:
    """A rule that sits out mixed markets must not be praised for its patience."""
    from alpha_engine.research.weighting_study import persistent_random_panel

    panel = make_panel(True, seed=4)
    panel.regime.iloc[::2] = "neutral"                 # only the very best qualify there
    study = run_short_study(panel, params, n_random=1, seed=77)
    rule = run_composite_backtest(panel, params, side=Side.SHORT)
    raw = run_composite_backtest(
        panel, params, side=Side.SHORT, scores=persistent_random_panel(panel, seed=77)
    )
    fair = in_same_markets(raw, rule)
    assert fair.expectancy_r != pytest.approx(raw.expectancy_r)      # it matters here
    assert study.random[0].expectancy_r == pytest.approx(fair.expectancy_r)


def _study(rule: float, low: float, opposite: float, random: list[float], n: int = 200):
    study = ShortStudy(
        rule=ShortArm(name="the rule", description="", n_trades=n, expectancy_r=rule),
        opposite=ShortArm(name="opposite", description="", n_trades=n, expectancy_r=opposite),
        random=[
            ShortArm(name=f"random_{i}", description="", n_trades=n, expectancy_r=r)
            for i, r in enumerate(random)
        ],
        n_weeks=40, low_r=low, high_r=rule + 0.2,
    )
    return _verdict(study)


def test_the_verdict_says_only_what_was_shown() -> None:
    assert _study(0.02, -0.19, 0.01, [0.0]).startswith("NO EVIDENCE")
    # Profitable, but so was everything else: the market fell.
    assert "NOT BECAUSE OF THE CHOICE" in _study(0.4, 0.1, 0.1, [0.5, 0.3])
    assert "NOT BECAUSE OF THE CHOICE" in _study(0.4, 0.1, 0.4, [0.0] * 20)
    assert _study(0.4, 0.1, -0.2, [0.0] * 20).startswith("the rule beat its controls")
    assert "too few" in _study(0.9, 0.5, -1.0, [0.0] * 20, n=29)


def test_the_table_lists_the_rule_first_and_every_control(studies) -> None:
    lines = format_short_table(studies[True])
    assert lines[1].startswith("the rule")
    assert lines[2].startswith("opposite")
    assert sum(line.startswith("random_") for line in lines) == 6
    assert "bear" in lines[-1]
