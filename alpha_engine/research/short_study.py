"""Does the short rule earn anything, and is it the rule that earns it?

A falling market makes shorting look easy, because almost any short opened
before a crash makes money. That is a fact about the crash, not about the
rule. This study therefore never reports the rule's profit alone. It puts
three things next to it:

    the opposite    short the coins the rule likes LEAST, in the same
                    market. If choosing helps, this must do worse.
    a coin flip     short random coins with the same persistence as the real
                    scores, many times over. If the rule does not beat most
                    of them, the choice of coins adds nothing.
    a range         how much the average moves when whole weeks are redrawn.
                    Shorts opened in one week win or lose together, so 100
                    trades carry far less evidence than the count suggests.

It also reports how much of the profit came from the single best month,
because one good month can make a year look like a strategy.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from alpha_engine.config import Parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.core.side import Side
from alpha_engine.research.panel import ScorePanel, short_scores
from alpha_engine.research.portfolio_backtest import (
    PooledResult,
    PooledTrade,
    run_composite_backtest,
)
from alpha_engine.research.weighting_study import persistent_random_panel

log = get_logger(__name__)

#: Fewer trades than this are not interpreted at all.
MIN_TRADES = 30
#: Share of random portfolios the rule must beat before its choices count.
BEATS_RANDOM = 0.95
#: Width of the reported range: 90% of redrawn histories fall inside it.
RANGE_COVERAGE = 0.90
RESAMPLES = 2_000


class ShortArm(BaseModel):
    """One way of choosing what to short, over the whole history."""

    name: str
    description: str
    n_trades: int = 0
    win_rate: float = 0.0
    expectancy_r: float = 0.0
    total_r: float = 0.0
    by_regime: dict[str, dict[str, float]] = Field(default_factory=dict)


class ShortStudy(BaseModel):
    """The rule, its controls, and what they add up to."""

    rule: ShortArm
    opposite: ShortArm
    random: list[ShortArm] = Field(default_factory=list)
    n_weeks: int = 0
    low_r: float = 0.0
    high_r: float = 0.0
    best_month: str = ""
    without_best_month_r: float = 0.0
    """Average result per short once the most profitable month is removed."""
    verdict: str = ""

    @property
    def random_mean_r(self) -> float:
        """Average result of a coin flip."""
        values = [a.expectancy_r for a in self.random if a.n_trades]
        return float(np.mean(values)) if values else 0.0

    @property
    def beats_random(self) -> float:
        """Share of the coin-flip portfolios the rule did better than."""
        values = [a.expectancy_r for a in self.random if a.n_trades]
        if not values:
            return 0.0
        return sum(self.rule.expectancy_r > v for v in values) / len(values)


def _arm(name: str, description: str, pooled: PooledResult) -> ShortArm:
    return ShortArm(
        name=name,
        description=description,
        n_trades=pooled.n_trades,
        win_rate=pooled.win_rate,
        expectancy_r=pooled.expectancy_r,
        total_r=pooled.expectancy_r * pooled.n_trades,
        by_regime=pooled.by_regime,
    )


def weekly_range(
    trades: Sequence[PooledTrade], seed: int = 0, resamples: int = RESAMPLES
) -> tuple[int, float, float]:
    """(weeks, low, high) of the average result when whole weeks are redrawn.

    Redrawing single trades would treat five shorts opened on the same day
    as five independent bets. They are one bet, on the market falling.
    """
    by_week: dict[tuple[int, int], list[float]] = defaultdict(list)
    for trade in trades:
        year, week, _ = trade.entry_ts.isocalendar()
        by_week[(year, week)].append(trade.r_multiple)
    if not by_week:
        return 0, 0.0, 0.0

    sums = np.array([sum(v) for v in by_week.values()])
    counts = np.array([len(v) for v in by_week.values()])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(resamples, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    tail = (1.0 - RANGE_COVERAGE) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return len(sums), float(low), float(high)


def without_best_month(trades: Sequence[PooledTrade]) -> tuple[str, float]:
    """(month, average of all other trades) for the most profitable month."""
    by_month: dict[str, list[float]] = defaultdict(list)
    for trade in trades:
        by_month[f"{trade.entry_ts:%b %Y}"].append(trade.r_multiple)
    if not by_month:
        return "", 0.0
    best = max(by_month, key=lambda month: sum(by_month[month]))
    rest = [r for month, values in by_month.items() if month != best for r in values]
    return best, float(np.mean(rest)) if rest else 0.0


def in_same_markets(control: PooledResult, rule: PooledResult) -> PooledResult:
    """Reweight a control to the market states the rule traded in.

    Shorts opened in a mixed market do worse than in a falling one. The rule
    rarely acts in a mixed market and a random control always does, so a
    plain average would make the rule look good for being patient rather
    than for choosing well.
    """
    shares = {k: v["n_trades"] / rule.n_trades for k, v in rule.by_regime.items()}
    known = {k: share for k, share in shares.items() if k in control.by_regime}
    total = sum(known.values())
    if not total:
        return control
    return control.model_copy(update={
        field: sum(share * control.by_regime[k][key] for k, share in known.items()) / total
        for field, key in (("expectancy_r", "mean_r"), ("win_rate", "win_rate"))
    })


def run_short_study(
    panel: ScorePanel, params: Parameters, n_random: int = 20, seed: int = 4000
) -> ShortStudy:
    """Backtest the short rule beside its controls.

    Args:
        panel: Point-in-time scores and prices.
        params: Full configuration; the short rule is read from ``shorts``.
        n_random: How many coin-flip portfolios to draw.
        seed: First random seed, so a report can be reproduced exactly.
    """
    pooled = run_composite_backtest(panel, params, side=Side.SHORT)
    rule = _arm("the rule", "short weak coins that are easy to trade", pooled)

    def control(name: str, description: str, scores: pd.DataFrame) -> ShortArm:
        result = run_composite_backtest(panel, params, side=Side.SHORT, scores=scores)
        return _arm(name, description, in_same_markets(result, pooled))

    opposite = control(
        "opposite",
        "CONTROL: short the coins the rule likes least",
        100.0 - short_scores(panel, params),
    )
    random = [
        control(
            f"random_{i + 1}",
            "CONTROL: short random coins",
            persistent_random_panel(panel, seed=seed + i),
        )
        for i in range(n_random)
    ]
    weeks, low, high = weekly_range(pooled.trades)
    month, rest = without_best_month(pooled.trades)
    study = ShortStudy(
        rule=rule, opposite=opposite, random=random,
        n_weeks=weeks, low_r=low, high_r=high,
        best_month=month, without_best_month_r=rest,
    )
    study.verdict = _verdict(study)
    log.info("short study: %s", study.verdict)
    return study


def _verdict(study: ShortStudy) -> str:
    """Say what was shown, and refuse to say more."""
    rule = study.rule
    if rule.n_trades < MIN_TRADES:
        return f"only {rule.n_trades} shorts — too few to say anything"

    facts = (
        f"{rule.expectancy_r:+.2f}R per short over {rule.n_trades} trades in "
        f"{study.n_weeks} different weeks (range {study.low_r:+.2f}R to "
        f"{study.high_r:+.2f}R); random shorts earned {study.random_mean_r:+.2f}R and "
        f"the rule beat {study.beats_random:.0%} of them; the opposite choice earned "
        f"{study.opposite.expectancy_r:+.2f}R; without its best month "
        f"({study.best_month}) the rule earned {study.without_best_month_r:+.2f}R"
    )
    if study.low_r <= 0:
        return f"NO EVIDENCE THAT SHORTING PAYS: {facts}"
    if study.beats_random < BEATS_RANDOM or study.opposite.expectancy_r >= rule.expectancy_r:
        return (
            f"SHORTING PAID, BUT NOT BECAUSE OF THE CHOICE OF COINS: {facts}. Any coin "
            f"would have done, so this only shows that the market fell"
        )
    return (
        f"the rule beat its controls: {facts}. That is a reason to keep testing on "
        f"paper, not a reason to use real money"
    )


def format_short_table(study: ShortStudy) -> list[str]:
    """Render the study for the validation report."""
    lines = [
        f"{'shorted':<15} {'trades':>7} {'win':>6} {'exp R':>8} {'total R':>9}  what it is"
    ]
    lines.extend(
        f"{a.name:<15} {a.n_trades:>7} {a.win_rate:>5.0%} "
        f"{a.expectancy_r:>+8.2f} {a.total_r:>+9.1f}  {a.description}"
        for a in [study.rule, study.opposite, *study.random]
    )
    if study.rule.by_regime:
        cells = ", ".join(
            f"{label} {v['n_trades']:.0f}@{v['mean_r']:+.2f}R"
            for label, v in sorted(study.rule.by_regime.items())
        )
        lines.append(f"\nthe rule by market state: {cells}")
    return lines
