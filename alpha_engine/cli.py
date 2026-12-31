"""Command-line entry points.

    alpha init-db          create tables
    alpha sync-universe    refresh the asset universe only
    alpha ingest           full cycle: universe + OHLCV backfill/update
    alpha status           show latest ingestion runs
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from sqlalchemy import select

import alpha_engine.database.repository  # noqa: F401 — ensure models registered
from alpha_engine.core.display import format_price
from alpha_engine.core.logging import get_logger
from alpha_engine.core.side import Side, gross_pnl, risk_per_unit
from alpha_engine.database.engine import get_session_factory, init_db
from alpha_engine.database.models import IngestionRun

if TYPE_CHECKING:
    from alpha_engine.database.models import PaperTrade
    from alpha_engine.pipeline import Pipeline
    from alpha_engine.reporting.performance import LedgerPerformance

app = typer.Typer(help="Alpha Engine — crypto research platform CLI", no_args_is_help=True)
log = get_logger(__name__)


@app.command("init-db")
def cmd_init_db() -> None:
    """Create all database tables (idempotent)."""
    init_db()
    typer.echo("Database initialized.")


@app.command("sync-universe")
def cmd_sync_universe() -> None:
    """Refresh the research universe from CoinGecko + exchange listings."""
    from alpha_engine.market_data.ccxt_provider import CCXTProvider
    from alpha_engine.market_data.coingecko_provider import CoinGeckoProvider
    from alpha_engine.market_data.ingestion import IngestionService

    init_db()
    service = IngestionService(CCXTProvider(), CoinGeckoProvider())
    with get_session_factory()() as session:
        assets = service.sync_universe(session)
        session.commit()
    typer.echo(f"Universe synced: {len(assets)} active assets.")


@app.command("ingest")
def cmd_ingest() -> None:
    """Run a full ingestion cycle (universe + OHLCV)."""
    from alpha_engine.market_data.ccxt_provider import CCXTProvider
    from alpha_engine.market_data.coingecko_provider import CoinGeckoProvider
    from alpha_engine.market_data.ingestion import IngestionService

    init_db()
    service = IngestionService(CCXTProvider(), CoinGeckoProvider())
    with get_session_factory()() as session:
        run = service.run(session)
    typer.echo(
        f"Run {run.status}: {run.assets_processed} assets, "
        f"{run.bars_written} bars, {run.quality_issues} issues."
    )


@app.command("backtest")
def cmd_backtest(
    symbol: str = typer.Argument(..., help="Asset symbol, e.g. BTC"),
    timeframe: str = typer.Option("1d", help="Bar timeframe, e.g. 1d or 4h"),
    strategy: str = typer.Option("ma_cross", help="Strategy name from settings.yaml"),
) -> None:
    """Backtest a strategy on stored data and print the metrics report."""
    from alpha_engine.backtesting.data import load_bars
    from alpha_engine.backtesting.engine import Backtester
    from alpha_engine.backtesting.strategy import MovingAverageCrossStrategy
    from alpha_engine.config import get_parameters

    params = get_parameters()
    if strategy != "ma_cross":
        raise typer.BadParameter(f"unknown strategy '{strategy}' (available: ma_cross)")
    strat = MovingAverageCrossStrategy(**params.strategies["ma_cross"])

    init_db()
    with get_session_factory()() as session:
        df = load_bars(session, symbol.upper(), timeframe)

    result = Backtester(params.backtest).run(df, strat, symbol=symbol.upper(), timeframe=timeframe)
    m = result.metrics
    typer.echo(f"\n{result.strategy_name} on {result.symbol} {timeframe}  "
               f"({result.start_ts:%Y-%m-%d} -> {result.end_ts:%Y-%m-%d})")
    typer.echo("-" * 56)
    rows = [
        ("Trades", f"{m.n_trades}"),
        ("Win rate", f"{m.win_rate:.1%}"),
        ("Profit factor", f"{m.profit_factor:.2f}"),
        ("Expectancy", f"${m.expectancy_usd:,.2f}"),
        ("Avg winner / loser", f"${m.avg_winner_usd:,.2f} / ${m.avg_loser_usd:,.2f}"),
        ("Avg bars held", f"{m.avg_bars_held:.1f}"),
        ("Total return", f"{m.total_return_pct:+.1f}%"),
        ("CAGR", f"{m.cagr_pct:+.1f}%"),
        ("Sharpe / Sortino", f"{m.sharpe:.2f} / {m.sortino:.2f}"),
        ("Max drawdown", f"{m.max_drawdown_pct:.1f}%"),
        ("Fees paid", f"${m.total_fees_usd:,.2f}"),
        ("Final equity", f"${result.final_equity:,.2f}"),
    ]
    for label, value in rows:
        typer.echo(f"{label:<20} {value}")


@app.command("factors")
def cmd_factors(
    symbol: str = typer.Argument(..., help="Asset symbol, e.g. BTC"),
    timeframe: str = typer.Option("1d", help="Bar timeframe"),
) -> None:
    """Print the latest raw factor values for one asset."""
    from alpha_engine.backtesting.data import load_bars
    from alpha_engine.config import get_parameters
    from alpha_engine.factors.registry import build_factors

    init_db()
    with get_session_factory()() as session:
        df = load_bars(session, symbol.upper(), timeframe)

    typer.echo(f"\nFactors for {symbol.upper()} {timeframe} ({len(df)} bars)")
    typer.echo("-" * 48)
    for factor in build_factors(get_parameters().factors):
        value = factor.latest(df)
        direction = "high=good" if factor.higher_is_better else "low=good"
        typer.echo(f"{factor.name:<12} {value:>16,.4f}   ({direction})")


@app.command("scan")
def cmd_scan(
    top: int = typer.Option(20, help="How many ranked assets to display"),
    no_persist: bool = typer.Option(False, "--no-persist", help="Skip writing snapshots"),
) -> None:
    """Score the whole universe and print the ranked scoreboard."""
    from alpha_engine.scoring.engine import ScoringEngine

    init_db()
    with get_session_factory()() as session:
        result = ScoringEngine().scan(session, persist=not no_persist)

    typer.echo(f"\nRegime: {result.regime.description}")
    typer.echo(f"Scored {len(result.scores)} assets, skipped {len(result.skipped)}\n")
    header = f"{'#':>3}  {'symbol':<8} {'composite':>9}  " + "  ".join(
        f"{name:>10}" for name in (result.scores[0].factor_scores if result.scores else {})
    )
    typer.echo(header)
    typer.echo("-" * len(header))
    for score in result.scores[:top]:
        factor_cols = "  ".join(f"{v:>10.1f}" for v in score.factor_scores.values())
        typer.echo(f"{score.rank:>3}  {score.symbol:<8} {score.composite:>9.1f}  {factor_cols}")
    if result.skipped:
        typer.echo(f"\nSkipped: {', '.join(sorted(result.skipped))}")


@app.command("signals")
def cmd_signals(
    open_paper: bool = typer.Option(
        True, "--paper/--no-paper", help="Open qualified signals as paper trades"
    ),
) -> None:
    """Scan the universe, print qualified trade cards, track them on paper."""
    from alpha_engine.config import get_parameters
    from alpha_engine.scoring.engine import ScoringEngine
    from alpha_engine.signals.generator import SignalGenerator
    from alpha_engine.signals.paper import PaperTrader

    init_db()
    with get_session_factory()() as session:
        scan = ScoringEngine().scan(session)
        generator = SignalGenerator()
        signals = generator.generate(session, scan)
        n_buys = sum(s.side is Side.LONG for s in signals)
        watchlist = generator.watchlist(session, scan, n_signals=n_buys)

        typer.echo(f"\nRegime: {scan.regime.description}")
        if not n_buys:
            typer.echo(f"Not buying: {generator.why_no_buys(scan)}")
        for s in [*signals, *watchlist]:
            if s.side is Side.SHORT:
                label = f"SHORT — {get_parameters().shorts.warning}"
            elif s.actionable:
                label = f"LONG (confidence {s.confidence:.0%})"
            else:
                label = "WATCHLIST — not actionable"
            typer.echo(f"\n=== {s.symbol} — {label} ===")
            typer.echo(f"  entry  {format_price(s.entry_price)}  (last daily close, not live)")
            typer.echo(f"  stop   {format_price(s.stop_price)}")
            typer.echo(f"  target {format_price(s.target_price)}  (R:R {s.risk_reward:.1f})")
            typer.echo(f"  size   ${s.position_size_usd:,.0f} ({s.position_fraction:.0%})")
            typer.echo(f"  hold   ~{s.expected_holding_bars} bars")
            for line in s.reasoning:
                typer.echo(f"  - {line}")

        if open_paper and signals:
            opened = PaperTrader().open_from_signals(session, signals)
            typer.echo(f"\nPaper positions opened: {len(opened)}")


@app.command("paper-update")
def cmd_paper_update() -> None:
    """Advance the paper ledger: check stops/targets on new bars."""
    from alpha_engine.signals.paper import PaperTrader

    init_db()
    with get_session_factory()() as session:
        trader = PaperTrader()
        closed = trader.update(session)
        for t in closed:
            typer.echo(
                f"closed #{t.id} {t.exit_reason:>6} @ {format_price(t.exit_price)} "
                f"pnl ${t.pnl_usd:,.2f}"
            )
        stats = trader.ledger_stats(session)
        typer.echo(
            f"ledger: {stats['open']:.0f} open, {stats['closed']:.0f} closed, "
            f"win rate {stats['win_rate']:.0%}, total pnl ${stats['total_pnl_usd']:,.2f}"
        )


@app.command("run-cycle")
def cmd_run_cycle(
    skip_ingest: bool = typer.Option(False, "--skip-ingest", help="Scan stored data only"),
) -> None:
    """Run the FULL automated cycle: ingest, scan, signals, paper, notify."""
    from alpha_engine.pipeline import Pipeline

    pipeline = Pipeline() if skip_ingest else _live_pipeline()
    init_db()
    with get_session_factory()() as session:
        summary = pipeline.run(session)
    typer.echo(
        f"cycle: regime={summary.regime} scored={summary.n_scored} "
        f"signals={summary.n_signals} opened={summary.n_paper_opened} "
        f"closed={summary.n_paper_closed} shorts_opened={summary.n_shorts_opened} "
        f"shorts_closed={summary.n_shorts_closed} notified={summary.notified}"
    )
    # The cycle still ran on stored prices, but whatever schedules it must
    # be able to tell that from a healthy run.
    if not skip_ingest and not summary.ingested:
        typer.echo("cycle: price download FAILED, stored prices were used", err=True)
        raise typer.Exit(code=2)


def _live_pipeline() -> Pipeline:
    """The model with every connection it needs for live prices."""
    from alpha_engine.config import get_parameters
    from alpha_engine.market_data.binance import BinanceReader
    from alpha_engine.market_data.ccxt_provider import CCXTProvider
    from alpha_engine.market_data.coingecko_provider import CoinGeckoProvider
    from alpha_engine.market_data.ingestion import IngestionService
    from alpha_engine.pipeline import Pipeline

    return Pipeline(
        ingestion=IngestionService(CCXTProvider(), CoinGeckoProvider()),
        binance=BinanceReader() if get_parameters().binance.enabled else None,
    )


@app.command("send-signals")
def cmd_send_signals(
    telegram: bool = typer.Option(
        True, "--telegram/--no-telegram", help="Send them, or only print them here"
    ),
) -> None:
    """Send what can be traded right now, at Binance's price. Records nothing.

    Takes seconds instead of minutes, because it only asks for the prices of
    the coins it is about to show. Exit code 1 when a message did not arrive.
    """
    from alpha_engine.notifications.telegram import TelegramNotifier

    init_db()
    with get_session_factory()() as session:
        messages = _live_pipeline().signals_now(session)
    typer.echo("\n\n----------\n\n".join(messages))
    if telegram:
        sent = TelegramNotifier().send_many(messages)
        typer.echo(f"\n{sent} of {len(messages)} messages sent to Telegram")
        if sent < len(messages):
            raise typer.Exit(code=1)


@app.command("report")
def cmd_report(
    out: str = typer.Option("report.html", help="Output HTML file path"),
    top: int = typer.Option(30, help="Scoreboard depth"),
    email: bool = typer.Option(False, "--email", help="Also send the report by email"),
) -> None:
    """Write the detailed HTML research report, optionally emailing it."""
    from alpha_engine.config import get_parameters
    from alpha_engine.dashboard.report import render_report
    from alpha_engine.notifications.email import EmailNotifier
    from alpha_engine.scoring.engine import ScoringEngine
    from alpha_engine.signals.generator import SignalGenerator

    params = get_parameters()
    init_db()
    with get_session_factory()() as session:
        scan = ScoringEngine().scan(session, persist=False)
        generator = SignalGenerator()
        signals = generator.generate(session, scan)
        n_buys = sum(s.side is Side.LONG for s in signals)
        watchlist = generator.watchlist(session, scan, n_signals=n_buys)
        html = render_report(
            session, scan, signals, watchlist,
            starting_capital=params.risk.paper_capital_usd, top=top,
            short_warning=params.shorts.warning,
        )
    Path(out).write_text(html, encoding="utf-8")
    typer.echo(f"report written to {out}")

    if email:
        subject = (
            f"Alpha Engine — {scan.regime.regime.value.upper()} regime, "
            f"{n_buys} signal(s), {len(scan.scores)} assets scored"
        )
        sent = EmailNotifier().send_html(subject, html)
        typer.echo("report emailed" if sent else "email not configured or failed")


@app.command("performance")
def cmd_performance() -> None:
    """Print paper-ledger performance, including week-by-week results."""
    from alpha_engine.config import get_parameters
    from alpha_engine.reporting.performance import compute_performance

    capital = get_parameters().risk.paper_capital_usd
    init_db()
    with get_session_factory()() as session:
        buys = compute_performance(session, capital, Side.LONG)
        shorts = compute_performance(session, capital, Side.SHORT)

    _print_performance("Paper ledger", buys)
    if shorts.n_closed or shorts.n_open or shorts.n_pending:
        _print_performance("Shorts (paper test only)", shorts)


def _print_performance(title: str, perf: LedgerPerformance) -> None:
    """Print one book's results."""
    typer.echo(f"\n{title} — {perf.n_closed} closed, {perf.n_open} open")
    typer.echo("-" * 52)
    if perf.n_closed == 0:
        typer.echo("No closed trades yet.")
        return
    pf = "inf" if perf.profit_factor == float("inf") else f"{perf.profit_factor:.2f}"
    for label, value in [
        ("Total PnL", f"${perf.total_pnl_usd:,.2f} ({perf.return_pct:+.2f}%)"),
        ("Win rate", f"{perf.win_rate:.0%}"),
        ("Profit factor", pf),
        ("Expectancy", f"${perf.expectancy_usd:,.2f} ({perf.expectancy_r:+.2f}R)"),
        ("Avg winner/loser", f"${perf.avg_winner_usd:,.2f} / ${perf.avg_loser_usd:,.2f}"),
        ("Max drawdown", f"{perf.max_drawdown_pct:.1f}%"),
        ("Avg bars held", f"{perf.avg_bars_held:.1f}"),
    ]:
        typer.echo(f"{label:<20} {value}")

    if perf.weekly:
        typer.echo("\nweek        closed  pnl        cumulative")
        for w in perf.weekly:
            typer.echo(
                f"{w.week:<11} {w.n_closed:>6}  ${w.pnl_usd:>8,.2f}  ${w.cumulative_pnl_usd:>10,.2f}"
            )
    if not perf.sample_is_meaningful:
        typer.echo(
            f"\nNote: {perf.n_closed} trades is too small a sample to judge the "
            f"strategy. Treat these as a record, not evidence."
        )


@app.command("validate")
def cmd_validate(
    horizons: str = typer.Option("5,20,60", help="Forward-return horizons, in bars"),
    walk_forward: bool = typer.Option(
        True, "--walk-forward/--no-walk-forward",
        help="Also simulate trades out-of-sample fold by fold",
    ),
) -> None:
    """Test whether the composite score actually predicts returns.

    This is the question the platform exists to answer. It ignores no
    costs and hides no folds: the information coefficient measures raw
    predictive content, the bucket ladder shows whether the ranking is
    monotone, and the walk-forward simulation applies the live entry
    rules with fees and slippage on data the model never saw.
    """
    from alpha_engine.backtesting.walkforward import walkforward_windows
    from alpha_engine.config import get_parameters
    from alpha_engine.research.gate_analysis import analyse_gate
    from alpha_engine.research.panel import build_score_panel
    from alpha_engine.research.portfolio_backtest import run_composite_backtest
    from alpha_engine.research.regime_analysis import analyse
    from alpha_engine.research.regime_candidates import evaluate_candidates
    from alpha_engine.research.short_study import format_short_table, run_short_study
    from alpha_engine.research.structure_study import (
        format_structure_table,
        run_structure_study,
    )
    from alpha_engine.research.validation import validate
    from alpha_engine.research.weighting_study import run_weighting_study

    params = get_parameters()
    init_db()
    with get_session_factory()() as session:
        typer.echo("Building point-in-time score panel (this takes a minute)...")
        panel = build_score_panel(session, params)
        horizon_list = tuple(int(h) for h in horizons.split(","))
        report = validate(panel, horizons=horizon_list, timeframe=params.scoring.timeframe)

        typer.echo(f"\n{'=' * 62}")
        typer.echo("COMPOSITE MODEL VALIDATION")
        typer.echo("=" * 62)
        typer.echo(f"period      {report.start} -> {report.end}")
        typer.echo(f"dates       {report.n_dates} scored")
        typer.echo(f"assets      {report.n_assets} (median breadth {report.median_breadth:.0f})")
        typer.echo(f"regimes     {report.regime_distribution}")

        typer.echo(f"\n{'-' * 62}\nINFORMATION COEFFICIENT (score vs forward return)")
        typer.echo(f"{'horizon':>8} {'dates':>7} {'mean IC':>9} {'t-stat':>8} "
                   f"{'hit rate':>9}  verdict")
        for r in report.ic:
            typer.echo(
                f"{r.horizon:>8} {r.n_dates:>7} {r.mean_ic:>9.4f} {r.t_stat:>8.2f} "
                f"{r.hit_rate:>8.0%}  {r.verdict}"
            )

        typer.echo(f"\n{'-' * 62}\nBUCKET LADDER (mean forward return by score quintile)")
        for b in report.buckets:
            ladder = "  ".join(
                f"{k} {v:+.2%}" for k, v in b.mean_forward_return.items()
            )
            flag = "monotone" if b.monotone else "NOT monotone"
            typer.echo(f"h={b.horizon:<3} {ladder}   [{flag}, "
                       f"top-bottom {b.top_minus_bottom:+.2%}]")

        typer.echo(f"\n{'-' * 62}\nPER-FACTOR IC (which factors carry the signal)")
        for name, ic in sorted(report.factor_ic.items(), key=lambda kv: -abs(kv[1])):
            typer.echo(f"  {name:<12} {ic:+.4f}")

        typer.echo(f"\n{'-' * 62}\nFACTOR CORRELATION (are they independent?)")
        names = list(report.factor_correlation)
        typer.echo("             " + "".join(f"{n[:6]:>8}" for n in names))
        for a in names:
            row = "".join(f"{report.factor_correlation[a][b]:>8.2f}" for b in names)
            typer.echo(f"  {a:<11}{row}")
        worst = max(
            ((a, b, report.factor_correlation[a][b])
             for a in names for b in names if a < b),
            key=lambda x: abs(x[2]), default=None,
        )
        if worst:
            typer.echo(f"  highest pair: {worst[0]} / {worst[1]} = {worst[2]:.2f}")

        typer.echo(f"\n{'-' * 62}\nREGIME-CONDITIONAL DIAGNOSIS")
        typer.echo("Does a factor survive once each asset's beta is removed?\n")
        diag = analyse(panel, horizon=horizon_list[len(horizon_list) // 2])
        typer.echo(
            f"mean forward return by regime (h={diag.horizon}): "
            + "  ".join(
                f"{k} {v:+.2%}" for k, v in diag.mean_forward_return_by_regime.items()
            )
        )
        typer.echo(
            f"\n{'factor':<12} {'IC':>8} {'bull':>8} {'neutral':>8} {'bear':>8} "
            f"{'residual':>9}  diagnosis"
        )
        for verdict in [diag.composite, *diag.factors]:
            r = verdict.ic_by_regime
            cells = " ".join(
                (f"{r[k]:>8.3f}" if k in r else f"{'-':>8}")
                for k in ("bull", "neutral", "bear")
            )
            typer.echo(
                f"{verdict.factor:<12} {verdict.ic_overall:>8.3f} {cells} "
                f"{verdict.ic_residual:>9.3f}  {verdict.diagnosis}"
            )

        typer.echo(f"\n{'-' * 62}\nREGIME GATE — does it help, or does it cost?")
        gate = analyse_gate(panel, params, horizon=diag.horizon)
        typer.echo(
            f"\n{'regime':<10} {'dates':>7} {'mean fwd':>10} {'median':>10} {'% up':>7}"
        )
        for stat in gate.by_regime:
            typer.echo(
                f"{stat.regime:<10} {stat.n_dates:>7} "
                f"{stat.mean_forward_return:>+10.2%} "
                f"{stat.median_forward_return:>+10.2%} "
                f"{stat.share_positive:>7.0%}"
            )
        typer.echo(f"\n{'variant':<10} {'trades':>7} {'win':>6} {'exp R':>8} {'PF':>6}  what it does")
        for v in gate.variants:
            pf = "-" if v.profit_factor == 0.0 else f"{v.profit_factor:.2f}"
            typer.echo(
                f"{v.name:<10} {v.n_trades:>7} {v.win_rate:>5.0%} "
                f"{v.expectancy_r:>+8.2f} {pf:>6}  {v.description}"
            )
        if gate.note:
            typer.echo(f"\n  {gate.note}")

        if walk_forward:
            typer.echo(f"\n{'-' * 62}\nWALK-FORWARD TRADE SIMULATION (out-of-sample)")
            wf = params.walkforward
            n_dates = len(panel.composite)
            windows = walkforward_windows(n_dates, wf)
            if not windows:
                typer.echo(
                    f"  no folds: {n_dates} dates < {wf.train_bars + wf.test_bars} "
                    f"required (train {wf.train_bars} + test {wf.test_bars})"
                )
            for i, w in enumerate(windows, 1):
                test_start = panel.composite.index[w.train_end]
                test_end = panel.composite.index[w.test_end - 1]
                res = run_composite_backtest(panel, params, test_start, test_end)
                pf = "inf" if res.profit_factor == float("inf") else f"{res.profit_factor:.2f}"
                line = (
                    f"  fold {i}: {test_start.date()!s} -> {test_end.date()!s}  "
                    f"trades {res.n_trades:>3}"
                )
                if res.n_trades == 0:
                    # An empty fold is a finding, not a blank. Report which
                    # regimes ruled the window so the reason is visible.
                    mix = ", ".join(
                        f"{k} {v}"
                        for k, v in panel.regime.loc[test_start:test_end]
                        .value_counts().items()
                    )
                    typer.echo(f"{line}   (no entries — regimes: {mix})")
                    continue
                by_regime = ", ".join(
                    f"{k} {v['n_trades']:.0f}@{v['mean_r']:+.2f}R"
                    for k, v in res.by_regime.items()
                )
                typer.echo(
                    f"{line}  win {res.win_rate:>4.0%}  PF {pf:>5}  "
                    f"exp {res.expectancy_r:+.2f}R  [{by_regime}]"
                )

        typer.echo(f"\n{'-' * 62}\nREGIME SIGNAL CANDIDATES")
        typer.echo("Do the periods a signal calls BULL actually precede better returns?\n")
        regimes = evaluate_candidates(panel, params.regime.symbol, diag.horizon)
        typer.echo(
            f"{'signal':<14} {'bull n':>7} {'bear n':>7} {'fwd bull':>10} "
            f"{'fwd bear':>10} {'separation':>11}  verdict"
        )
        for c in sorted(regimes.candidates, key=lambda x: -x.separation):
            typer.echo(
                f"{c.name:<14} {c.n_bull:>7} {c.n_bear:>7} "
                f"{c.mean_fwd_bull:>+10.2%} {c.mean_fwd_bear:>+10.2%} "
                f"{c.separation:>+11.2%}  {c.verdict}"
            )
        typer.echo(f"\n  VERDICT: {regimes.verdict}")

        typer.echo(f"\n{'-' * 62}\nOUT-OF-SAMPLE WEIGHTING COMPARISON")
        typer.echo("Fixed hypotheses, evaluated only on unseen folds.")
        typer.echo("Regime gate DISABLED here so the weighting is the only variable.")
        typer.echo("Controls: random_* (churns), persist_random_* (turnover-MATCHED,")
        typer.echo("the fair comparison), stale_* (real scores, deliberately late).")
        typer.echo("The rho column is score persistence — it drives trade count.\n")
        study = run_weighting_study(panel, params, horizon=diag.horizon)
        if not study.n_folds:
            typer.echo(f"  {study.verdict}")
        else:
            typer.echo(
                f"folds: {study.n_folds}  (train {study.train_bars} / "
                f"test {study.test_bars} bars each)"
            )
            typer.echo(
                f"\n{'weighting':<17} {'trades':>7} {'win':>6} {'exp R':>8} "
                f"{'total R':>9} {'OOS IC':>8} {'rho':>6} {'+folds':>8}  what it is"
            )
            for r in sorted(study.results, key=lambda x: -x.expectancy_r):
                typer.echo(
                    f"{r.name:<17} {r.n_trades:>7} {r.win_rate:>5.0%} "
                    f"{r.expectancy_r:>+8.2f} {r.total_r:>+9.1f} "
                    f"{r.ic_out_of_sample:>+8.3f} {r.autocorrelation:>6.2f} "
                    f"{r.folds_positive:>4}/{len(r.folds):<3}  {r.description}"
                )
            typer.echo(f"\n  VERDICT: {study.verdict}")

        # ---- trade structure ------------------------------------------
        typer.echo(f"\n{'-' * 62}")
        typer.echo("TRADE STRUCTURE SWEEP (out-of-sample)")
        typer.echo("Same entries throughout — only the shape of the trade varies.")
        typer.echo("Judge the GRID, not the winner: with ~200 trades per cell a")
        typer.echo("best cell appears by chance. Robustness is the evidence.")
        typer.echo("b/e = win rate this geometry needs to break even.\n")
        structure = run_structure_study(panel, params)
        if not structure.n_folds:
            typer.echo(f"  {structure.verdict}")
        else:
            typer.echo(
                f"folds: {structure.n_folds}  (train {structure.train_bars} / "
                f"test {structure.test_bars} bars each)\n"
            )
            for line in format_structure_table(structure):
                typer.echo(line)
            typer.echo(f"\n  VERDICT: {structure.verdict}")

        # ---- short selling --------------------------------------------
        typer.echo(f"\n{'-' * 62}")
        typer.echo("SHORT SELLING — does it earn anything?")
        typer.echo("The buy rule turned over, across the whole history, after fees,")
        typer.echo("slippage and funding. Compare it with its controls, never")
        typer.echo("with zero: in a falling market almost any short makes money.\n")
        short_study = run_short_study(panel, params)
        for line in format_short_table(short_study):
            typer.echo(line)
        typer.echo(f"\n  VERDICT: {short_study.verdict}")

        typer.echo(f"\n{'=' * 62}")
        typer.echo("Read conservatively. Overlapping forward windows inflate")
        typer.echo("t-statistics, and survivorship is reduced but not removed.")
        typer.echo("A single flattering number is not evidence of an edge.")


@app.command("status")
def cmd_status(limit: int = typer.Option(5, help="Number of runs to show")) -> None:
    """Show the most recent ingestion runs."""
    init_db()
    with get_session_factory()() as session:
        runs = session.scalars(
            select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(limit)
        ).all()
    if not runs:
        typer.echo("No ingestion runs yet.")
        return
    for r in runs:
        typer.echo(
            f"[{r.started_at:%Y-%m-%d %H:%M}] {r.status:8s} "
            f"assets={r.assets_processed} bars={r.bars_written} issues={r.quality_issues}"
        )


if __name__ == "__main__":
    app()


@app.command("trades")
def cmd_trades(
    audit: bool = typer.Option(
        True, "--audit/--no-audit", help="Recompute every figure independently"
    ),
    limit: int = typer.Option(50, help="Most recent trades to show"),
) -> None:
    """List every paper trade and re-derive its P&L from stored prices.

    The ledger reports its own numbers. This command does not trust them:
    it recomputes P&L, R-multiple, win rate and totals from the recorded
    entry, exit, quantity and fees, then reports any disagreement. A
    ledger that cannot survive being recalculated should not be believed.
    """
    from alpha_engine.database.models import Asset, PaperTrade
    from alpha_engine.signals.paper import PaperTrader

    init_db()
    with get_session_factory()() as session:
        trades = list(
            session.scalars(select(PaperTrade).order_by(PaperTrade.opened_at))
        )
        symbols = {a.id: a.symbol for a in session.scalars(select(Asset))}

        if not trades:
            typer.echo("No paper trades recorded yet.")
            return

        closed = [t for t in trades if t.status == "closed"]
        typer.echo(f"\n{'=' * 100}")
        typer.echo(f"PAPER LEDGER — {len(trades)} trades on record")
        typer.echo(f"{'=' * 100}")

        header = (
            f"{'symbol':<8} {'side':<6} {'status':<8} {'opened':<11} {'closed':<11} "
            f"{'entry':>11} {'exit':>11} {'stop':>11} {'qty':>10} "
            f"{'fees':>7} {'P&L':>9} {'R':>6} {'bars':>5} {'why':<8}"
        )
        typer.echo(f"\n{header}")
        typer.echo("-" * len(header))
        for t in trades[-limit:]:
            sym = symbols.get(t.asset_id, "?")
            risk = risk_per_unit(Side(t.side), t.entry_price, t.stop_price) * (t.quantity or 0.0)
            r = (t.pnl_usd or 0.0) / risk if risk > 0 else 0.0
            typer.echo(
                f"{sym:<8} {t.side:<6} {t.status:<8} "
                f"{t.opened_at:%Y-%m-%d}  "
                f"{(t.closed_at.strftime('%Y-%m-%d') if t.closed_at else '—'):<11} "
                f"{format_price(t.entry_price):>11} "
                f"{format_price(t.exit_price or 0.0):>11} "
                f"{format_price(t.stop_price):>11} {t.quantity or 0:>10,.4f} "
                f"{t.fees_usd or 0:>7,.2f} {t.pnl_usd or 0:>+9,.2f} "
                f"{r:>+6.2f} {t.bars_held:>5} {(t.exit_reason or ''):<8}"
            )

        if not audit:
            return

        # ---- independent recomputation --------------------------------
        typer.echo(f"\n{'-' * 100}")
        typer.echo("AUDIT — every figure recomputed from stored prices")
        typer.echo(f"{'-' * 100}")

        # Each book is checked on its own: an error in one must not be able
        # to cancel out an error in the other.
        for side, title in ((Side.LONG, "BUYS"), (Side.SHORT, "SHORTS (paper test only)")):
            book = [t for t in closed if t.side == side.value]
            if book or side is Side.LONG:
                typer.echo(f"\n  {title}")
                _audit_book(side, book, PaperTrader().ledger_stats(session, side), symbols)


def _audit_book(
    side: Side, closed: list[PaperTrade], stats: dict[str, float], symbols: dict[int, str]
) -> None:
    """Recompute one book from entry, exit, quantity and costs, and compare."""
    problems: list[str] = []
    recomputed_total = 0.0
    wins = 0
    # A buy earns exit minus entry. A short earns entry minus exit.
    first, second = ("exit", "entry") if side is Side.LONG else ("entry", "exit")
    losing_side, winning_side = ("below", "above") if side is Side.LONG else ("above", "below")
    for t in closed:
        sym = symbols.get(t.asset_id, "?")
        qty = t.quantity or 0.0
        fees = t.fees_usd or 0.0
        exit_px = t.exit_price or 0.0
        expected = gross_pnl(side, t.entry_price, exit_px, qty) - fees
        stored = t.pnl_usd or 0.0
        recomputed_total += expected
        if expected > 0:
            wins += 1
        if abs(expected - stored) > 0.01:
            price = {"entry": format_price(t.entry_price), "exit": format_price(exit_px)}
            problems.append(
                f"  {sym}: stored P&L ${stored:,.2f} but "
                f"({first} {price[first]} - {second} {price[second]}) x "
                f"{qty:,.4f} - fees ${fees:,.2f} = ${expected:,.2f}"
            )
        if fees <= 0:
            problems.append(
                f"  {sym}: zero costs recorded — this trade predates the "
                f"fee fix, so its P&L is GROSS and overstated"
            )
        moved = gross_pnl(side, t.entry_price, exit_px, 1.0)
        if t.exit_reason == "target" and moved < 0:
            problems.append(f"  {sym}: exited at 'target' {losing_side} entry price")
        if t.exit_reason == "stop" and moved > 0:
            problems.append(f"  {sym}: exited at 'stop' {winning_side} entry price")

    n = len(closed)
    recomputed_win_rate = (wins / n) if n else 0.0
    typer.echo(
        f"  closed trades      ledger {stats['closed']:.0f}   "
        f"recomputed {n}"
    )
    typer.echo(
        f"  win rate           ledger {stats['win_rate']:.1%}   "
        f"recomputed {recomputed_win_rate:.1%}"
    )
    typer.echo(
        f"  realized P&L       ledger ${stats['total_pnl_usd']:,.2f}   "
        f"recomputed ${recomputed_total:,.2f}"
    )
    typer.echo(
        f"  costs charged      ledger ${stats['total_fees_usd']:,.2f}   "
        f"recomputed ${sum(t.fees_usd or 0 for t in closed):,.2f}"
    )
    typer.echo(
        f"  unrealized (open)  ${stats.get('unrealized_pnl_usd', 0):,.2f} "
        f"on {stats.get('marked_positions', 0):.0f} marked"
    )

    drift = abs(recomputed_total - stats["total_pnl_usd"])
    if drift > 0.01:
        problems.append(
            f"  TOTAL MISMATCH: ledger and recomputation differ by ${drift:,.2f}"
        )

    typer.echo("")
    if problems:
        typer.echo("  FINDINGS:")
        for line in dict.fromkeys(problems):     # de-duplicated, ordered
            typer.echo(line)
    else:
        typer.echo("  No discrepancies. Every stored figure reproduces exactly.")

    if n < 20:
        typer.echo(
            f"\n  NOTE: {n} closed trades. Below ~20 these statistics are "
            f"anecdotes, and a 100% win rate is what a small sample looks "
            f"like, not what an edge looks like."
        )


@app.command("journal")
def cmd_journal(
    limit: int = typer.Option(40, help="Most recent signals to show"),
    only: str = typer.Option(
        "all", help="all | taken | declined — filter the journal"
    ),
) -> None:
    """Every signal the model produced, taken or declined, with reasons.

    The ledger only ever showed the trades that got through. This shows
    the decisions: what qualified, what it would have looked like, and
    for anything refused, which gate refused it. Declined signals are the
    more informative half — they are the record of the risk controls
    doing their job, and nothing else preserves it.
    """
    from alpha_engine.database.models import Asset, PaperTrade, SignalLog

    init_db()
    with get_session_factory()() as session:
        rows = list(session.scalars(select(SignalLog).order_by(SignalLog.ts.desc())))
        if only == "taken":
            rows = [r for r in rows if r.taken]
        elif only == "declined":
            rows = [r for r in rows if not r.taken]

        if not rows:
            typer.echo(
                "\nNo journalled signals yet.\n\n"
                "The journal starts from the first cycle after this feature\n"
                "was deployed. Earlier declined signals were never recorded\n"
                "anywhere and cannot be recovered — the trades that WERE\n"
                "opened are all in `alpha trades --audit`."
            )
            return

        # Outcome for anything that became a position.
        symbols = {a.id: a.symbol for a in session.scalars(select(Asset))}
        outcomes: dict[str, list[PaperTrade]] = {}
        for t in session.scalars(select(PaperTrade)):
            outcomes.setdefault(symbols.get(t.asset_id, "?"), []).append(t)

        taken = sum(1 for r in rows if r.taken)
        typer.echo(f"\n{'=' * 78}")
        typer.echo(
            f"SIGNAL JOURNAL — {len(rows)} signals, {taken} taken, "
            f"{len(rows) - taken} declined"
        )
        typer.echo(f"{'=' * 78}")

        for r in rows[:limit]:
            verdict = "TAKEN" if r.taken else "NOT TAKEN"
            typer.echo(f"\n{'-' * 78}")
            side = Side(r.side)
            label = f"{r.symbol} SHORT (paper test)" if side is Side.SHORT else r.symbol
            typer.echo(f"{r.ts:%Y-%m-%d %H:%M} UTC  {label}  —  {verdict}")
            typer.echo(f"{'-' * 78}")
            risk = risk_per_unit(side, r.entry_price, r.stop_price)
            where = "below" if side is Side.LONG else "above"
            typer.echo(f"  entry    {format_price(r.entry_price):>14}")
            typer.echo(
                f"  stop     {format_price(r.stop_price):>14}   "
                f"(risk {format_price(risk)}/unit, "
                f"{(risk / r.entry_price * 100) if r.entry_price else 0:.1f}% {where} entry)"
            )
            typer.echo(
                f"  target   {format_price(r.target_price):>14}   (R:R {r.risk_reward:.1f})"
            )
            typer.echo(
                f"  size     {'$' + format(r.position_size_usd, ',.0f'):>14}   "
                f"({r.position_fraction:.0%} of capital, "
                f"risking ${risk / r.entry_price * r.position_size_usd if r.entry_price else 0:,.0f})"
            )
            typer.echo(f"  hold     {r.expected_holding_bars:>14} bars")
            typer.echo(
                f"  score    {r.composite_score:>14.0f}   "
                f"(confidence {r.confidence:.0%}, regime {r.regime})"
            )
            typer.echo("  why:")
            for line in (r.reasoning or "").split("\n"):
                if line.strip():
                    typer.echo(f"    - {line}")

            if r.taken:
                match = [
                    t for t in outcomes.get(r.symbol, [])
                    if t.side == r.side
                    and abs((_as_utc(t.opened_at) - _as_utc(r.ts)).total_seconds()) < 3600
                ]
                if match:
                    t = match[0]
                    if t.status == "closed":
                        typer.echo(
                            f"  OUTCOME: {t.exit_reason} at {format_price(t.exit_price)} "
                            f"after {t.bars_held} bars — "
                            f"P&L ${t.pnl_usd or 0:+,.2f} (fees ${t.fees_usd or 0:,.2f})"
                        )
                    elif t.status == "open":
                        typer.echo(
                            f"  OUTCOME: still open, filled at {format_price(t.entry_price)} "
                            f"({t.bars_held} bars held)"
                        )
                    else:
                        typer.echo(f"  OUTCOME: {t.status}")
                else:
                    typer.echo("  OUTCOME: pending fill")
            else:
                typer.echo(f"  DECLINED BY RISK CONTROL: {r.decline_reason}")
                typer.echo("  No position was opened. The levels above are hypothetical.")

        if len(rows) > limit:
            typer.echo(f"\n  ... {len(rows) - limit} older signals not shown "
                       f"(raise --limit)")

        # Which gate is doing the work?
        declined = [r for r in rows if not r.taken]
        if declined:
            tally: dict[str, int] = {}
            for r in declined:
                key = r.decline_reason.split("(")[0].split("—")[0].strip()[:52]
                tally[key] = tally.get(key, 0) + 1
            typer.echo(f"\n{'-' * 78}")
            typer.echo("WHY SIGNALS WERE DECLINED")
            typer.echo(f"{'-' * 78}")
            for reason, n in sorted(tally.items(), key=lambda kv: -kv[1]):
                typer.echo(f"  {n:>4}x  {reason}")


def _as_utc(dt):
    """SQLite drops tzinfo; restore UTC so comparisons are safe."""
    from datetime import timezone as _tz

    return dt if dt.tzinfo else dt.replace(tzinfo=_tz.utc)


@app.command("binance")
def cmd_binance() -> None:
    """Check that Binance can be read from here, and show what it says.

    Exit code 1 when either market cannot be read.
    """
    from alpha_engine.config import get_parameters
    from alpha_engine.market_data.binance import BinanceReader
    from alpha_engine.signals.paper import PaperTrader

    params = get_parameters()
    typer.echo("Reading Binance's public prices (no login, no key)...")
    market = BinanceReader(params).read()
    for name, found, problem in (
        ("spot", market.spot, market.spot_problem),
        ("futures", market.futures, market.futures_problem),
    ):
        typer.echo(
            f"  {name:<8} FAILED: {problem}" if found is None
            else f"  {name:<8} OK, {len(found)} coins"
        )

    init_db()
    with get_session_factory()() as session:
        shorts = [t.symbol for t in PaperTrader(params).open_trades(session, Side.SHORT)]
    if market.futures is not None:
        typer.echo(f"\n{'coin':<8}{'futures price':>16}  {'contract':<16}"
                   f"{'funding a day':>13}{'smallest order':>17}")
        # The market itself, and every coin the model is short on right now.
        for coin in dict.fromkeys([params.regime.symbol, "ETH", *shorts]):
            c = market.futures.get(coin)
            typer.echo(
                f"{coin:<8}no futures contract on Binance" if c is None
                else f"{coin:<8}{format_price(c.price):>16}  {c.symbol:<16}"
                     f"{c.funding_rate * 24 / c.funding_hours:>+13.3%}"
                     f"{f'${c.min_order_usd:,.2f}':>17}"
            )
        typer.echo("\nFunding above zero is paid by buyers to short sellers.")
    if market.spot is None or market.futures is None:
        typer.echo("\nThe model keeps working. Its messages will say which prices are missing.")
        raise typer.Exit(code=1)


# ---------------------------------------------------------------- running on your own machine


@app.command("restore-ledger")
def cmd_restore_ledger(
    path: Annotated[Path, typer.Argument(help="A trade record made by `alpha backup`")],
) -> None:
    """Load a saved trade record into an empty ledger.

    Safe to run twice: a ledger that already has trades is left alone.
    """
    from alpha_engine.signals.archive import LedgerNotEmptyError, restore_trades

    init_db()
    with get_session_factory()() as session:
        try:
            count = restore_trades(session, path)
        except LedgerNotEmptyError as exc:
            typer.echo(f"nothing restored: {exc}")
            return
        except (OSError, ValueError) as exc:
            typer.echo(f"could not restore {path.name}: {exc}", err=True)
            raise typer.Exit(code=1) from None
    typer.echo(f"restored {count} trades from {path.name}")


@app.command("backup")
def cmd_backup(
    directory: Annotated[Path, typer.Option("--dir", help="Folder to keep backups in")],
    keep: int = typer.Option(14, min=1, help="How many daily database copies to keep"),
    telegram: bool = typer.Option(
        False, "--telegram", help="Also send the trade record to Telegram"
    ),
) -> None:
    """Back up the database, and optionally send the trade record off-machine.

    The local copy protects against a damaged database. Only the Telegram
    copy protects against losing the machine itself.
    """
    from datetime import datetime, timezone

    from alpha_engine.config import get_settings
    from alpha_engine.notifications.telegram import TelegramNotifier
    from alpha_engine.signals.archive import backup_database, export_trades

    init_db()
    database_copy = backup_database(get_settings().database_url, directory, keep)
    today = datetime.now(timezone.utc).date().isoformat()
    record = directory / f"paper-trades-{today}.csv"
    with get_session_factory()() as session:
        count = export_trades(session, record)
    for old in sorted(directory.glob("paper-trades-*.csv"))[:-keep]:
        old.unlink()
    typer.echo(f"backed up {database_copy.name} and {count} trades")

    if telegram:
        sent = TelegramNotifier().send_document(
            record, caption=f"Backup of all {count} paper trades. Keep this message."
        )
        typer.echo("trade record sent to Telegram" if sent else "trade record NOT sent")
        if not sent:
            raise typer.Exit(code=1)


@app.command("notify")
def cmd_notify(text: str = typer.Argument(..., help="Message to send")) -> None:
    """Send one plain message to Telegram. Exit code 1 if it did not arrive."""
    from alpha_engine.notifications.telegram import TelegramNotifier

    if not TelegramNotifier().send(text):
        typer.echo("message NOT sent", err=True)
        raise typer.Exit(code=1)
    typer.echo("message sent")


@app.command("send-file")
def cmd_send_file(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    caption: str = typer.Option("", help="Text shown under the file"),
) -> None:
    """Send one file to Telegram. Exit code 1 if it did not arrive."""
    from alpha_engine.notifications.telegram import TelegramNotifier

    if not TelegramNotifier().send_document(path, caption=caption, silent=False):
        typer.echo("file NOT sent", err=True)
        raise typer.Exit(code=1)
    typer.echo("file sent")


@app.command("telegram-chats")
def cmd_telegram_chats() -> None:
    """List chats that recently messaged the bot, one `id<TAB>name` per line."""
    import httpx

    from alpha_engine.notifications.telegram import TelegramNotifier

    try:
        chats = TelegramNotifier().find_chats()
    except httpx.HTTPError as exc:
        typer.echo(f"Telegram refused: {exc}", err=True)
        raise typer.Exit(code=1) from None
    for chat_id, name in chats:
        typer.echo(f"{chat_id}\t{name}")
