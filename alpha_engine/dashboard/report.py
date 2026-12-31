"""Self-contained HTML research report.

One file, no external assets, safe to email or open offline. Sections
are ordered by what a portfolio manager reads first: what changed, what
the system wants to do, how it has actually performed, and only then the
full ranking and the audit trail of what was excluded and why.
"""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape

from sqlalchemy.orm import Session

from alpha_engine.core.display import format_price
from alpha_engine.core.side import Side
from alpha_engine.reporting.performance import LedgerPerformance, compute_performance
from alpha_engine.scoring.schemas import ScanResult
from alpha_engine.signals.schemas import TradeSignal

_STYLE = """
body{font-family:system-ui,-apple-system,sans-serif;margin:0 auto;padding:1.5rem;
max-width:1000px;color:#1c1c1c;background:#fff;line-height:1.5}
h1{font-size:1.5rem;margin:0 0 .25rem} h2{font-size:1.15rem;margin:2rem 0 .5rem;
border-bottom:2px solid #eee;padding-bottom:.3rem} h3{font-size:1rem;margin:1.2rem 0 .4rem}
table{border-collapse:collapse;width:100%;font-size:.85rem;margin:.5rem 0}
th,td{border:1px solid #e0e0e0;padding:.35rem .5rem;text-align:right}
th{background:#f7f7f7;font-weight:600} td:first-child,th:first-child{text-align:left}
.bull{color:#0a7d38;font-weight:600}.bear{color:#b3261e;font-weight:600}
.neutral{color:#8a6d00;font-weight:600}
.pos{color:#0a7d38}.neg{color:#b3261e}.muted{color:#777}
.kpi{display:inline-block;border:1px solid #e0e0e0;border-radius:6px;padding:.5rem .8rem;
margin:.25rem .4rem .25rem 0;min-width:110px}
.kpi .v{font-size:1.15rem;font-weight:600;display:block}
.kpi .l{font-size:.72rem;color:#777;text-transform:uppercase;letter-spacing:.03em}
.card{border:1px solid #e0e0e0;border-left:4px solid #0a7d38;border-radius:0;
padding:.6rem .8rem;margin:.5rem 0;background:#fafafa}
.card.watch{border-left-color:#8a6d00}
.card.short{border-left-color:#b3261e}
.note{background:#fff8e1;border:1px solid #ffe082;padding:.6rem .8rem;
border-radius:6px;margin:.8rem 0;font-size:.87rem}
footer{margin-top:2.5rem;padding-top:1rem;border-top:1px solid #eee;
font-size:.78rem;color:#777}
"""


#: The report is written from stored prices. Telegram has the live ones.
_NOT_LIVE = (
    '<p class="muted">Prices on these cards are from the last daily close, not '
    "live. The Telegram message has the price at the moment it was sent.</p>"
)


def _kpi(label: str, value: str, cls: str = "") -> str:
    return f'<div class="kpi"><span class="v {cls}">{value}</span><span class="l">{label}</span></div>'


def _signal_card(s: TradeSignal) -> str:
    if s.side is Side.SHORT:
        cls, title = "card short", f"{escape(s.symbol)} — SHORT, paper test only"
    elif s.actionable:
        cls, title = "card", f"{escape(s.symbol)} — LONG (confidence {s.confidence:.0%})"
    else:
        cls, title = "card watch", f"{escape(s.symbol)} — WATCHLIST, not actionable"
    reasons = "".join(f"<li>{escape(r)}</li>" for r in s.reasoning)
    return f"""<div class="{cls}"><strong>{title}</strong>
<table><tr><th>entry</th><th>stop</th><th>target</th><th>R:R</th><th>size</th><th>hold</th></tr>
<tr><td>{format_price(s.entry_price)}</td><td>{format_price(s.stop_price)}</td><td>{format_price(s.target_price)}</td>
<td>{s.risk_reward:.1f}</td><td>${s.position_size_usd:,.0f}</td>
<td>~{s.expected_holding_bars} bars</td></tr></table>
<ul style="margin:.4rem 0 0;font-size:.85rem">{reasons}</ul></div>"""


def _performance_section(perf: LedgerPerformance) -> str:
    if perf.n_closed == 0 and perf.n_open == 0 and perf.n_pending == 0:
        return (
            '<p class="muted">No paper trades yet. The ledger begins recording '
            "as soon as the regime permits signals.</p>"
        )

    pnl_cls = "pos" if perf.total_pnl_usd >= 0 else "neg"
    pf = "∞" if perf.profit_factor == float("inf") else f"{perf.profit_factor:.2f}"
    kpis = "".join([
        _kpi("closed trades", f"{perf.n_closed}"),
        _kpi("open", f"{perf.n_open}"),
        _kpi("pending fill", f"{perf.n_pending}"),
        _kpi("costs paid", f"${perf.total_fees_usd:,.2f}"),
        _kpi("total pnl", f"${perf.total_pnl_usd:,.2f}", pnl_cls),
        _kpi("return", f"{perf.return_pct:+.2f}%", pnl_cls),
        _kpi("win rate", f"{perf.win_rate:.0%}"),
        _kpi("profit factor", pf),
        _kpi("expectancy", f"{perf.expectancy_r:+.2f}R"),
        _kpi("max drawdown", f"{perf.max_drawdown_pct:.1f}%"),
    ])

    caveat = ""
    if not perf.sample_is_meaningful:
        caveat = (
            f'<div class="note"><strong>Sample too small to conclude anything.</strong> '
            f"{perf.n_closed} closed trade(s). A swing strategy needs roughly 20+ "
            f"closed trades before win rate and expectancy carry information, and "
            f"considerably more before they are stable. Treat everything above as "
            f"a record of what happened, not evidence that the approach works or fails."
            f"</div>"
        )

    weekly = ""
    if perf.weekly:
        rows = "".join(
            f"<tr><td>{escape(w.week)}</td><td>{w.n_closed}</td><td>{w.wins}</td>"
            f"<td>{w.losses}</td>"
            f'<td class="{"pos" if w.pnl_usd >= 0 else "neg"}">${w.pnl_usd:,.2f}</td>'
            f'<td class="{"pos" if w.cumulative_pnl_usd >= 0 else "neg"}">'
            f"${w.cumulative_pnl_usd:,.2f}</td></tr>"
            for w in perf.weekly
        )
        weekly = f"""<h3>Week by week</h3><table>
<tr><th>week</th><th>closed</th><th>wins</th><th>losses</th><th>pnl</th><th>cumulative</th></tr>
{rows}</table>"""

    exits = ""
    if perf.exit_reason_counts:
        cells = "".join(
            f"<tr><td>{escape(k)}</td><td>{v}</td></tr>"
            for k, v in sorted(perf.exit_reason_counts.items())
        )
        exits = f"""<h3>How trades ended</h3><table>
<tr><th>exit reason</th><th>count</th></tr>{cells}</table>"""

    open_tbl = ""
    if perf.open_trades:
        rows = "".join(
            f"<tr><td>{escape(t.symbol)}</td><td>{format_price(t.entry_price)}</td>"
            f"<td>{format_price(t.stop_price)}</td><td>{format_price(t.target_price)}</td>"
            f"<td>{t.bars_held}</td><td>{escape(t.regime_at_entry)}</td>"
            f"<td>{t.composite_at_entry:.0f}</td></tr>"
            for t in perf.open_trades
        )
        open_tbl = f"""<h3>Open positions</h3><table>
<tr><th>symbol</th><th>entry</th><th>stop</th><th>target</th><th>bars held</th>
<th>regime@entry</th><th>score@entry</th></tr>{rows}</table>"""

    closed_tbl = ""
    if perf.closed_trades:
        recent = perf.closed_trades[-25:][::-1]
        rows = "".join(
            f"<tr><td>{escape(t.symbol)}</td><td>{t.closed_at:%Y-%m-%d}</td>"
            f"<td>{escape(t.exit_reason)}</td>"
            f'<td class="{"pos" if t.pnl_usd >= 0 else "neg"}">${t.pnl_usd:,.2f}</td>'
            f'<td class="{"pos" if t.r_multiple >= 0 else "neg"}">{t.r_multiple:+.2f}R</td>'
            f"<td>{t.bars_held}</td><td>{t.composite_at_entry:.0f}</td></tr>"
            for t in recent
        )
        closed_tbl = f"""<h3>Recent closed trades</h3><table>
<tr><th>symbol</th><th>closed</th><th>exit</th><th>pnl</th><th>R</th>
<th>bars</th><th>score@entry</th></tr>{rows}</table>"""

    return kpis + caveat + weekly + exits + open_tbl + closed_tbl


def render_report(
    session: Session,
    scan: ScanResult,
    signals: list[TradeSignal] | None = None,
    watchlist: list[TradeSignal] | None = None,
    starting_capital: float = 10_000.0,
    top: int = 30,
    short_warning: str = "",
) -> str:
    """Render the full research report as a standalone HTML document."""
    all_signals = signals or []
    signals = [s for s in all_signals if s.side is Side.LONG]
    shorts = [s for s in all_signals if s.side is Side.SHORT]
    watchlist = watchlist or []
    perf = compute_performance(session, starting_capital)
    regime_cls = scan.regime.regime.value

    # --- signals / watchlist -------------------------------------------
    if signals:
        signal_html = _NOT_LIVE + "".join(_signal_card(s) for s in signals)
    else:
        signal_html = (
            f'<p class="muted">No actionable signals. The {regime_cls.upper()} '
            f"regime gate is blocking new long positions — by design, not by "
            f"failure.</p>"
        )
    watch_html = ""
    if watchlist:
        watch_html = (
            "<h2>Watchlist — blocked only by regime</h2>"
            '<p class="muted">These cleared every test except the regime gate. '
            "They are not trades and are not being paper-traded; they are tracked "
            "so the buy list is ready if conditions change, and so the gate can "
            "later be judged against what it declined.</p>"
            + "".join(_signal_card(w) for w in watchlist)
        )

    # --- the short-selling test -----------------------------------------
    short_perf = compute_performance(session, starting_capital, Side.SHORT)
    shorts_html = ""
    if shorts or short_perf.n_closed or short_perf.n_open or short_perf.n_pending:
        shorts_html = (
            "<h2>Short selling — paper test only</h2>"
            f'<div class="note">{escape(short_warning)}</div>'
            + (_NOT_LIVE if shorts else "")
            + "".join(_signal_card(s) for s in shorts)
            + _performance_section(short_perf)
        )

    # --- scoreboard -----------------------------------------------------
    factor_headers = "".join(
        f"<th>{escape(n)}</th>"
        for n in (scan.scores[0].factor_scores if scan.scores else {})
    )
    score_rows = "".join(
        f"<tr><td>{escape(s.symbol)}</td><td>{s.rank}</td><td>{s.composite:.1f}</td>"
        + "".join(f"<td>{v:.0f}</td>" for v in s.factor_scores.values())
        + "</tr>"
        for s in scan.scores[:top]
    )

    # --- exclusions (audit trail) ---------------------------------------
    skip_rows = "".join(
        f"<tr><td>{escape(sym)}</td><td style='text-align:left'>{escape(reason)}</td></tr>"
        for sym, reason in sorted(scan.skipped.items())
    )
    skipped_html = (
        f"<table><tr><th>symbol</th><th style='text-align:left'>why excluded</th></tr>"
        f"{skip_rows}</table>"
        if skip_rows
        else '<p class="muted">Nothing excluded this scan.</p>'
    )

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Alpha Engine — research report</title><style>{_STYLE}</style></head><body>

<h1>Alpha Engine — research report</h1>
<p class="muted">{generated} &nbsp;|&nbsp; timeframe {escape(scan.timeframe)}</p>

<h2>Market regime</h2>
<p class="{regime_cls}">{escape(scan.regime.description)}</p>
<p class="muted">Regime is derived from Bitcoin's daily structure: BULL requires
price above the 200-day average with the 50-day above it too; BEAR requires both
below. Most alts are high-beta expressions of Bitcoin, so this gates every signal.</p>

<h2>Signals</h2>
{signal_html}
{watch_html}

<h2>Paper-trading performance — buys</h2>
{_performance_section(perf)}
{shorts_html}

<h2>Scoreboard — top {top} of {len(scan.scores)} scored</h2>
<table><tr><th>symbol</th><th>rank</th><th>composite</th>{factor_headers}</tr>
{score_rows or '<tr><td colspan="8">no scored assets</td></tr>'}</table>
<p class="muted">Each factor is a 0-100 cross-sectional percentile: 87 means
stronger than 87% of the scored universe right now. Composite is the configured
weighted average. Volatility is inverted — calmer scores higher.</p>

<h2>Excluded this scan ({len(scan.skipped)})</h2>
{skipped_html}

<footer>Generated by Alpha Engine. Research output only — not financial advice,
and not a recommendation to buy or sell anything. Paper-trading results are
simulated; they exclude real-world slippage beyond modelled assumptions,
exchange outages, and the psychological difficulty of following a system.</footer>
</body></html>"""
