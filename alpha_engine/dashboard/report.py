"""Self-contained HTML research report.

Zero-cost dashboard: one HTML file with the current scoreboard, open
paper positions, and ledger performance. Generated locally or published
as a GitHub Actions artifact after every cloud cycle.
"""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape

from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_engine.database.models import Asset, PaperTrade
from alpha_engine.scoring.schemas import ScanResult
from alpha_engine.signals.paper import PaperTrader

_STYLE = """
body{font-family:system-ui,sans-serif;margin:2rem auto;max-width:1000px;color:#1c1c1c}
h1{font-size:1.4rem} h2{font-size:1.1rem;margin-top:2rem}
table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{border:1px solid #ddd;padding:.4rem .6rem;text-align:right}
th{background:#f5f5f5} td:first-child,th:first-child{text-align:left}
.bull{color:#0a7d38}.bear{color:#b3261e}.neutral{color:#8a6d00}
.pos{color:#0a7d38}.neg{color:#b3261e}
footer{margin-top:2rem;font-size:.8rem;color:#777}
"""


def render_report(session: Session, scan: ScanResult, top: int = 30) -> str:
    """Render the full report as an HTML string."""
    trader = PaperTrader()
    stats = trader.ledger_stats(session)
    open_trades = trader.open_positions(session)
    closed_trades = list(
        session.scalars(
            select(PaperTrade)
            .where(PaperTrade.status == "closed")
            .order_by(PaperTrade.closed_at.desc())
            .limit(20)
        )
    )
    symbol_of = {a.id: a.symbol for a in session.scalars(select(Asset))}
    regime_cls = scan.regime.regime.value

    rows = "".join(
        f"<tr><td>{escape(s.symbol)}</td><td>{s.rank}</td>"
        f"<td>{s.composite:.1f}</td>"
        + "".join(f"<td>{v:.0f}</td>" for v in s.factor_scores.values())
        + "</tr>"
        for s in scan.scores[:top]
    )
    factor_headers = "".join(
        f"<th>{escape(name)}</th>"
        for name in (scan.scores[0].factor_scores if scan.scores else {})
    )

    open_rows = "".join(
        f"<tr><td>{escape(symbol_of.get(t.asset_id, '?'))}</td>"
        f"<td>{t.entry_price:,.4f}</td><td>{t.stop_price:,.4f}</td>"
        f"<td>{t.target_price:,.4f}</td><td>${t.size_usd:,.0f}</td>"
        f"<td>{t.bars_held}</td><td>{escape(t.regime_at_entry)}</td></tr>"
        for t in open_trades
    )
    closed_rows = "".join(
        f"<tr><td>{escape(symbol_of.get(t.asset_id, '?'))}</td>"
        f"<td>{escape(t.exit_reason)}</td>"
        f"<td class='{'pos' if (t.pnl_usd or 0) > 0 else 'neg'}'>"
        f"${(t.pnl_usd or 0):,.2f}</td><td>{t.bars_held}</td></tr>"
        for t in closed_trades
    )

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Alpha Engine report</title>
<style>{_STYLE}</style></head><body>
<h1>Alpha Engine — research report</h1>
<p>Regime: <strong class="{regime_cls}">{escape(scan.regime.description)}</strong></p>

<h2>Scoreboard (top {top})</h2>
<table><tr><th>symbol</th><th>rank</th><th>composite</th>{factor_headers}</tr>
{rows or '<tr><td colspan="8">no scored assets</td></tr>'}</table>

<h2>Open paper positions ({len(open_trades)})</h2>
<table><tr><th>symbol</th><th>entry</th><th>stop</th><th>target</th>
<th>size</th><th>bars held</th><th>regime@entry</th></tr>
{open_rows or '<tr><td colspan="7">none</td></tr>'}</table>

<h2>Ledger — closed trades</h2>
<p>{stats['closed']:.0f} closed | win rate {stats['win_rate']:.0%} |
total PnL <span class="{'pos' if stats['total_pnl_usd'] >= 0 else 'neg'}">
${stats['total_pnl_usd']:,.2f}</span></p>
<table><tr><th>symbol</th><th>exit</th><th>pnl</th><th>bars held</th></tr>
{closed_rows or '<tr><td colspan="4">none yet</td></tr>'}</table>

<footer>Generated {generated}. Research output only — not financial advice.</footer>
</body></html>"""
