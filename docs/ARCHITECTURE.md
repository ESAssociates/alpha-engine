# Architecture

## Value chain

```
data → factors → scoring → backtest → signals → alerts
```

Everything downstream inherits the quality of the data layer, which is why
Phases 1–2 are the pipeline and its quality gate, and Phase 3 is the
backtester — built *before* any strategy so no factor ships untested.

## Module map

```
┌─────────────────────────────────────────────────────────┐
│ cli.py — entry points (init-db, sync-universe, ingest)  │
├─────────────────────────────────────────────────────────┤
│ market_data/ingestion.py — IngestionService             │
│   orchestrates: universe → fetch → validate → persist   │
├───────────────┬──────────────────┬──────────────────────┤
│ providers     │ quality.py       │ universe.py          │
│ (ccxt, CG)    │ validators       │ inclusion filters    │
├───────────────┴──────────────────┴──────────────────────┤
│ database/ — models, engine, repositories                │
├─────────────────────────────────────────────────────────┤
│ config/ — AppSettings (.env) + Parameters (YAML)        │
└─────────────────────────────────────────────────────────┘
```

## Key decisions

**Two-tier configuration.** Secrets and environment concerns come from `.env`
(`AppSettings`, pydantic-settings). Research parameters — thresholds, filters,
backfill depth — come from `config/settings.yaml` (`Parameters`, validated
Pydantic models). Code contains zero magic numbers; every experiment is a
config diff, which makes research reproducible.

**Provider interfaces.** `OHLCVProvider` and `ListingsProvider` are abstract.
`CCXTProvider` and `CoinGeckoProvider` are current implementations; Glassnode,
CryptoQuant, DefiLlama, funding-rate and open-interest sources become new
classes implementing the same or sibling interfaces. The ingestion service
never imports a concrete provider.

**Quality gate before persistence.** `quality.validate_series` runs ordering,
duplicate, gap, OHLC-invariant, return-outlier, and staleness checks. ERROR
severity blocks the write; WARNING is logged and counted on the audit row.
Rationale: a factor computed on corrupt data looks like evidence and is
therefore worse than a missing factor.

**Idempotent, incremental ingestion.** OHLCV writes are upserts keyed on
(asset, timeframe, ts). Each run resumes from `latest_bar_ts`. The last
fetched candle is always dropped because it may still be forming — incomplete
bars are lookahead bias at ingestion time. Commits are per-asset so a crash
loses at most one asset's progress.

**Universe as risk management.** Filters (market cap, volume, listing age,
stablecoin/wrapped exclusion, exchange tradeability) run before any research.
Assets leaving the universe are deactivated, never deleted — history must
survive for backtests to avoid survivorship bias.

**Audit trail.** Every run writes an `IngestionRun` row: bars written, quality
issues, status, duration. If a backtest result ever looks off, the data
lineage is queryable.

## Phase 3 preview (backtesting engine)

Event-driven, bar-by-bar simulation over the stored OHLCV: strategies see only
data up to the current bar (structural lookahead prevention), walk-forward
splits for parameter selection, and metrics per the platform spec (Sharpe,
Sortino, profit factor, max drawdown, expectancy, CAGR, rolling stats).
Survivorship bias is handled by simulating over the historical universe, not
the current one.
