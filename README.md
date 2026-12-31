# Alpha Engine

Institutional-grade crypto research platform. Scans the market, scores every
asset on independent evidence-based factors, and surfaces statistically
favorable swing setups — with full backtesting and an auditable data pipeline.

**Not a trading bot. Not financial advice.** The platform produces ranked
research; decisions remain human.

## Status

| Phase | Module | Status |
|-------|--------|--------|
| 1 | Foundation: config, logging, Docker, DB | ✅ |
| 2 | Market data: CCXT + CoinGecko ingestion, quality checks, universe | ✅ |
| 3 | Backtesting engine (walk-forward, no lookahead) | ✅ |
| 4 | Factor library (trend/momentum/volume/volatility/liquidity) | ✅ |
| 5 | Scoring engine + BTC regime filter | ✅ |
| 6 | Signals + risk + paper-trading ledger | ✅ |
| 7 | Full automation: Telegram alerts, cloud scheduler, HTML report | ✅ |
| 8 | Live on its own machine: permanent trade record, backups, alarms | ✅ |
| 9 | Short selling, on paper only and in its own book | On trial |
| 10 | Every recommendation at Binance's prices, for spot and for futures | ✅ |

## Running it live

See [docs/DEPLOYMENT_ORACLE.md](docs/DEPLOYMENT_ORACLE.md).

## Quick start for development

See [docs/SETUP.md](docs/SETUP.md) for machine setup from scratch.

```bash
cp .env.example .env          # fill in as needed; works with defaults
docker compose up -d postgres redis
pip install -e ".[dev]"
alpha init-db
alpha ingest                  # universe sync + OHLCV backfill
alpha status
pytest                        # run the test suite
```

## Design principles

- **No magic numbers** — every threshold lives in `config/settings.yaml`.
- **Provider abstraction** — data sources implement `OHLCVProvider` /
  `ListingsProvider`; swapping or adding sources never touches the pipeline.
- **Quality gate** — series with blocking data errors never enter the DB.
- **Idempotent ingestion** — re-runs upsert; incomplete candles are dropped.
- **Audit trail** — every run recorded in `ingestion_runs`.
- **Tested** — pure-logic modules covered by unit tests; providers mocked.

## Layout

```
alpha_engine/
  config/        two-tier config (env secrets + YAML parameters)
  core/          logging, exceptions, long/short arithmetic
  database/      SQLAlchemy models, engine, repositories
  market_data/   providers, quality checks, universe, ingestion
  backtesting/   event-driven engine, metrics, walk-forward, strategies
  factors/       independent scoring dimensions + cross-sectional normalizer
  scoring/       universe scan, composite ranking, BTC regime classifier
  signals/       regime-gated trade cards + paper-trading ledger
  risk/          position sizing, portfolio caps
  notifications/ Telegram + email delivery (graceful when unconfigured)
  reporting/     paper-ledger performance analytics (weekly buckets)
  dashboard/     self-contained HTML research report
  pipeline.py    the full automated cycle (alpha run-cycle)
  cli.py         command-line entry points
config/settings.yaml   ALL tunable parameters
deploy/                live machine: installer, schedule, pinned versions
tests/                 pytest suite (no network required)
docs/                  setup + architecture
```
