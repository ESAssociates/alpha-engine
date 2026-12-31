# Alpha Engine — Complete Technical Reference

**Version:** 2026-08-30 (post-remediation)
**Scope:** every module, every formula, every configuration parameter, every
database column, every command.

> **What this system is.** A research platform that ranks cryptocurrencies by
> multi-factor evidence, gates candidates through market-regime and risk
> filters, produces fully-specified trade proposals, and tracks every proposal
> in a simulated ledger to measure its own performance.
>
> **What it is not.** It is not a trading bot — it places no orders. It is not
> financial advice. Its ranking model is now *testable* via `alpha validate`,
> but no verdict has been reached on your data (see `AUDIT.md`).

---

## Table of contents

1. [System overview](#1-system-overview)
2. [Repository layout](#2-repository-layout)
3. [Configuration architecture](#3-configuration-architecture)
4. [Data model](#4-data-model)
5. [Market data layer](#5-market-data-layer)
6. [Quality and eligibility gates](#6-quality-and-eligibility-gates)
7. [The factor library](#7-the-factor-library)
8. [Scoring engine](#8-scoring-engine)
9. [Regime classification](#9-regime-classification)
10. [Signal generation](#10-signal-generation)
11. [Risk management](#11-risk-management)
12. [Paper-trading ledger](#12-paper-trading-ledger)
13. [Backtesting engine](#13-backtesting-engine)
13b. [Model validation](#13b-model-validation)
14. [Performance analytics](#14-performance-analytics)
15. [Notifications](#15-notifications)
16. [Reporting](#16-reporting)
17. [Pipeline orchestration](#17-pipeline-orchestration)
18. [Command-line interface](#18-command-line-interface)
19. [Deployment](#19-deployment)
20. [Testing](#20-testing)
21. [Complete parameter index](#21-complete-parameter-index)

---

## 1. System overview

### 1.1 The value chain

```
ingest → validate → filter universe → compute factors → normalize →
composite score → regime gate → signal construction → risk sizing →
capacity gate → paper ledger → performance measurement → notification
```

Each stage inherits the integrity of the one before it, which is why the data
layer is disproportionately defended. A factor computed on corrupt bars looks
like evidence, and evidence is what the entire system trades on.

### 1.2 Execution model

One command, `alpha run-cycle`, executes the whole chain. It runs every four
hours on GitHub Actions. State persists in SQLite, cached between runs.

### 1.3 Design principles enforced in code

| Principle | Enforcement |
|-----------|-------------|
| No magic numbers | Every threshold lives in `config/settings.yaml`, validated by Pydantic. Code reads parameters; it never hard-codes them. |
| No lookahead | Backtester fills at next bar's open. Factors are rolling-only, proven by `test_no_lookahead_invariance`. Paper trades fill at next open. |
| One cost model | Paper trading and backtesting both read `backtest.fee_bps_per_side` and `backtest.slippage_bps`. |
| Explainability | Every exclusion and every signal carries a human-readable reason string. |
| Idempotency | OHLCV writes are upserts. Re-running a cycle does not duplicate positions or double-count holding periods. |
| Auditability | `IngestionRun`, `ScoreSnapshot`, and `PaperTrade` tables record what happened and why. |
| Honest reporting | Performance output declares when the sample is too small to interpret. |

---

## 2. Repository layout

```
alpha-engine/
├── alpha_engine/                  5,717 lines
│   ├── cli.py             (334)   Command-line entry points
│   ├── pipeline.py        (120)   Full-cycle orchestration
│   ├── config/
│   │   └── settings.py    (308)   Two-tier configuration, all Pydantic models
│   ├── core/
│   │   ├── exceptions.py   (21)   Exception hierarchy
│   │   ├── logging.py      (41)   Structured logging setup
│   │   └── side.py        (101)   Long and short arithmetic, in one place
│   ├── database/
│   │   ├── models.py      (180)   SQLAlchemy ORM — 6 tables
│   │   ├── engine.py       (50)   Engine and session factory
│   │   ├── migrate.py      (70)   Additive schema migration
│   │   └── repository.py  (126)   Only layer touching the ORM directly
│   ├── market_data/
│   │   ├── base.py         (45)   Provider interfaces (ABC)
│   │   ├── ccxt_provider.py (111)  Exchange OHLCV via CCXT
│   │   ├── coingecko_provider.py (99) Market metadata
│   │   ├── binance.py     (200)   Binance's spot and futures prices, read only
│   │   ├── schemas.py      (60)   Candle, CoinListing, QualityIssue
│   │   ├── quality.py     (190)   Six validators
│   │   ├── peg_screen.py   (61)   Behavioural pegged-asset detection
│   │   ├── data_gate.py    (52)   Scoring-time integrity check
│   │   ├── universe.py    (101)   Inclusion filters, pair resolution
│   │   └── ingestion.py   (162)   Orchestrator
│   ├── factors/
│   │   ├── base.py         (40)   Factor ABC and contract
│   │   ├── price_factors.py (130) The five factors
│   │   ├── normalize.py    (49)   Cross-sectional percentile scoring
│   │   └── registry.py     (28)   Single wiring point
│   ├── scoring/
│   │   ├── engine.py      (188)   Universe scan and ranking
│   │   ├── regime.py       (55)   BTC regime classifier
│   │   ├── schemas.py      (53)   Regime, AssetScore, ScanResult
│   │   └── strategy_helpers.py (29) Weighted composite maths
│   ├── signals/
│   │   ├── rules.py        (95)   Which coins qualify, and stop/target levels
│   │   ├── generator.py   (281)   Trade card construction
│   │   ├── paper.py       (269)   Simulated ledger
│   │   ├── venues.py      (210)   The same trade on Binance spot and futures
│   │   └── schemas.py      (75)   TradeSignal, OpenTrade
│   ├── risk/
│   │   ├── sizing.py       (69)   Position sizing, portfolio caps
│   │   ├── liquidity_gate.py (68) Capacity constraints
│   │   └── concentration.py (78)  Portfolio correlation limits
│   ├── backtesting/
│   │   ├── engine.py      (223)   Event-driven simulator
│   │   ├── strategy.py    (103)   Strategy ABC + MA-cross baseline
│   │   ├── metrics.py      (90)   Performance statistics
│   │   ├── walkforward.py  (43)   Train/test window generator
│   │   ├── schemas.py     (100)   Signal, TradeRecord, BacktestResult
│   │   └── data.py         (33)   Bar loading
│   ├── notifications/
│   │   ├── telegram.py    (174)   Message formatting and delivery
│   │   ├── cards.py       (145)   Chooses the right card for a signal or trade
│   │   ├── binance_card.py (140)  One recommendation, for spot and for futures
│   │   ├── on_demand.py    (70)   Summary for somebody who asks between two scans
│   │   ├── email.py        (78)   SMTP delivery
│   │   └── policy.py       (87)   When to speak, when to stay quiet
│   ├── research/
│   │   ├── panel.py       (210)   Point-in-time score reconstruction
│   │   ├── validation.py  (250)   IC, buckets, factor correlation
│   │   ├── composite_strategy.py (75) Production rule as a Strategy
│   │   ├── portfolio_backtest.py (198) Pooled historical simulation
│   │   └── short_study.py (247)   Does the short rule beat a coin flip?
│   ├── reporting/
│   │   └── performance.py (210)   Ledger analytics, weekly buckets
│   └── dashboard/
│       └── report.py      (244)   Self-contained HTML report
├── tests/                 2,931 lines · 196 tests
├── config/settings.yaml           All tunable parameters
├── deploy/oracle/                 installer, schedule and upkeep of the live machine
└── .github/workflows/             ci.yml (tests) · validate.yml (manual research)
```

---

## 3. Configuration architecture

Two tiers, deliberately separated.

### 3.1 Tier 1 — `AppSettings` (secrets and environment)

Source: environment variables or `.env`. Class: `config/settings.py::AppSettings`
(pydantic-settings). Never committed.

| Variable | Default | Purpose |
|----------|---------|---------|
| `DATABASE_URL` | `sqlite:///data/alpha_engine.sqlite3` | Connection string |
| `REDIS_URL` | `redis://localhost:6379/0` | Reserved; unused today |
| `COINGECKO_API_KEY` | `""` | Optional; raises rate limits |
| `EXCHANGE_ID` | `binance` | Any CCXT exchange id |
| `EXCHANGE_API_KEY` / `_SECRET` | `""` | Not needed — public data only |
| `TELEGRAM_BOT_TOKEN` / `_CHAT_ID` | `""` | Alert delivery |
| `SMTP_HOST` / `_PORT` / `_USER` / `_PASSWORD` | `""` / `465` | Email delivery |
| `EMAIL_TO` | `""` | Report recipient |
| `ENVIRONMENT` / `LOG_LEVEL` | `development` / `INFO` | Runtime |

### 3.2 Tier 2 — `Parameters` (research configuration)

Source: `config/settings.yaml`. Validated by nested Pydantic models. Committed
to git, so every experiment is a reviewable diff.

Both are singletons via `@lru_cache`: `get_settings()`, `get_parameters()`.

**Rationale.** Separating secrets from research parameters means the research
configuration is version-controlled and reproducible, while credentials never
touch the repository. A backtest result can always be traced to the exact
parameter set that produced it.

---

## 4. Data model

Six tables, SQLAlchemy 2.0 declarative (`database/models.py`).

### 4.1 `assets`

| Column | Type | Notes |
|--------|------|-------|
| `id` | Integer PK | |
| `symbol` | String(32), unique, indexed | Base asset, e.g. `BTC` |
| `name` | String(128) | |
| `coingecko_id` | String(128), indexed | |
| `exchange_symbol` | String(64) | Resolved pair, e.g. `BTC/USD` |
| `market_cap_usd` | Float | Global, from CoinGecko |
| `market_cap_rank` | Integer | |
| `daily_volume_usd` | Float | Global turnover |
| `is_active` | Boolean | False when the asset leaves the universe |
| `first_seen_at` / `updated_at` | DateTime(tz) | UTC |

Assets are **deactivated, never deleted** — delisted history must survive for
backtests to avoid survivorship bias.

### 4.2 `ohlcv_bars`

| Column | Type | Notes |
|--------|------|-------|
| `id` | BigInteger PK | Integer variant on SQLite |
| `asset_id` | FK → assets | |
| `timeframe` | String(8) | `1d`, `4h` |
| `ts` | DateTime(tz) | Bar **open** time, UTC |
| `open` / `high` / `low` / `close` / `volume` | Float | |

Constraints: `UNIQUE(asset_id, timeframe, ts)` — makes ingestion idempotent
via upsert. Index on `(asset_id, timeframe, ts)`.

### 4.3 `score_snapshots`

One row per asset per scan. The raw material for future weight estimation.

| Column | Type | Notes |
|--------|------|-------|
| `id` | BigInteger PK | |
| `asset_id` | FK → assets | |
| `as_of` | DateTime(tz), indexed | Scan timestamp |
| `timeframe` | String(8) | |
| `composite` | Float | 0–100 |
| `rank` | Integer | 1 = best |
| `factor_scores_json` | Text | JSON: factor → percentile |
| `factor_raw_json` | Text | JSON: factor → raw value |
| `regime` | String(16) | Regime at scan time |

### 4.4 `paper_trades`

| Column | Type | Notes |
|--------|------|-------|
| `id` | Integer PK | |
| `asset_id` | FK → assets | |
| `side` | String(8) | `long` or `short`. Rows from before shorts existed are `long` |
| `status` | String(8) | `pending` → `open` → `closed` |
| `opened_at` | DateTime(tz) | Signal formation time |
| `started_at` | DateTime(tz), nullable | When it began at a live price. Empty if it waited for the next open |
| `signal_price` | Float | Price it was offered at: live, or the last close if it waited |
| `entry_price` | Float | Actual fill, slippage included. Zero while pending |
| `stop_price` / `target_price` | Float | Re-derived from the fill |
| `quantity` | Float | |
| `size_usd` | Float | |
| `fees_usd` | Float | Cumulative both-side costs, plus funding for a short |
| `regime_at_entry` | String(16) | |
| `composite_at_entry` | Float | For later score-vs-outcome analysis |
| `confidence` | Float | |
| `reasoning` | Text | Full signal justification |
| `bars_held` | Integer | |
| `closed_at` | DateTime(tz), nullable | |
| `exit_price` | Float, nullable | Net of exit slippage |
| `exit_reason` | String(16) | `stop` / `target` / `time` / `invalid` |
| `pnl_usd` | Float, nullable | **Net of all costs** |

Keeping `signal_price` alongside `entry_price` allows measurement of
decision-to-fill slippage — the real-world gap the system cannot capture.

### 4.5 `notification_state`

Key-value store suppressing repeat alerts.

| Column | Type |
|--------|------|
| `key` | String(64) PK |
| `value` | Text |
| `updated_at` | DateTime(tz) |

Keys: `watchlist_fingerprint`, `last_digest_date`.

### 4.6 `ingestion_runs`

Audit trail: `started_at`, `finished_at`, `status`, `assets_processed`,
`bars_written`, `quality_issues`, `detail`.

### 4.7 Migration

`database/migrate.py::ensure_columns` inspects live tables and issues
`ALTER TABLE ADD COLUMN` for any model column not present. **Additive only** —
it never drops or rewrites, so a bad deploy cannot destroy trade history.
Called automatically by `init_db()`.

---

## 5. Market data layer

### 5.1 Provider abstraction

`market_data/base.py` defines two ABCs. Concrete providers are swappable
without touching pipeline code.

```python
class OHLCVProvider(ABC):
    def fetch_ohlcv(symbol, timeframe, since, limit) -> list[Candle]
    def list_symbols(quote_currencies) -> list[str]

class ListingsProvider(ABC):
    def top_coins(max_rank) -> list[CoinListing]
```

### 5.2 `CCXTProvider`

Wraps any CCXT exchange. Public endpoints only — no API keys required.

- **Throttling:** dual-layer. CCXT's own `enableRateLimit`, plus a client-side
  minimum interval of `60 / requests_per_minute` seconds between calls.
- **Retry:** `tenacity` exponential backoff on `NetworkError`,
  `ExchangeNotAvailable`, `RequestTimeout`. Configured by `market_data.retry`.
  Exhausted retries raise `ProviderError`.
- **Symbol filtering:** returns only markets where `spot` and `active` are true
  and the quote currency is in the accepted list.

### 5.3 `CoinGeckoProvider`

Fetches `/coins/markets` paginated at 250/page for universe construction.
Free tier works without a key. Symbol-level heuristics mark obvious
stablecoins and wrapped tokens; the behavioural peg screen (§6.2) is the real
defence.

### 5.4 Pair resolution

`universe.py::resolve_pairs(symbols, quote_currencies) -> dict[str, str]`

Maps each base asset to its best available pair, trying quotes in configured
order. This exists because Binance is USDT-dominant while Kraken and Coinbase
are USD-dominant — the same configuration must produce a full universe on
either. Before this existed, Kraken yielded 24 assets where Binance yielded
hundreds.

### 5.4b Today's price

The newest candle of every download is unfinished, so it is never stored or
scored. `IngestionService.today` keeps it in memory until the end of the cycle.
Its latest price is the live price that trades are offered and valued at, and
its opening price is what a waiting trade starts at (§12.1).

A full download takes minutes. `refresh_today` therefore asks the exchange
again for the few coins about to be recommended, so their price is seconds old.

### 5.4c Binance — `market_data/binance.py`

The scan runs on Kraken, where the tested history comes from. The owner trades
on Binance, so once per cycle `BinanceReader.read()` also asks Binance what it
offers. It uses public addresses only: no account, no key, no orders.

| Address | What is taken from it |
|---------|-----------------------|
| `data-api.binance.vision/api/v3/ticker/price` | Spot price of every coin that is trading |
| `fapi.binance.com/fapi/v1/exchangeInfo` | Futures contracts, price step, smallest order, end date |
| `fapi.binance.com/fapi/v1/fundingInfo` | Hours between funding payments, where not 8 |
| `fapi.binance.com/fapi/v1/premiumIndex` | Price now and funding rate |

- Only contracts without an end date, priced in USDT and trading now. Contracts
  on shares and metals are left out.
- Very cheap coins trade in bundles. `1000PEPEUSDT` is listed as PEPE with
  `units = 1000`.
- The smallest order is the first whole step that meets both the minimum value
  and the minimum quantity.
- Spot and futures can fail separately. A failure becomes a sentence in the
  message, never an exception. Silence is tried again with growing pauses; a
  refusal is not, because repeating it is how a computer gets blocked.

### 5.5 Ingestion orchestration

`ingestion.py::IngestionService.run(session)`:

1. `sync_universe` — fetch listings and exchange symbols, resolve pairs, apply
   filters, upsert assets, deactivate departures.
2. For each asset × timeframe: fetch candles since `latest_bar_ts` (or the
   configured backfill depth on first run).
3. **Drop the final candle** — it may still be forming. An incomplete bar is
   lookahead bias at ingestion time.
4. Validate; if blocking errors exist, do not store.
5. Upsert clean bars. Commit **per asset**, so a crash loses at most one
   asset's progress.
6. Write the `IngestionRun` audit row in a `finally` block — it is recorded
   even if the run fails.

---

## 6. Quality and eligibility gates

Five independent screens. An asset must pass all of them to be scored.

### 6.1 Ingestion validators — `market_data/quality.py`

| Check | Severity | Rule |
|-------|----------|------|
| `EMPTY` | ERROR | No candles |
| `UNKNOWN_TIMEFRAME` | ERROR | Timeframe not in `TIMEFRAME_DELTAS` |
| `DUPLICATE_TS` | ERROR | Repeated timestamp — corrupts factor maths |
| `OUT_OF_ORDER` | ERROR | Non-ascending timestamps |
| `OHLC_INVARIANT` | ERROR | high must bound open/close/low |
| `GAP` | WARNING | More than `max_gap_bars` missing consecutive bars |
| `OUTLIER_RETURN` | WARNING | \|log return\| > `max_abs_log_return` (0.60 ≈ +82%/−45% in one bar) |
| `STALE` | WARNING | Last bar older than `staleness_intervals + 1` bar durations |

ERROR blocks storage; WARNING is logged and counted.

### 6.2 Peg screen — `market_data/peg_screen.py`

Detects pegged assets by **behaviour, not name**. A symbol blacklist cannot
keep up with new launches, and pegged assets are actively dangerous: glued to
their peg they sweep the volatility factor and post flawless trend scores from
noise around $1, floating to the top of the ranking while offering no upside.

Both conditions must hold over `lookback_bars` (90):

```
σ_annualized = std(Δ log close) × √365          must be < 0.15
fraction of bars with |close/median(close) − 1| ≤ 0.02   must be ≥ 0.90
```

Scale-free: catches a $1.00 stablecoin and a $4,000 gold token identically.
Catches EUR pegs with no euro-specific logic. **Never excludes on
insufficient history** — absence of evidence is not evidence.

Live results: USDG (σ 0.5%), RLUSD (0.4%), USDS (4.3%), USD1 (1.3%),
EURC (5.1%, median 1.1517).

### 6.3 Data-integrity gate — `market_data/data_gate.py`

Ingestion blocks fatal errors; this blocks *stored but damaged* series.
Recomputed from stored bars rather than trusting ingestion-time flags, so it
can never go stale relative to what is actually being scored.

Rule: more than `max_outlier_bars` (2) bars with
`|log return| > max_abs_log_return` in the last `lookback_bars` (90) →
excluded. One violent-but-real move is tolerated; repeated damage is not.

### 6.4 Universe filters — `market_data/universe.py`

Applied at ingestion. An asset must pass **all**:

| Filter | Parameter | Default |
|--------|-----------|---------|
| Market-cap rank | `max_rank` | 300 |
| Market cap | `min_market_cap_usd` | $100m |
| Global daily volume | `min_daily_volume_usd` | $10m |
| Not a stablecoin | `exclude_stablecoins` | true |
| Not wrapped | `exclude_wrapped` | true |
| Not blacklisted | `blacklist` | 12 symbols |
| Tradeable on venue | derived | must have a resolvable pair |

### 6.5 Scoring-time eligibility — `scoring/engine.py`

| Check | Rule |
|-------|------|
| History depth | `len(df) ≥ min_history_bars` (210) |
| Listing age | Derived from earliest stored bar ≥ `min_listing_age_days` (90) |
| Peg screen | §6.2 |
| Data integrity | §6.3 |

Listing age is computed from stored history rather than a metadata field
because that measures *price history available* — the quantity that actually
governs factor reliability.

---

## 7. The factor library

### 7.1 The contract — `factors/base.py`

```python
class Factor(ABC):
    name: str
    higher_is_better: bool = True
    def compute(df) -> pd.Series   # one raw value per bar, NaN during warmup
    def latest(df) -> float
```

**Point-in-time requirement:** the value at row *i* may use rows 0…*i* only.
In practice this means rolling and shift operations exclusively. Enforced by
`test_no_lookahead_invariance`, which computes on 60 bars, recomputes on the
first 40, and asserts the overlapping values are identical.

### 7.2 Trend

```
SMA_s = rolling_mean(close, 20)
SMA_m = rolling_mean(close, 50)
SMA_l = rolling_mean(close, 200)

raw = (1[close > SMA_s] + 1[close > SMA_m] + 1[close > SMA_l]
       + 1[SMA_s > SMA_m] + 1[SMA_m > SMA_l]) / 5
```

Range [0, 1]. 1.0 = fully stacked uptrend. NaN until `SMA_l` is defined.
Higher is better.

### 7.3 Momentum

```
r_h  = close / close.shift(h) − 1        for h ∈ {30, 90}
r̄    = mean(r_h)
σ    = rolling_std(Δ log close, 30)
raw  = r̄ / σ
```

Dividing by volatility rewards steady advances over single-candle spikes —
there is an explicit test asserting a steady series out-scores a spiky one of
equal total return. Zero volatility yields NaN by design (a genuinely
constant series has undefined risk-adjusted momentum). Higher is better.

### 7.4 Volume

```
raw = rolling_mean(volume, 20) / rolling_mean(volume, 60) − 1
```

Positive means above-baseline participation. Higher is better.

### 7.5 Volatility

```
raw = rolling_std(Δ log close, 30) × √365
```

**Lower is better** (`higher_is_better = False`). Justification: among
otherwise similar candidates, calmer price action offers better risk-adjusted
entry. See `AUDIT.md` finding H-2 — this assumption is untested and currently
drives tokenized gold to the top of the ranking.

### 7.6 Liquidity

```
raw = rolling_mean(close × volume, 30)
```

Venue dollar volume. Higher is better.

### 7.7 Normalization — `factors/normalize.py`

Raw values become **cross-sectional percentile ranks** in [0, 100]:

```
ordered = sort(valid_values, descending = not higher_is_better)
tied values receive the average of their ranks
score   = rank / (n − 1) × 100
```

Percentiles rather than z-scores because crypto factor distributions are
heavy-tailed and regime-dependent; ranks are robust to both. A score of 87
always means "better than 87% of the scored universe right now", whatever the
distribution's shape.

Assets with NaN raw values are **excluded from that factor**, not scored zero.
A single asset scores 50 (no cross-section exists).

---

## 8. Scoring engine

`scoring/engine.py::ScoringEngine.scan(session, persist=True) -> ScanResult`

### 8.1 Algorithm

1. Load the regime reference asset (BTC) and classify the regime.
2. For every active asset: load bars, apply §6.5 eligibility checks, compute
   every factor's latest raw value.
3. Convert raw values to percentile scores per factor across the surviving
   cross-section.
4. Compute the weighted composite per asset.
5. Sort descending, assign ranks.
6. Persist one `ScoreSnapshot` per asset (unless `persist=False`).

### 8.2 Composite formula — `scoring/strategy_helpers.py`

```
composite = Σ(wᵢ × scoreᵢ) / Σ(wᵢ)     over factors present for that asset
```

The denominator is the **sum of weights actually used**, not the total. If an
asset lacks one factor, remaining weights are renormalized so composites stay
comparable across assets with differing factor availability.

Default weights: trend 0.25, momentum 0.25, volume 0.15, volatility 0.15,
liquidity 0.20. These are unvalidated priors (`AUDIT.md` H-1).

### 8.3 Output

`ScanResult` carries `as_of`, `timeframe`, `regime` (with evidence), `scores`
(ranked `AssetScore` list with per-factor breakdown and raw values), and
`skipped` — a symbol → reason map forming the exclusion audit trail.

---

## 9. Regime classification

`scoring/regime.py::classify_regime(df, params) -> RegimeState`

```
BULL     close > SMA_slow  AND  SMA_fast > SMA_slow
BEAR     close < SMA_slow  AND  SMA_fast < SMA_slow
NEUTRAL  otherwise (transition states)
```

Defaults: `sma_fast = 50`, `sma_slow = 200`, reference `BTC`, daily bars.
Raises `DataQualityError` if fewer than `sma_slow` bars exist.

**Rationale.** Most altcoins are high-beta expressions of Bitcoin. A 95
momentum score on an altcoin means considerably less when the tide is going
out. The regime therefore gates every signal.

**Design constraint:** the regime **never alters the composite ranking**. An
asset's score means the same thing in any regime; the regime changes only the
threshold a score must clear. Mixing "how good is this asset" with "should we
be trading at all" would destroy the explainability of both.

`RegimeState` carries `close`, `sma_fast`, `sma_slow`, and `as_of` so every
classification is independently verifiable.

---

## 10. Signal generation

`signals/generator.py::SignalGenerator`

### 10.1 Qualification gates, in order

1. **Rank** — only the top `top_n` (5) by composite are considered.
2. **Regime threshold** — composite must reach `min_composite[regime]`:
   BULL 70, NEUTRAL 80, BEAR 101. *The bear value above 100 is deliberate: it
   is unreachable, so no long signal can ever be issued in a bear market.*
3. **Geometry** — a valid ATR-derived stop below entry must exist.
4. **Sizing** — the risk model must return a tradeable size.
5. **Capacity** — the liquidity gate must permit the size (§11.2).

### 10.2 Trade card construction

```
entry   = last close
ATR     = Wilder ATR(14)
stop    = entry − 2.0 × ATR
target  = entry + 2.0 × (entry − stop)          # R:R = 2.0
confidence = (composite / 100) × regime_multiplier
```

Regime confidence multipliers: BULL 1.0, NEUTRAL 0.85, BEAR 0.0.
**Confidence is reported, never used for sizing** — sizing is risk-based, not
conviction-based.

Reasoning strings list the composite and rank, the three highest-scoring
factors, the stop construction, and any capacity trimming applied.

### 10.2b Shorts — a paper test

Switched on with `shorts.enabled`. A short needs its own score, computed by
`rules.side_score`: every factor is reversed (`100 − score`) except those in
`shorts.shared_factors`, then weighted as usual.

```
short score = 0.25·(100−trend) + 0.25·(100−momentum) + 0.15·(100−volume)
            + 0.15·(100−volatility) + 0.20·liquidity

stop        = entry + 2.0 × ATR
target      = entry − 2.0 × (stop − entry)
```

Liquidity keeps its direction because a coin that is easy to trade is better
for a short too; a thin one can jump far past its stop. Coins that fail the
liquidity gate are skipped **before** the five places are given out.

The limits are the buy limits with the market reversed: BEAR 70, NEUTRAL 80,
BULL 101 (never). `tests/test_side.py` fails if one is changed without the
other. Shorts carry `confidence = 0.0`, because nothing measured supports a
number.

What this rule did on past prices, and the versions that were tried before
it, are in `AUDIT.md` (2026-12-31).

### 10.2c Saying why nothing happened

`why_no_buys` and `why_no_shorts` return one plain sentence each, printed in
the Telegram message whenever a cycle produces no buy, or no short is open.

### 10.2d The live price — `rules.at_live_price`

Coins are **chosen** from finished days, because that is what was tested. They
are **offered** at the price now, with the stop and target the same distances
away. A signal is refused, and journalled with the reason, when:

- there is no live price (the download failed, or the coin has not traded today)
- the price has already passed the stop or the target of the original setup
- the moved stop or target would be at or below zero

Runs without a download (`--skip-ingest`, `alpha signals`) have no live price.
Their trades wait for the next daily open, and their cards say so.

### 10.2e The same trade on Binance — `signals/venues.py`

`binance_offer(market, signal, params)` answers twice, for spot and for futures.
Each answer is a trade, a reason why there is none, or a reason why nobody knows.

| | Spot | Futures |
|---|---|---|
| Buy signal | Buy the coin | Long |
| Short signal | No trade: spot can only be bought | Short |

Entry is that market's own price. Stop and target keep the distances of the
signal. Futures prices are rounded to the contract's step, because Binance
refuses anything in between.

**When a trade is refused there.** The coin is not listed; its price differs
from the scanned one by more than `binance.max_price_gap`, so it may be another
coin with the same name; or Binance will remove the contract before the longest
possible holding time is over (`deliveryDate`).

**Shorts need a contract.** `short_problem` is passed to the signal generator,
which skips such coins before the five places are given out, and the message
names them. When Binance cannot be read nothing is skipped: unknown is not the
same as impossible. Buys are never held back, so the buy record stays the record
of the buy rule.

**What a futures card adds.**

```
funding a day    = rate × 24 / hours between payments
                   above zero, buyers pay and short sellers receive
money needed     = smallest order / share of the money used by this trade
leverage limit   = floor( 1 / (stop_buffer × stop distance + maintenance_margin) )
```

The leverage limit is the point above which Binance might close the trade by
force before its stop is reached. It is a warning, not a suggestion: the sizing
never needs more than 1x. A test checks it against the formula in Binance's help
pages for stops from 1% to 60% away.

The paper record does not use Binance's prices. Its stops are judged by Kraken's
candles, so its entries must come from Kraken too. One signal makes one paper
trade, whichever market a person would choose.

### 10.3 Watchlist — near-miss publication

`SignalGenerator.watchlist(session, scan, n_signals)`

Silence is ambiguous: "nothing qualified" and "the system did not run" look
identical in an empty inbox. The watchlist removes that ambiguity by always
publishing what came closest, and by how much.

| Condition | Cutoff used | Stated reason |
|-----------|-------------|---------------|
| Regime blocks all longs (threshold > 100) | `watchlist_min_composite` (70) | "BEAR regime blocks new longs" |
| Threshold simply not reached | `max(70, threshold − near_miss_margin)` | "below the N score threshold for REGIME" |
| Actionable signals exist | — | Returns empty; signals are the answer |

Watchlist entries carry `actionable = False` and `confidence = 0.0`, and are
refused by the paper ledger at two independent checkpoints.

---

## 11. Risk management

### 11.1 Position sizing — `risk/sizing.py`

```
risk_budget   = capital × risk_per_trade_fraction        (1%)
qty_by_risk   = risk_budget / (entry − stop)
qty_by_cap    = capital × max_position_fraction / entry  (25%)
quantity      = min(qty_by_risk, qty_by_cap)
```

Every trade risks the same fraction of capital. What varies with stop distance
is position **size**, not risk. The cap prevents a very tight stop from
implying an absurd position.

### 11.2 Capacity gate — `risk/liquidity_gate.py`

Liquidity appears three times in this platform, answering three different
questions with three data sources:

| Stage | Data | Question |
|-------|------|----------|
| Universe filter | Global turnover (CoinGecko) | Is this a real, liquid asset anywhere? |
| Factor | Venue history, scored | Is this attractive? |
| Capacity gate | Venue history, hard limit | Can I get out on the exchange I trade? |

```
ADV = mean(close × volume) over 30 bars
if ADV < min_adv_usd (250k):                reject outright
cap = ADV × max_participation_fraction (1%)
if intended > cap:                          trim to cap
```

Positions are trimmed rather than dropped where possible. The $250k floor is a
dead-listing check only — global liquidity is already enforced upstream. This
distinction was learned the hard way: a floor calibrated for global turnover
rejected TRX, which trades billions globally but a fraction of that on any one
venue.

### 11.3 Portfolio limits

```
max_concurrent_positions      = 5
max_total_exposure_fraction   = 0.80
```

### 11.4 Concentration control — `risk/concentration.py`

Per-trade sizing cannot see that five altcoin longs are one bet on Bitcoin.
This gate measures realized log-return correlation between a candidate and
every open position:

| Rule | Default | Meaning |
|------|---------|---------|
| `max_pairwise_correlation` | 0.85 | Reject if too similar to ANY single holding — a duplicate detector, since crypto majors routinely run 0.7-0.8 against BTC |
| `max_average_correlation` | 0.75 | Reject if the book is diversified pairwise but concentrated in aggregate |
| `lookback_bars` | 60 | Trailing window |

Unknown correlation (insufficient overlapping history) is reported as unknown
and allowed — absence of measurement is never treated as evidence of
independence.

---

## 12. Paper-trading ledger

`signals/paper.py::PaperTrader`

The ledger is the platform's verified track record, so its fidelity determines
whether any conclusion drawn from it is meaningful.

### 12.1 Lifecycle

```
signal formed (bar close), offered at the live price
   → PaperTrade(status="open", started_at=now), entry = live × (1 + slippage)

without a live price
   → PaperTrade(status="pending", signal_price=close, entry_price=0)
      → the next bar begins; its opening price is final at once
         → fill at open × (1 + slippage), status="open", STARTED message

either way
            → stop / target / time stop
               → status="closed", pnl net of all costs
```

### 12.2 Fidelity rules — identical to the backtester by construction

| Rule | Implementation |
|------|----------------|
| No lookahead | Fill at the live price or the **next bar's open**, never the signal bar's close. You cannot buy a price that has already printed. |
| First day | A trade begun in the middle of a day is judged only on prices after that. The 4-hour candles show which those are; the one already running counts for the stop but not for the target. If they are missing or do not add up to the daily candle, the whole day counts for the stop and none of it for the target. |
| Slippage | Always against the trader: `+slip` on entry, `−slip` on exit |
| Fees | Charged on both sides at `fee_bps_per_side` |
| Ambiguous bars | If a bar spans both stop and target, the **stop** is assumed hit |
| Geometry preservation | Stop and target are re-derived from the achieved fill, so declared R:R survives an overnight gap |
| Same-bar risk | The fill bar itself can stop the position out |
| Idempotency | `bars_held` is recounted from scratch each update |

Cost parameters are read from `backtest.*`, so the platform has exactly **one**
cost model and paper results remain directly comparable to backtests.

### 12.3 Dedupe and exposure

At most one **live** position per asset (pending or open), in either
direction. Exposure counts pending trades, since they are committed decisions.
A pending trade that is never filled becomes `expired` after
`max_pending_hours`; one whose levels are impossible becomes `invalid`. Neither
counts as a result.

### 12.4 Two books

Buys and shorts are kept apart, so that the test cannot change the record it is
compared with:

| | Buys | Shorts |
|---|---|---|
| Position limit | 5, counting buys only | 5, counting shorts only |
| Exposure limit | 80%, counting buys only | 80%, counting **both** books |
| Correlation gate | against open buys | against open shorts |
| Statistics | `ledger_stats(session, Side.LONG)` | `ledger_stats(session, Side.SHORT)` |

A short is sold at `open × (1 − slippage)` and bought back at
`price × (1 + slippage)`. It also pays `short_funding_bps_per_day` for every
calendar day touched. Real funding often pays shorts instead of charging them,
so this is on the cautious side, except when a coin is falling hard and
everyone is short.

Not modelled: whether a coin has a futures contract on your exchange, margin
calls, and prices that jump past the stop.

---

## 13. Backtesting engine

`backtesting/engine.py::Backtester.run(df, strategy, symbol, timeframe)`

### 13.1 Event loop, per bar

1. Execute pending orders at **this bar's open**.
2. Manage the open position intrabar (stop → target → time stop).
3. Ask the strategy for a decision using history **up to and including** this
   bar's close.
4. Mark to market; append to the equity curve.

Signals therefore always execute one bar after they form. A strategy that
needs future data cannot be expressed in this interface — that is the point.

### 13.2 Integrity rules

Identical to §12.2, plus: any position still open at the end of data is closed
at the final close and labelled `end_of_data`.

### 13.3 Strategy interface

```python
class Strategy(ABC):
    name: str
    def on_bar(history: pd.DataFrame, in_position: bool) -> Signal | None
```

`Signal` requires `stop_price` for entries — a trade without a defined
invalidation point is not researchable. Enforced by a Pydantic validator.

`MovingAverageCrossStrategy` (fast/slow SMA cross, ATR stop, fixed R:R) exists
to validate the engine and to serve as the performance floor. The live rule is
`CompositeScoreStrategy` (§13b.3).

`ENTER_SHORT` runs through the same loop as `ENTER_LONG`. All arithmetic that
depends on direction lives in `core/side.py`. A property test shorts a price
path and buys its mirror image, and requires identical results.

### 13.4 Metrics — `backtesting/metrics.py`

| Metric | Definition |
|--------|------------|
| Win rate | winners / trades |
| Profit factor | gross profit / gross loss (∞ if no losses) |
| Expectancy | mean PnL per trade |
| Avg winner / loser | means of each subset |
| Total return | final / initial − 1 |
| CAGR | (final/initial)^(1/years) − 1, years from elapsed days / 365.25 |
| Max drawdown | max((peak − equity) / peak) over the equity path |
| Sharpe | mean(returns) / std(returns) × √365, risk-free = 0 |
| Sortino | mean(returns) / std(negative returns) × √365 |

Annualization uses **365**, not 252 — crypto trades every day.

### 13.5 Walk-forward — `backtesting/walkforward.py`

Generates chronological folds where every test window starts exactly where its
train window ends: no gap, no overlap, no leakage. Defaults: 500 train bars,
125 test, 125 step. Implemented and tested; **not yet used by any production
path** (`AUDIT.md` M-5).

---

## 13b. Model validation

`alpha_engine/research/` — added 2026-08-30 to resolve audit findings C-1,
C-2, and H-3. This is the machinery that decides whether the model has an edge.

### 13b.1 Point-in-time panel — `research/panel.py`

`build_score_panel(session, params)` reconstructs what the model would have
said on every historical date. Three properties make it honest:

- Factors are already rolling-only, so reading row *t* of a full-history
  computation gives exactly the value produced on day *t*. Proven by
  `test_panel_has_no_lookahead`, which truncates the database and asserts the
  overlapping scores are identical.
- Cross-sectional percentiles are recomputed per date over only the assets
  eligible on that date, applying the same gates as live scoring: history
  depth, listing age, peg screen, data integrity.
- Deactivated assets are included. Survivorship is **reduced, not
  eliminated** — assets delisted before ingestion began were never obtainable,
  and that residual bias flatters results.

The vectorized peg screen returns `(pegged, evaluable)`. Treating "not yet
evaluable" as "not pegged" let stablecoins into early history; the evaluability
flag closes that hole.

### 13b.2 Validation battery — `research/validation.py`

| Test | Question | Costs? |
|------|----------|--------|
| Information coefficient | Does the ranking carry information at all? | Ignored |
| Bucket monotonicity | Is the score-to-return ladder ordered? | Ignored |
| Walk-forward simulation | What would you actually have experienced? | Charged |

**IC** is the per-date Spearman correlation between composite score and
forward return, averaged across dates. Spearman is computed as Pearson on
ranks, avoiding a SciPy dependency.

**Verdicts are deliberately conservative.** Below 60 dates the result reads
"insufficient history to judge". Below |t| = 2 it reads "no detectable
signal". The docstring states plainly that overlapping forward windows inflate
t-statistics, so |t| = 2 is a floor rather than proof.

**`factor_correlations`** computes the average cross-sectional correlation
between factor scores — the direct measurement of audit finding C-2.

### 13b.3 Composite strategy — `research/composite_strategy.py`

The production decision rule expressed as a `Strategy`:

```
enter when   rank <= top_n
             AND score >= limit[regime on that date]
```

The score and the limits are those of the chosen side, taken from
`signals/rules.py`, which the live generator also uses.

Scores and regimes arrive as point-in-time series; the backtest engine then
applies next-open fills, fees, slippage, and the stop-first rule.

### 13b.4 Pooled backtest — `research/portfolio_backtest.py`

Runs the strategy per asset and pools the trades. Portfolio limits are **not**
enforced here by design: the pooled result answers "did these entry rules have
an edge?", not "what would the account curve have looked like?" Conflating
those hides whether a poor result came from the signal or from the sizing.

Regime attribution uses the **decision** bar, not the fill bar — a fill lands
one bar after the decision, and the regime can flip in between.

### 13b.4b Short-selling study — `research/short_study.py`

Runs the short rule beside its opposite and twenty random portfolios with the
same score persistence, all restricted to coins that pass the liquidity gate
and weighted to the market states the rule traded in. Reports a range from
redrawing whole weeks, and the result without the best month.

### 13b.5 Command

```
alpha validate [--horizons 5,20,60] [--walk-forward/--no-walk-forward]
```

Prints IC by horizon with verdicts, the quintile ladder, per-factor IC, the
factor correlation matrix with its worst pair, and out-of-sample fold results.

---

## 14. Performance analytics

`reporting/performance.py::compute_performance(session, starting_capital, side)`

Covers one book at a time; buys by default.

Produces `LedgerPerformance`: totals, win rate, profit factor, expectancy in
dollars **and in R**, average winner/loser, max drawdown over the realized
equity path, best/worst trade, exit-reason mix, weekly buckets with cumulative
PnL, and flattened rows for open, pending, and closed trades.

**R-multiple** per trade: `pnl / (|entry − stop| × quantity)` — PnL expressed
in units of the risk originally taken.

**Weekly buckets** because a swing system produces few trades: daily PnL is
noise, monthly hides too much.

**`sample_is_meaningful`** returns False below 20 closed trades. Reports render
an explicit warning in that state. The system is designed to argue against
over-reading its own results.

---

## 15. Notifications

### 15.1 Delivery

`TelegramNotifier` — chunked at 4,000 characters on line boundaries, retried
with exponential backoff. `EmailNotifier` — SMTP with SSL (465) or STARTTLS.
Both **degrade gracefully**: unconfigured means log and skip, never crash the
cycle.

### 15.2 Policy — `notifications/policy.py`

Alert fatigue is a real failure mode: six identical messages a day train the
reader to ignore the channel, and then the one message that mattered is missed
too. Before this policy existed the system sent ~30 near-identical messages
per day.

| Content | Rule |
|---------|------|
| Buy signals | Always send — rare and consequential |
| Shorts | Once, when opened. Labelled as a paper test, with `shorts.warning` on top. Refusals are in the journal only |
| Paper trade started | Once, for trades that had to wait for the next open |
| Position closes | Always send |
| Watchlist cards | Send when the symbol **set** changes, or once per calendar day, whichever comes first |
| Heartbeat | Every message carries the time of the run, in `display.timezone` |

A recommendation has two halves, SPOT and BINANCE FUTURES, each at Binance's own
live price (§10.2e), with the recorded paper trade below them. The summary has
the same two halves, and lists every open trade with its entry, price now, stop
and target. Watchlist coins and refused signals keep a plain card: they are not
trades, so they are not dressed up as one. Until 31 December 2026 the last daily close was printed as
the "entry", and a card offered ZRO at 0.568 while it traded at 0.60.

The fingerprint is a SHA-256 prefix of the sorted symbol list, so ordering and
score drift do not trigger resends. The heartbeat means a silent day is
unambiguous: no message at all means the system did not run.

**Known defect:** state is committed before delivery is confirmed
(`AUDIT.md` C-3).

---

## 16. Reporting

`dashboard/report.py::render_report` produces a single self-contained HTML
document — no external assets, safe to email or open offline.

Sections, ordered as a portfolio manager reads: market regime with evidence →
signals → watchlist → paper-trading performance (KPIs, small-sample caveat,
weekly table, exit mix, open positions, recent closes) → scoreboard →
exclusion audit trail → disclaimer.

Delivered as a GitHub Actions artifact on every scan, and by email weekly.

---

## 17. Pipeline orchestration

`pipeline.py::Pipeline.run(session) -> CycleSummary`

```
ingest (optional)
  → scan
    → read Binance (optional)
    → generate signals
      → generate watchlist (only if no buy signals)
        → paper: fill pending, manage open, close triggered
          → paper: open new pending from signals
            → compute ledger stats
              → build messages, apply notification policy
                → send
```

Failure isolation: a Telegram outage never loses research output, because
everything is already committed to the database. Ingestion failure still
allows scanning yesterday's data. If Binance cannot be read, trades are recorded
as usual and the message says which prices are missing and why.

**Asking between two scans.** `Pipeline.signals_now(session)`, reached with
`alpha send-signals`, finds signals with the same code (`_look`) and records
nothing. It shows a coin only if it qualifies now *and* the paper record is in
that trade or about to start it, so the answer can never recommend something the
record refused. Stop and target are worked out afresh from the price now, which
is what the tested rule does for somebody without a position. Coins that were
left out are named with the reason from the journal, and trades that would no
longer be started are named as running.

`CycleSummary` records `ingested`, `regime`, `n_scored`, `n_signals`,
`n_watchlist`, `n_paper_opened`, `n_paper_closed`, `ledger`, `notified`.

---

## 18. Command-line interface

`alpha_engine/cli.py` (Typer). Installed as `alpha`.

| Command | Purpose |
|---------|---------|
| `alpha init-db` | Create tables and run additive migrations |
| `alpha sync-universe` | Refresh the asset universe only |
| `alpha ingest` | Universe sync + OHLCV backfill/update |
| `alpha scan [--top N] [--no-persist]` | Score the universe, print the ranked board |
| `alpha factors SYMBOL [--timeframe]` | Print latest raw factor values for one asset |
| `alpha signals [--paper/--no-paper]` | Scan, print trade cards, track on paper |
| `alpha backtest SYMBOL [--timeframe] [--strategy]` | Backtest a strategy, print metrics |
| `alpha paper-update` | Advance the ledger against new bars |
| `alpha performance` | Ledger performance including week-by-week |
| `alpha run-cycle [--skip-ingest]` | The full automated cycle |
| `alpha send-signals [--no-telegram]` | Send what can be traded right now. Records nothing |
| `alpha binance` | Check that Binance can be read from this computer. Exit code 1 if not |
| `alpha report [--out] [--top] [--email]` | Write (and optionally email) the HTML report |
| `alpha validate [--horizons] [--walk-forward]` | Test whether the composite predicts returns |
| `alpha status [--limit]` | Recent ingestion runs |

---

## 19. Deployment

The model runs on an Oracle Cloud machine (Ubuntu 24.04, 1 GB memory,
shared with V5). See [DEPLOYMENT_ORACLE.md](DEPLOYMENT_ORACLE.md)
for how to install it and look after it.

### 19.1 Schedule

| Unit | When (UTC) | Purpose |
|------|------------|---------|
| `alpha-scan.timer` | 00:17, then every 4 hours | Full research cycle, then a local backup |
| `alpha-weekly.timer` | Sunday 18:30 | Report and a copy of all trades, sent to Telegram |
| `alpha-alert@.service` | when either job fails | Tells the owner on Telegram |

GitHub runs `ci.yml` (`ruff`, `shellcheck`, `pytest`) on every push, and
`validate.yml` when started by hand.

### 19.2 State persistence

SQLite at `/var/lib/alpha-engine/alpha_engine.sqlite3`. `alpha backup` takes a
consistent copy with SQLite's online backup and exports all trades to CSV.
`alpha restore-ledger` loads that CSV into an empty ledger and refuses any
other, so two histories can never be merged.

### 19.3 Why it moved

Until 5 November 2026 GitHub Actions ran the schedule and kept the database in
its cache. GitHub disables schedules after 60 days without a commit and
deletes caches unused for 7 days. Both happened. This document used to say a
lost cache "re-backfills automatically"; that is true of prices and false of
trades.

---

## 20. Testing

More than 600 tests. All financial mathematics is pinned to hand-computed
expected values.

| Module | Tests | Focus |
|--------|-------|-------|
| `test_factors.py` | 20 | Per-factor correctness + **no-lookahead invariance for every factor** |
| `test_signals.py` | 16 | Gating, sizing, watchlist semantics, regime silence |
| `test_universe.py` | 14 | Every filter, pair resolution across venue conventions |
| `test_paper.py` | 14 | Next-open fills, cost accounting, exits, dedupe |
| `test_backtest_engine.py` | 11 | No-lookahead, stop-first, fees, time stops |
| `test_performance.py` | 11 | Hand-computed statistics, weekly buckets |
| `test_quality.py` / `test_peg_screen.py` / `test_gates.py` | 27 | Every validator and gate, positive and negative cases |
| `test_scoring.py` | 9 | Composite maths, end-to-end scan |
| `test_notification_policy.py` | 8 | Change detection, digest, alert-fatigue regression |
| `test_backtest_metrics.py` | 7 | Every metric definition |
| `test_regime.py` / `test_notifications.py` | 10 | All three regimes; formatting and degradation |
| `test_migrate.py` / `test_repository.py` / `test_pipeline.py` | 12 | Schema evolution, upserts, full cycle |
| `test_ingestion.py` / `test_walkforward.py` / `test_config.py` | 8 | Mocked providers, leakage-free folds, shipped config validity |
| `test_side.py` / `test_shorts.py` / `test_short_study.py` | 50+ | Short arithmetic, separate books, and a study that finds an edge only when there is one |

| `test_live_price.py` | 30+ | A trade's first day, and the ledger against the backtester on 300 random markets |
| `test_on_demand.py` | 15+ | The same answer as a scan, without leaving a trace |
| `test_binance.py` | 80+ | Reading, failing, wrong coins, funding signs, leverage, and cards word for word |

Notable property tests: factor lookahead invariance; watchlist entries can
never reach the ledger by any path; six cycles in one day produce exactly one
watchlist message; costed results are always worse than frictionless ones.

---

## 21. Complete parameter index

Every value in `config/settings.yaml`.

### market_data
| Parameter | Default | Meaning |
|-----------|---------|---------|
| `timeframes` | `["1d","4h"]` | Timeframes ingested |
| `fetch_limit` | 1000 | Bars per API request |
| `backfill_days.1d` | 1460 | 4 years — spans a full cycle |
| `backfill_days.4h` | 365 | |
| `requests_per_minute` | 50 | Client-side throttle |
| `retry.max_attempts` | 5 | |
| `retry.backoff_base_seconds` | 1.0 | |
| `retry.backoff_max_seconds` | 30.0 | |

### universe
| Parameter | Default | Meaning |
|-----------|---------|---------|
| `min_market_cap_usd` | 100,000,000 | Avoid microcaps |
| `min_daily_volume_usd` | 10,000,000 | Global turnover floor |
| `min_listing_age_days` | 90 | Enforced from stored history |
| `max_rank` | 300 | Top-N by market cap |
| `quote_currencies` | `["USDT","USD"]` | Ordered preference |
| `exclude_stablecoins` / `exclude_wrapped` | true | |
| `blacklist` | 12 symbols | Always excluded |

### data_quality
| Parameter | Default | Meaning |
|-----------|---------|---------|
| `max_gap_bars` | 3 | Missing-bar tolerance |
| `max_abs_log_return` | 0.60 | Outlier definition |
| `staleness_intervals` | 2 | |
| `enforce_ohlc_invariants` | true | |

### backtest (also the platform's single cost model)
| Parameter | Default | Meaning |
|-----------|---------|---------|
| `initial_capital_usd` | 10,000 | |
| `fee_bps_per_side` | 10 | 0.10% taker |
| `slippage_bps` | 5 | Applied against the trader |
| `risk_per_trade_fraction` | 0.01 | |
| `max_position_fraction` | 0.25 | |
| `max_holding_bars` | 30 | Time stop |
| `annualization_days` | 365 | |
| `short_funding_bps_per_day` | 3 | Assumed cost of holding a short |

### walkforward
`train_bars` 500 · `test_bars` 125 · `step_bars` 125

### factors
trend: `sma_short` 20, `sma_mid` 50, `sma_long` 200 ·
momentum: `horizons` [30, 90], `vol_lookback` 30 ·
volume: `short_window` 20, `long_window` 60 ·
volatility: `lookback` 30, `annualization_days` 365 ·
liquidity: `window` 30

### peg_screen
`enabled` true · `lookback_bars` 90 · `max_annualized_vol` 0.15 ·
`peg_band_fraction` 0.02 · `min_bars_within_band` 0.90

### scoring
`timeframe` 1d · `min_history_bars` 210 ·
`weights` trend 0.25, momentum 0.25, volume 0.15, volatility 0.15, liquidity 0.20

### regime
`symbol` BTC · `sma_fast` 50 · `sma_slow` 200

### signals
`warning` text shown on every buy · `top_n` 5 · `min_composite` {bull 70, neutral 80, bear 101} ·
`atr_period` 14 · `stop_atr_mult` 2.0 · `target_risk_reward` 2.0 ·
`regime_confidence_mult` {bull 1.0, neutral 0.85, bear 0.0} ·
`expected_holding_bars` 20 · `watchlist_enabled` true ·
`watchlist_top_n` 5 · `watchlist_min_composite` 70 ·
`watchlist_near_miss_margin` 15

### shorts
`enabled` true · `warning` text shown on every short · `top_n` 5 ·
`min_score` {bull 101, neutral 80, bear 70} · `shared_factors` [liquidity]

### binance
| Parameter | Default | Meaning |
|-----------|---------|---------|
| `enabled` | true | Give recommendations at Binance's prices |
| `spot_url` / `futures_url` | see §5.4c | Public addresses |
| `quote` | USDT | Currency of both markets |
| `timeout_seconds` | 10 | Per request; retries follow `market_data.retry` |
| `unit_prefixes` | 1000, 10000, 1000000, 1M | Bundle names and their sizes |
| `max_price_gap` | 0.05 | Further apart than this, it is taken for another coin |
| `default_funding_hours` | 8 | For contracts Binance does not list separately |
| `maintenance_margin` | 0.05 | Assumed for the leverage warning. Small trades are charged about 0.004 to 0.025 |
| `stop_buffer` | 1.5 | A forced close must be at least this many times as far as the stop |

### liquidity_gate
`enabled` true · `lookback_bars` 30 · `min_adv_usd` 250,000 ·
`max_participation_fraction` 0.01

### concentration
`enabled` true · `lookback_bars` 60 ·
`max_pairwise_correlation` 0.85 · `max_average_correlation` 0.75

### data_gate
`enabled` true · `lookback_bars` 90 · `max_outlier_bars` 2

### risk
`paper_capital_usd` 10,000 · `risk_per_trade_fraction` 0.01 ·
`max_position_fraction` 0.25 · `max_concurrent_positions` 5 ·
`max_total_exposure_fraction` 0.80 · `max_holding_bars` 30 ·
`max_pending_hours` 48

### display
`timezone` Asia/Kolkata · `label` "India time". Messages only; everything is
stored and calculated in UTC.

### strategies.ma_cross
`fast_period` 20 · `slow_period` 50 · `atr_period` 14 ·
`stop_atr_mult` 2.0 · `target_risk_reward` 2.0

---

## Closing statement

This document describes the system as built, including where it falls short of
the system as specified. Five specified modules still do not exist
(`onchain`, `sentiment`, `macro`, `portfolio`, `execution`).

The scoring model is no longer unvalidated *in principle* — `alpha validate`
exists and works — but no verdict has been produced on real ingested history.
Until it has, every signal remains a hypothesis.

The correlated factor set is now measured rather than assumed: trend and
momentum correlate at roughly 0.88 in validation runs, meaning the five-factor
composite has approximately three effective dimensions. That finding is
documented in `AUDIT.md` and stands unresolved by design — reweighting before
the evidence exists would be fitting to noise.

The platform produces research, not recommendations. Nothing it outputs is
financial advice.
