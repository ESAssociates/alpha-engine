# Environment Setup (from zero, Windows)

## 1. Install prerequisites

1. **Python 3.11+** — https://www.python.org/downloads/ (check "Add python.exe to PATH" during install)
2. **Docker Desktop** — https://www.docker.com/products/docker-desktop/ (used for Postgres + Redis; enable WSL2 backend when prompted)
3. **Git** — https://git-scm.com/download/win

Verify in a new terminal:

```powershell
python --version    # 3.11+
docker --version
git --version
```

## 2. Project setup

From the `alpha-engine` folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
```

The defaults in `.env.example` work out of the box:
- no API keys are needed for public OHLCV data (Binance via ccxt)
- CoinGecko free tier works keyless (a free demo key raises rate limits)

## 3. Start infrastructure

```powershell
docker compose up -d postgres redis
```

## 4. Initialize and ingest

```powershell
alpha init-db          # create tables
alpha ingest           # universe sync + OHLCV backfill (first run: ~30-60 min for 4y daily + 1y 4h across the universe)
alpha status           # confirm the run succeeded
```

## 5. Run tests

```powershell
pytest
```

Tests use in-memory SQLite and mocked providers — no Docker, no network.

## Troubleshooting

- **`docker compose` fails** — Docker Desktop must be running (system tray).
- **Rate-limit errors during ingest** — lower `requests_per_minute` in
  `config/settings.yaml`; the run is resumable, just re-run `alpha ingest`.
- **Binance geo-blocked** — set `EXCHANGE_ID=bybit` (or any ccxt id) in `.env`.
- **No Postgres?** — set `DATABASE_URL=sqlite:///data/alpha_engine.sqlite3` in
  `.env`; fine for development, use Postgres for real backfills.
