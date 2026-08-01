# Free 24/7 deployment with GitHub Actions

Total cost: ₹0. GitHub runs the scan every 4 hours on their servers; your PC
stays off. This guide takes ~10 minutes.

## 1. Create a GitHub account and private repo

1. Sign up at https://github.com (free).
2. Click **+** (top right) → **New repository**.
3. Name: `alpha-engine`. Visibility: **Private** (your research stays yours).
4. Do NOT initialize with a README — the repo already exists locally.

## 2. Push the code

From the `alpha-engine` folder on your PC (Git must be installed —
https://git-scm.com/download/win):

```powershell
git remote add origin https://github.com/<YOUR_USERNAME>/alpha-engine.git
git push -u origin main
```

Git will open a browser window to sign in the first time.

## 3. Enable the workflows

On the repo page → **Actions** tab → click **"I understand my workflows, go
ahead and enable them"** if prompted. Two workflows exist:

- **CI** — runs lint + tests on every push. Green check = safe code.
- **Scheduled scan** — the free server. Runs every 4 hours automatically.

Test it immediately: Actions → Scheduled scan → **Run workflow**.

## 4. Telegram alerts (optional now, needed for Phase 7)

1. In Telegram, message **@BotFather** → `/newbot` → follow prompts → copy the
   **bot token**.
2. Message your new bot once (say "hi"), then open
   `https://api.telegram.org/bot<TOKEN>/getUpdates` in a browser and copy the
   `"chat":{"id": ...}` number.
3. Repo → **Settings → Secrets and variables → Actions → New repository secret**:
   - `TELEGRAM_BOT_TOKEN` = the token
   - `TELEGRAM_CHAT_ID` = the chat id

With secrets configured, every cycle sends the full output: regime, a
summary line, and one complete trade card per qualified signal. The HTML
research report is attached to every run under Actions → the run →
Artifacts → `research-report`.

## 5. Exchange choice for cloud runs

GitHub's runners are US-based and Binance blocks US IPs, so cloud scans
default to **Kraken**. To change: Settings → Secrets and variables → Actions →
**Variables** tab → new variable `EXCHANGE_ID` (e.g. `coinbase`). Your local
runs still use whatever `.env` says — the two are independent.

## Free-tier budget (private repo: 2,000 Actions minutes/month)

| Item | Estimate |
|------|----------|
| Scan every 4h (~9 min incremental) | ~1,620 min/month |
| CI per push (~3 min) | ~30–90 min/month |
| Headroom | ~300 min |

If the budget gets tight: raise the cron interval to every 6h
(`0 */6 * * *` in `.github/workflows/scan.yml`) — for daily/4h swing
research this loses nothing meaningful.

## How data persists without a server

The SQLite database is stored in the GitHub Actions **cache** between runs,
so each scan only fetches new bars. If the cache is ever evicted (rare —
happens after ~7 days of no runs), the next run simply re-backfills.
Postgres/Docker remain available for local development; the code supports
both through `DATABASE_URL`.
