# Free 24/7 deployment with GitHub Actions

Total cost: ₹0. GitHub runs the scan every 4 hours on their servers; your PC
stays off. This guide takes ~10 minutes.

## Why a dedicated GitHub account

GitHub's free Actions quota (2,000 Linux minutes/month for private repos)
is **per account, shared across all private repos you own**. This project's
4-hourly cycle uses ~1,600-1,800 of them. Running it on an account that
hosts other private projects would starve them, so this project gets its
own free account and its own full quota.

## 1. Create the dedicated account and repo

1. Sign out of GitHub (or use a private browser window).
2. Sign up at https://github.com with a **different email** than your other
   account. Gmail trick: `youraddress+alpha@gmail.com` delivers to the same
   inbox but counts as a distinct address.
3. Once signed in as the new account: **+** → **New repository**.
4. Name `alpha-engine`, visibility **Private**, do NOT add a README.

## 2. Authenticate with a token (avoids account mix-ups)

With two GitHub accounts on one machine, Windows credential caching will
silently reuse the wrong identity — that is what causes
`Permission to X denied to Y` (403) errors. A Personal Access Token scoped
to this repo avoids the ambiguity entirely.

1. Signed in as the NEW account: profile → **Settings** →
   **Developer settings** → **Personal access tokens** →
   **Fine-grained tokens** → **Generate new token**.
2. Repository access: **Only select repositories** → `alpha-engine`.
3. Permissions: **Contents = Read and write**, **Workflows = Read and write**.
4. Generate, then copy the token (shown once).

Clear any stale credential first:

```powershell
cmdkey /list | findstr github          # see if one is cached
cmdkey /delete:LegacyGeneric:target=git:https://github.com
```

## 3. Push the code

From the `alpha-engine` folder (Git required —
https://git-scm.com/download/win). Replace `NEWUSER` and `TOKEN`:

```powershell
git remote set-url origin https://NEWUSER:TOKEN@github.com/NEWUSER/alpha-engine.git
git push -u origin main
```

Verify the identity that actually pushed:

```powershell
git remote -v
git log -1 --format="%an <%ae>"
```

Note: the token sits in `.git/config`, which is local-only and never
pushed. To rotate it later, re-run `git remote set-url` with a new token.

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

## 5. Weekly email report (Gmail)

The weekly workflow emails the full research report every Sunday: regime,
signals, watchlist, paper-trading performance week by week, the ranked
scoreboard, and the audit trail of every exclusion.

Gmail requires an **App Password** — your normal password will not work:

1. Enable 2-Step Verification at https://myaccount.google.com/security
2. Same page → **App passwords** → create one named "alpha-engine"
3. Copy the 16-character password (spaces don't matter)

Add these repo secrets (Settings → Secrets and variables → Actions):

| Secret | Value |
|--------|-------|
| `SMTP_HOST` | `smtp.gmail.com` |
| `SMTP_PORT` | `465` |
| `SMTP_USER` | your Gmail address |
| `SMTP_PASSWORD` | the 16-character App Password |
| `EMAIL_TO` | where to send the report |

Test it immediately: Actions → **Weekly report** → Run workflow.

To change cadence, edit the cron in `.github/workflows/weekly-report.yml`
(`30 18 * * 0` = Sundays 18:30 UTC; `30 18 * * *` would be daily).

Locally: `alpha report --email` after filling the same values in `.env`.

## 6. Exchange choice for cloud runs

GitHub's runners are US-based and Binance blocks US IPs, so cloud scans
default to **Kraken**. To change: Settings → Secrets and variables → Actions →
**Variables** tab → new variable `EXCHANGE_ID` (e.g. `coinbase`). Your local
runs still use whatever `.env` says — the two are independent.

## Free-tier budget (this account's own 2,000 Actions minutes/month)

| Item | Estimate |
|------|----------|
| Scan every 4h (~9 min incremental) | ~1,620 min/month |
| CI per push (~3 min) | ~30–90 min/month |
| Headroom | ~300 min |

If the budget gets tight: raise the cron interval to every 6h or 12h
(`17 */6 * * *` or `17 */12 * * *` in `.github/workflows/scan.yml`) — for
daily/4h swing research this loses nothing meaningful, since signals form
on completed daily closes.

Check usage anytime: Settings → Billing and plans → Plans and usage →
Actions minutes.

## How data persists without a server

The SQLite database is stored in the GitHub Actions **cache** between runs,
so each scan only fetches new bars. If the cache is ever evicted (rare —
happens after ~7 days of no runs), the next run simply re-backfills.
Postgres/Docker remain available for local development; the code supports
both through `DATABASE_URL`.
