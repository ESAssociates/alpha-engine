# Running Alpha Engine on the Oracle computer

The model runs every 4 hours on a small Oracle Cloud machine and sends its
results to Telegram. It trades on paper only. It has no exchange login and
cannot place a real order. It reads public prices from Kraken and Binance.

## Install, or install again

Connect to the machine, then paste:

```bash
curl -fsSL https://raw.githubusercontent.com/ESAssociates/alpha-engine/main/deploy/oracle/install.sh | sudo bash
```

It asks for two things: the Telegram bot token, and which chat to use. It can
find the chat for you. The first scan takes 6 to 10 minutes.

Running it again is safe. Settings, trades and prices are kept.

## Looking after it

| Type this on the machine | What it does |
|---|---|
| `sudo alpha-engine signals` | Send what can be traded right now to Telegram. Takes seconds, records nothing |
| `sudo alpha-engine status` | Is it on, when did it last run, what is next |
| `sudo alpha-engine trades` | Every trade, with the profit re-checked |
| `sudo alpha-engine journal` | Every signal, taken or declined, and why |
| `sudo alpha-engine run` | Run a scan now |
| `sudo alpha-engine binance` | Can this machine read Binance's prices? |
| `sudo alpha-engine logs` | The last messages it printed |
| `sudo alpha-engine update` | Get the newest version, only if its tests passed. Waits up to 10 minutes for them |
| `sudo alpha-engine secrets` | Change Telegram, or add the silence alarm |
| `sudo alpha-engine off` / `on` | Pause it, or start it again |
| `sudo alpha-engine uninstall` | Remove it, but keep your trades |

## What protects the trade record

The record was lost once, in November 2026, when it lived only in GitHub's
temporary storage. There are now three copies:

1. The live database, on the machine's own disk.
2. Fourteen daily backups on the same disk, in `/var/lib/alpha-engine/backups`.
3. Every Sunday, a file with all trades is sent to Telegram.

Only the third survives the loss of the whole machine. To start a new machine
from it, copy the newest file there and add its name to the install command:

```bash
curl -fsSL https://raw.githubusercontent.com/ESAssociates/alpha-engine/main/deploy/oracle/install.sh | sudo bash -s -- paper-trades-2027-01-03.csv
```

## The one risk that remains: the machine being switched off

Oracle may stop free machines it considers idle: under 20% processor and
network use for 7 days (Oracle, "Always Free Resources"). This model is busy
for about 5 minutes in every 4 hours, so it counts as idle. Trades are not
lost when that happens, because the disk stays, but the model goes silent.

- **Silence alarm (free, recommended).** Make an account at healthchecks.io,
  add a check with period 4 hours and grace 2 hours, and give its ping
  address to `sudo alpha-engine secrets`. If the pings stop, healthchecks.io
  emails you. Nothing on the machine itself could do this.
- **Upgrading the Oracle account to Pay As You Go.** Oracle's 2023 notice said
  this keeps idle machines from being stopped, with no charge inside the free
  limits. Its current pages do not repeat that promise, and a paid account can
  be billed for anything created beyond the free limits.

To start a stopped machine: Oracle console, Compute, Instances, the machine's
name, Actions, Start. The model catches up by itself.

## Sharing the machine

V5 runs on the same machine, so this model is built to stay out of its way:

- its own user, which cannot read or change anything else
- at most 450 MB of memory, and first to be stopped if memory runs out
- low priority for processor and disk
- the installer refuses to run if less than 450 MB of memory is free, and
  never restarts other services

## How it fits together

| Path | What it is |
|---|---|
| `/opt/alpha-engine` | The program, and its Python |
| `/etc/alpha-engine/alpha.env` | Telegram details, readable only by the model |
| `/var/lib/alpha-engine` | Database, backups, reports |
| `/etc/systemd/system/alpha-*` | The schedule: `alpha-scan.timer`, `alpha-weekly.timer` |

Software versions are fixed in `deploy/requirements.lock`. They are the
versions from the last successful GitHub run, so a new release of some
library cannot break the live model overnight.

GitHub still stores the code and tests every change. It no longer runs the
model. Two copies running would mean two trade records and double messages.

The heavy research report also stays on GitHub (Actions, Validate model, Run
workflow). It would use up this machine's memory and slow V5 down.
