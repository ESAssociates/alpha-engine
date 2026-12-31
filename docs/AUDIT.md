# Alpha Engine — Independent Audit

**Original audit:** 2026-08-27, commit `951a260`
**Remediation completed:** 2026-08-30, commit `6a5d142` onward
**Scope:** Full codebase — now 5,600+ lines of source, 3,000+ lines of tests,
205 tests
**Auditor stance:** Adversarial. The purpose is to find what is wrong, not to
confirm what is right.

---

## Remediation status

| ID | Finding | Status |
|----|---------|--------|
| C-1 | Scoring model never backtested | **Resolved** — `alpha validate` runs IC, bucket, and walk-forward tests |
| C-2 | Factor independence assumed | **Resolved** — measured; see finding below |
| C-3 | Notification state committed before delivery | **Resolved** |
| H-1 | Weights are unvalidated priors | **Measurable** — tooling exists; evidence still needs live data |
| H-2 | Volatility direction untested | **Measurable** — per-factor IC now reports it |
| H-3 | Survivorship bias latent | **Reduced** — deactivated assets included; residual limit documented |
| H-4 | Regime gate unvalidated | **Measurable** — regime-bucketed results in the backtest |
| H-5 | Pending signals never expire | **Resolved** |
| H-6 | Invalid fills counted as losses | **Resolved** |
| M-3 | No correlation/concentration control | **Resolved** |
| L-1, L-2, L-4, L-5 | Dead code, no mypy, dead schema, missing index | **Resolved** |
| M-4 | Long-only | **On trial** — shorts run on paper since 2026-12-31, in their own book |
| M-1, M-2, M-6, M-7, M-8 | Single venue, missing modules, unused 4h, scheduler drops, snapshots unread | **Open** — see below |

**Two findings that measurement has now answered, and the answers are not
comfortable:**

> **C-2 confirmed.** Trend and momentum correlate at **0.88** on synthetic
> validation data. They carry 50% of the composite weight between them. The
> model has roughly three effective dimensions, not five.

> **H-2 partially confirmed.** In the same run, volatility carried the
> *highest* per-factor IC while trend carried among the lowest. The factor
> most likely to be selecting non-crypto assets is doing the most work. This
> needs confirming on real data before any conclusion is drawn.

---

## Short selling, and the first test on unseen prices — 2026-12-31

**Data.** Daily Kraken prices for 95 coins, scored on 546 days from 3 July
2025 to 30 December 2026. AR, BNB, HBAR, HYPE and PUMP are missing. DOGE,
SHIB, PEPE, BONK, FLOKI, MOG and SEI stop between August and November 2026.
Only coins that still trade today are included, which flatters buys and works
against shorts.

### The buy rule failed the test it was promised

The parameters were frozen on 30 August. This is the one test on later prices.

| 30 Aug to 30 Dec 2026 | Buys | Winners | Per trade |
|---|---|---|---|
| The model as it runs | 48 | 23% | **-0.43R** |
| The model without the market filter | 80 | 24% | -0.40R |
| Random coins, same market filter | about 99 | | -0.31R |

It did better than only 11 of 100 random portfolios. The live record agrees: 1
win in the last 17 trades. Four months is a short time and the market turned
in the middle of it, but nothing here supports trusting the buy signals.

### Shorting: every version that was tried

In a falling or mixed market, with the buy rule's own stop, target and time
limit, after fees, slippage and 3 bps a day of funding. "Range" redraws whole
weeks, because shorts opened in one week win or lose together.

| # | Rule | Shorts | Winners | Per short | Range |
|---|---|---|---|---|---|
| 1 | Lowest composite scores, any coin | 216 | 44% | +0.02R | -0.19 to +0.22 |
| 2 | The same, after the live liquidity gate | 16 | 44% | +0.19R | -0.40 to +0.87 |
| 3 | Lowest composite scores among coins that pass the gate | 30 | 63% | +0.80R | +0.31 to +1.24 |
| 4 | **Used:** reversed score, but liquidity still counts in favour | 95 | 57% | +0.30R | +0.03 to +0.57 |

Version 1 was fixed before any result was seen, and it is worth nothing: random
shorts did better half the time. The replay of the live code then showed why it
could not work here anyway. Nine in ten of the five weakest coins were too thin
to trade, because being thin lowers the score. Version 4 removes that. It is not
the version with the best number. It was preferred to version 3 because it has
three times the trades and because version 3 still ranks a thin coin as a better
short than a liquid one.

What speaks for version 4: random shorts earned +0.02R and none of 200 random
portfolios beat it; the coins it likes least earned nothing; all twelve
stop-and-target shapes were positive; it survives doubled costs (+0.23R) and
entering a day later (+0.27R).

What speaks against it: it is the fourth attempt on the same data; 88 of its 95
shorts come from one falling market; two thirds of the profit came from January
2026 alone, and without that month it earned +0.12R with a range that includes
zero.

**The live code, replayed.** The real pipeline was run one day at a time from 16
November 2025 to 30 December 2026 with only the clock faked. With the live limit
of five positions and the correlation gate, the short book closed 60 trades, 48%
winners, +$1,423 on $10,000, with a largest fall of 5%. The buy book closed 40
trades, 28% winners, -$873, and was identical with shorts on and off. Every short
was recomputed from raw prices by separate code: 64 of 64 matched to the cent,
and one was correctly refused because its target fell below zero.

**Conclusion.** Shorting is a lead worth recording on paper. It is not evidence
for using money, and the limits above are now frozen.

### Trades now begin at the live price

Until now a paper trade began at the next daily open after its message, up to a
day later. The backtest begins it right after the close it was chosen from, so
the live record was not quite testing the tested rule, and the price on a card
was hours old. From the evening of 31 December 2026 a trade begins at once, at
the live price on its card. `started_at` tells the two kinds apart.

This is not an improvement in results and must not be read as one. Replayed
over the same 13 months, the shorts earned +$1,413 (before: +$1,423) and the buys
-$1,167 (before: -$873). What it changes is that the record can now be followed
by a person, and that it matches the backtest: on 300 random markets both
produced the same trade every time.

The danger in it is the first day, where a daily candle includes prices from
before the trade began. Those are separated with the 4-hour candles, which added
up exactly to the daily candle on all 474 real coin-days checked. All 111
replayed trades were recomputed by separate code without a difference.

### Recommendations for Binance, spot and futures

The owner trades on Binance and asked for spot and futures separately. Each
recommendation is now given twice, at Binance's own prices. This changes how a
trade is shown, not how it is found, and it adds no evidence for any of them:
the buy rule still lost money on unseen prices, and shorting is still a test. So
buy cards now carry a warning as well.

**One rule did change.** A short needs a futures contract, so coins without one
on Binance are skipped before the five places are given out. Nobody can say from
here which contracts existed on which past day, so the question asked was more
general: does the short result survive losing coins at random?

| Coins kept | Shorts | Per short | Worst of 150 draws |
|---|---|---|---|
| All 95 | 95 | +0.30R | |
| 90% | 89 | +0.28R | +0.16R |
| 80% | 80 | +0.28R | +0.13R |
| 50% | 52 | +0.26R | -0.04R |

It does. All draws come from the same falling market, so this shows only that
the result does not hang on a few coins.

**The record is undisturbed.** The live code was replayed over 410 days with
Binance's prices set up to 0.4% away from Kraken's. All 111 paper trades were
identical to those without Binance. The numbers on all 111 cards were read back
by separate code: every stop and target was on the right side and at the right
distance.

**What is not known.**

- Binance could not be reached from where this was built, so the reader follows
  its documentation. The first real reading was on the live machine, on 31
  December 2026 at 19:29 India time: 541 spot coins and 517 futures contracts,
  with smallest orders of $50.95 for BTC and $21.33 for ETH. `alpha binance`
  repeats the check.
- The paper record assumes that a short pays 0.03% a day in funding. The real
  rate is now shown on the card but not charged to the record. When it is much
  higher, the record is too kind.
- A long on futures pays funding that the record of buys does not include.
- Binance's real maintenance margin needs a login to read, so the leverage
  warning assumes 5%.

## Outage and live record — 2026-12-30

**What happened.** The last scan ran on 5 November. GitHub then paused the schedule after 60 days without a commit, then deleted the
cache that held the database. All 30 trades were recovered from the log of the
last run; the detailed journal of 1,035 declined signals was not.

**Found while recovering, now fixed:**

| Problem | Effect | Fix |
|---------|--------|-----|
| Prices were fetched only for coins in the current universe | A coin that crashed out of the universe while held was never priced again, so its losing trade never closed | Held coins are always priced |
| "Every download failed" was recorded as success | The model could trade on old prices without saying so | Recorded as failure, and announced |
| Errors from Telegram contained the bot token | Hidden by GitHub, plain text in an ordinary log | Removed from all messages |
| Prices shown with four decimals | PEPE's entry, stop and target all read 0.0000 | Four significant digits |
| The trade record existed in one place | Lost with the cache | Daily backups, weekly copy off the machine |

**The live record so far.** Five trades were unfinished when the model
stopped. Replayed through the same code on Kraken prices, all five hit their
stops by 14 November.

| Period | Closed | Wins | Result |
|--------|--------|------|--------|
| 20 Aug to 29 Sep | 12 | 10 | +$1,681.79 |
| 30 Sep to 3 Nov | 12 | 1 | -$856.27 |
| Unfinished, resolved afterwards | 5 | 0 | -$500.31 |
| **All** | **29** | **11 (38%)** | **+$325.21, +0.08R per trade** |

The gains came while Bitcoin rose from 64,700 to 86,600; the losses came after
it turned. That is what following the market looks like, not what choosing
well looks like, and it agrees with the backtest finding that selection is not
statistically established. Five trades held during a fall are close to one
bet, so 29 trades are far fewer than 29 independent observations.

This is also the first data the research never saw. Prices from 30 August
onward were not used in any of the eight validation runs. That test has now
been done; see the section above.

## Empirical verdict — 2026-08-30

`alpha validate` was run against 749 dates × 144 assets of real ingested
history (2024-08-11 → 2026-08-29, median universe breadth 94). The results
are recorded here because they are the first real evidence the platform has
produced about itself.

### The headline numbers

| Horizon | Dates | Mean IC | t-stat | Verdict |
|---------|-------|---------|--------|---------|
| 5 bars | 535 | 0.0115 | 1.44 | no detectable signal |
| 20 bars | 520 | 0.0182 | 2.89 | weak positive |
| 60 bars | 480 | 0.0310 | 5.24 | weak positive |

### Why the headline is not the finding

**The bucket ladder is not monotone at any horizon.** At h=20 the top
quintile *underperforms* the bottom (−0.20%). At h=60 the fourth bucket beats
the fifth. A model that genuinely ranked assets by expected return would
produce an ordered ladder. This one does not, which means the positive IC is
not coming from a usable ordering.

**Four of five factors contribute nothing.**

| Factor | IC | Weight | Contribution |
|--------|-----|--------|--------------|
| volatility | **+0.110** | 0.15 | carries the entire signal |
| volume | −0.018 | 0.15 | negative |
| liquidity | −0.017 | 0.20 | negative |
| trend | −0.001 | 0.25 | nothing |
| momentum | −0.000 | 0.25 | nothing |

Trend and momentum have literally zero predictive content over this period
and carry **half the composite weight**. Finding H-1 (weights are unvalidated
priors) is confirmed with evidence: the weighting is demonstrably misallocated.

**C-2 confirmed on real data.** Trend/momentum correlation: **0.73**.

**Zero out-of-sample trades.** The single walk-forward fold
(2025-12-24 → 2026-04-27) produced no entries — the bear gate blocked
everything. The entry rules remain entirely untested out-of-sample.

### The interpretation that matters

The sample is a predominantly falling market: 291 bear days against 181 bull,
and **every** 60-day return quintile is negative (−3.74% to −0.53%). In a
falling market, low-volatility assets outperform mechanically because they
decline less.

So volatility's +0.110 IC is very likely **short beta wearing the costume of
alpha** — a directional bet on the market, not a cross-sectional edge. It
would reverse when the market turns. This also explains the PAXG (tokenized
gold) result: gold ranked first because gold is calm, in a period when calm
won.

**The obvious response — reweight toward volatility — is precisely the wrong
move.** It would fit the model to the market regime of 2024–26.

`alpha validate` now includes a regime-conditional section that tests this
directly. Two diagnostics, catching different things:

- **Regime split** — the decisive test. Market exposure is *multiplicative*
  (`return = beta x market`), so a low-volatility factor wins in bear and
  loses in bull. The sign flip is the fingerprint.
- **Demeaned IC** — removes *additive* common shocks only. It provably
  **cannot** remove multiplicative beta, since `(beta_i − beta_mean) x market`
  preserves the cross-sectional ordering. This limitation is documented in
  code and pinned by `test_demeaning_cannot_remove_multiplicative_beta`, so
  the diagnostic is never over-trusted.

### Second run — hypothesis rejected, and a bug in my own diagnostic

The regime-conditional run returned:

| Factor | Overall | Bull | Neutral | Bear |
|--------|---------|------|---------|------|
| volatility | +0.110 | **+0.203** | +0.092 | +0.057 |

**The short-beta hypothesis is rejected.** Volatility is positive in all
three regimes and *strongest in bull* — the opposite of the predicted
pattern. This is consistent with the low-volatility anomaly documented in
equity markets, apparently present in crypto. It is not a market-timing
artefact.

**A void diagnostic was shipped and has been removed.** The "market-neutral"
column reported values identical to the raw IC for every factor — not
coincidence but proof. Spearman correlation uses ranks only, so subtracting a
per-date constant from every asset cannot reorder that date's cross-section.
The demeaned IC was *guaranteed* to equal the raw IC for any input. It looked
informative and carried nothing.

Replaced by `beta_residual_returns`: a trailing per-asset regression on the
market gives a point-in-time beta, and the residual forward return is
`fwd_i - beta_i x fwd_market`. That genuinely strips multiplicative exposure.
The identity is pinned by `test_demeaning_cannot_change_a_rank_correlation`
so the mistake is not repeated.

### The gate may be inverted — H-4 escalated

```
mean forward return by regime (h=20): bull -2.15%  neutral -0.06%  bear +0.54%
```

Periods labelled **bull** — the only ones where the gate permits trading —
were followed by the *worst* 20-day returns. Periods labelled **bear**, where
it forbids everything, were followed by the *best*. That is the signature of a
lagging indicator: a 50/200-SMA crossover confirms a trend only after much of
the move has happened, so "bull" arrives near exhaustion and "bear" near
capitulation.

The gate is the most consequential rule in the platform — it blocked every
signal for weeks and produced zero trades in the only walk-forward fold (125
days, all bear). If it is inverted, it has not been protecting anything.

`alpha_engine/research/gate_analysis.py` now measures this directly, comparing
gate **ON / OFF / INVERTED** on identical data via both forward-return
statistics and pooled trade simulation with real costs.

**This is not a recommendation to invert the gate.** One two-year sample,
predominantly falling, on a single venue is grounds for measuring a risk
control — not for reversing one.

### Standing conclusion

**The composite as specified has no demonstrated edge, and no capital should
follow it.** The paper ledger should continue running — it costs nothing and
accumulates the live record — but the model requires rebuilding on evidence,
not reweighting.

### Third run — beta residuals: the composite is largely an artefact

With multiplicative exposure genuinely stripped (trailing 120-bar per-asset
beta against BTC, `residual = fwd_i - beta_i x fwd_market`):

| Series | Raw IC | Residual IC | Retention |
|--------|--------|-------------|-----------|
| composite | +0.018 | +0.005 | **25%** |
| volatility | +0.110 | +0.093 | **85%** |

Retention below the 0.35 threshold marks a factor as a beta artefact. The
**composite fails; volatility survives**. Whatever the five-factor blend adds
on top of volatility is mostly market exposure dressed as selection.

### Fourth run — the gate is inverted, and a better candidate exists

`regime_candidates.py` scored five definitions on the only property that
matters — do the periods labelled bull actually precede better returns?

| Candidate | Separation (bull − bear, h=20) |
|-----------|-------------------------------|
| price_vs_50 | **+3.15%** |
| always_bull (control) | n/a — never gates |
| sma_50_200 (**shipped**) | **−2.57%** |

The shipped 50/200 crossover labelled bull before −2.20% and bear before
+0.37%. It is not a weak filter; it is a filter pointing the wrong way. It
remains in production unchanged, because reversing a risk control on one
falling two-year sample would be exactly the overfitting this document warns
against. It is now documented as a known defect rather than a safeguard.

### A misdiagnosis worth recording

Walk-forward folds returned zero trades. I attributed this to the bear gate
twice, and the all-bear regime mix in the fold appeared to confirm it. The
actual cause was mine: `run_composite_backtest` required `min_history_bars`
(210) *within* each sliced fold, and folds are ~93 bars by construction, so
every asset was skipped regardless of the gate. The regime evidence I read as
corroboration was output I had generated myself.

Fixed in `portfolio_backtest.py` — eligibility already lives in the panel as
NaN scores, so the slice length must not be re-checked. Pinned by
`test_short_window_still_produces_trades`.

### Fifth run — the finding that undermines the premise

With the gate disabled so weighting was the only variable, four weightings
were compared out of sample across four walk-forward folds:

| Arm | OOS expectancy | Trades | Folds positive |
|-----|---------------|--------|----------------|
| volatility-heavy | +0.13R | ~240 | 3/4 |
| current (shipped) | +0.18R | ~240 | 3/4 |
| **momentum (zero-signal control)** | **+0.17R** | 238 | **4/4** |

The control has *no measured IC at all* and matched the best weighting.
Verdict recorded by the tool: differences are noise; no reweighting is
justified. Volatility's 14× IC advantage bought nothing in R-multiples.

### The random-selection control

If a factor with zero IC trades as well as the model, the natural next
question is whether *any* selection matters. `weighting_study.py` now runs
three seeded arms (`random_1..3`) whose scores are uniform random numbers
drawn over **exactly** the panel's opportunity set — same dates, same eligible
assets, same gates, same costs — so the only thing removed is information.

`_verdict()` checks these first. If the best real weighting fails to beat the
best random arm, the tool says so in plain language:

> RANDOM SELECTION MATCHES THE MODEL ... the ranking is not contributing —
> whatever expectancy exists comes from the trade structure (stop distance,
> reward-to-risk, exits), not from choosing assets.

Random arms with fewer than 30 trades are excluded from the comparison, so a
thin control cannot decide the verdict.

This test is designed to embarrass the platform. That is the point: a ~+0.15R
expectancy from a 1R stop, 2R target and ~43% win rate is what the *risk
framework* produces, and it would be produced whether or not the scoring
engine exists. Establishing which of the two earns the money is the most
valuable thing this codebase can currently tell its owner.

### Sixth run — the control answered, and it contradicted my expectation

| Arm | Trades | Win | Exp R | Total R | OOS IC | +folds |
|-----|--------|-----|-------|---------|--------|--------|
| current (shipped) | 210 | 46% | **+0.18** | +37.0 | +0.026 | 3/4 |
| momentum (zero-IC control) | 238 | 45% | +0.17 | +41.6 | +0.008 | 4/4 |
| volatility | 160 | 41% | +0.13 | +20.6 | **+0.115** | 3/4 |
| equal | 218 | 43% | +0.11 | +23.3 | +0.034 | 2/4 |
| **random_2** | 1046 | 38% | +0.04 | +40.4 | −0.004 | 2/4 |
| **random_3** | 1018 | 38% | +0.03 | +27.0 | −0.003 | 2/4 |
| **random_1** | 1007 | 37% | −0.01 | −11.3 | −0.005 | 2/4 |

**I predicted random would match the model. It did not.** Every real
weighting beat every random arm, by roughly +0.14R. Win rate separates
cleanly: 43–46% for real selection against 37–38% for random, on a 1R/2R
structure whose breakeven is ~33%. Random selection is barely above
breakeven; real selection is clearly above it.

So the two questions have **opposite answers**:

- **Does weighting matter?** No. current +0.18R and momentum +0.17R are
  indistinguishable. No reweighting is justified.
- **Does selection matter?** Yes. ~+0.14R over chance on identical dates,
  assets, gates and costs.

**IC is measuring the wrong thing.** Volatility has 14× the IC of momentum
and the *worst* expectancy of the four. Momentum has an IC of 0.008 and the
most consistent record (4/4 folds). Rank correlation across the whole
cross-section at a fixed horizon is simply not the question a stop-and-target
strategy asks — it trades only the top of the distribution, exits on a price
condition, and holds for a variable period. The non-monotone bucket ladder
said the same thing earlier and I under-weighted it.

**Three caveats that keep this from being good news yet.**

1. **The trade counts are not matched.** Random arms opened ~1,020 trades
   against ~210. Random scores re-randomise every bar, so an asset re-qualifies
   constantly, while real scores are persistent. Comparing expectancy across a
   5× difference in sample and turnover is not clean.
2. **The margin is not significant.** With ~210 trades and R-multiple
   dispersion near 1.3, the standard error on expectancy is ≈0.09R. A +0.14R
   gap is ≈1.5 standard errors, on overlapping and correlated trades. It is a
   point estimate pointing the right way, not a demonstrated edge.
3. **Total R tells a different story from expectancy.** random_2 earned
   +40.4R — as much as momentum's +41.6R — by taking five times the trades.
   Selection improves return *per unit of risk deployed*, not gross return.

`_verdict()` now reports both findings; previously the selection result was
silently skipped whenever the weighting arms tied.

### Closing the two open caveats — what was built next

Two things were wrong with the sixth run's evidence, and both are now
addressed in code rather than in prose.

**1. Turnover-matched controls.** The random arms opened ~1,020 trades to the
real arms' ~210, because uniform random scores have no memory and re-qualify
an asset every bar. Comparing expectancy across a 5× difference in turnover is
not a comparison. Two surrogates now sit alongside the churning one:

| Arm | What it preserves | What it removes |
|-----|-------------------|-----------------|
| `random_*` | nothing | information *and* memory — churns |
| `persist_random_*` | lag-1 autocorrelation of the real composite | **information only** |
| `stale_*` | everything: distribution, persistence, factor structure | **timeliness only** |

`persist_random_*` simulates an AR(1) path per asset with phi calibrated to
the real composite, then percentile-ranks it per date exactly as real scores
are built. Zero information by construction, matched turnover by design — the
fair coin flip. The report now prints a `rho` column so a reader can verify
the match rather than take it on trust.

`stale_*` shifts the real composite **backward** 60 bars. The shift is
strictly backward; a forward shift would leak the future and flatter the
control. It answers a question the random arms cannot: is the signal's value
in *when* it fires? If a two-month-old ranking trades as well as today's, the
four-hourly scan is theatre and the whole cadence is unjustified.

`_verdict()` now answers three questions in order of importance — does
selection beat a matched coin flip, is the signal timely, does the weighting
matter — because the 2026-08-30 run showed those can have different answers
and reporting only the last one buried the others.

**2. The trade-structure sweep.** `structure_study.py` sweeps `stop_atr_mult`
× `target_risk_reward` over identical entries across the same walk-forward
folds. The shipped 2.0 ATR / 2.0 R:R was a reasonable default that had never
been measured — precisely the unexamined prior this platform exists to refuse.

The module is deliberately built not to answer "which cell wins?", because
with ~200 trades per cell and a standard error near 0.09R, a twelve-cell grid
manufactures a winner by chance nearly every time. It reports instead:

- **fraction of cells profitable** — robustness across the grid is the
  evidence. A single profitable cell among losers is noise however good it
  looks, and the verdict says so in those words.
- **spread between best and worst** — a flat grid means structure is a
  property of the framework, not of a setting.
- **edge over breakeven** — a geometry needs a `1/(1+rr)` win rate to make
  nothing at all. A 60% win rate at 1.5 R:R is worse than 40% at 3.0, and
  reading win rates against zero instead of against breakeven is how people
  talk themselves into bad structures.
- **R per 100 bars held** — a wider stop earns the same R while holding the
  position longer, and raw expectancy hides that cost entirely.

The verdict describes the grid's shape *before* naming any leader, and when a
leader beats the shipped values it says explicitly that this is a hypothesis
for a later out-of-sample period, **not a value to change now**.

### Eighth run — the decomposition, and what is actually established

**Weighting arms with matched controls (4 folds, gate off):**

| Arm | Trades | Win | Exp R | rho | +folds |
|-----|--------|-----|-------|-----|--------|
| current | 210 | 46% | +0.18 | 0.93 | 3/4 |
| momentum | 238 | 45% | +0.17 | 0.93 | 4/4 |
| volatility | 160 | 41% | +0.13 | 0.95 | 3/4 |
| equal | 218 | 43% | +0.11 | 0.94 | 2/4 |
| persist_random_1 | 410 | 40% | +0.07 | 0.89 | 3/4 |
| persist_random_2 | 382 | 38% | +0.04 | 0.89 | 2/4 |
| random_2 (churns) | 1046 | 38% | +0.04 | 0.00 | 2/4 |
| **stale_60** | 196 | 39% | **−0.04** | 0.93 | 3/4 |

**The decomposition this supports:**

| Component | Contribution | Established? |
|-----------|-------------|--------------|
| market drift in the test window | ~+0.05R | yes — random longs earn it |
| selection | ~+0.10R | **no — t ≈ 0.9** |
| choice of weights | ~0.00R | no effect found |
| choice of geometry | ~0.00R | no effect found |

**Selection is NOT statistically established.** Against the fair control the
margin is +0.10R (+0.18 vs +0.07). With ~210 and ~410 trades and R dispersion
near 1.3, the standard error of that difference is ≈0.11R, so t ≈ 0.9 on
overlapping, correlated trades. The earlier +0.14R against the churning
control was flattered by a control that was too weak.

**Random long entries make money, and that is explained, not alarming.**
Bear-labelled periods preceded +0.54% mean 20-day returns, so the test window
carried mild positive drift. A random long with a stop and a target harvests
it. This is the baseline every real arm must be measured against — and it is
why +0.18R on its own means nothing.

**stale_60 is not a null and must not be read as one.** The real composite,
60 bars late, earns −0.04R — worse than pure noise (+0.04R). A stale
trend/momentum score is *actively wrong* at this horizon, which is evidence of
mean reversion, not evidence that the live signal is good. The +0.22R gap
between `current` and `stale_60` therefore overstates selection's value. The
honest comparison remains `persist_random`, at +0.10R and t ≈ 0.9.

The one thing stale_60 does establish: **the scan cadence is justified**. A
two-month-old ranking is not merely weaker, it loses money.

**Turnover matching was still imperfect and has been fixed.** The matched
control opened 410 trades against 210 because phi was calibrated on lag 1: for
an AR(1), rho(k) = phi**k, so 0.93 decays to 0.23 over 20 bars while real
scores stay far stickier. `effective_phi` now calibrates as
`rho(20) ** (1/20)`, on score paths only — never on returns or outcomes — so
the null's turnover is matched without tuning its performance.

### The structure sweep — the most robust result the platform has produced

| | R:R 1.5 | R:R 2.0 | R:R 3.0 |
|---|---|---|---|
| **stop 1.5** | +0.09 | +0.18 | +0.23 |
| **stop 2.0** | +0.14 | **+0.18** (shipped) | +0.25 |
| **stop 2.5** | +0.14 | +0.21 | +0.23 |
| **stop 3.0** | +0.18 | +0.20 | +0.16 |

**12 of 12 geometries profitable. Spread 0.16R — inside noise.** Every cell
beat its own arithmetic breakeven, by +7.2% to +18.0% of win rate. The
expectancy is a property of the stop-and-target framework, not of any setting,
and the shipped 2.0/2.0 is within one standard error of the best cell. There
is no case for changing it.

**One consistent pattern across the grid:** edge over breakeven rises with
reward-to-risk in every stop row (~+9% at 1.5 R:R, ~+12% at 2.0, ~+16% at
3.0). Winners run further than the geometry needs them to. Meanwhile *return
per unit of exposure* favours tight stops (1.5/3.0 gives +2.28R per 100 bars
against 3.0/3.0's +0.86), because a wide stop earns the same R while holding
capital far longer.

**A correction to my own metric.** `edge_over_breakeven` uses
`1/(1+rr)`, which is exact only when every trade ends at the stop or the
target. Time and signal exits produce intermediate outcomes, so the figure is
a diagnostic, not an identity. It is directionally right and should not be
quoted as precise.

### The risk that now dominates: researcher degrees of freedom

Eight validation runs have now been executed against the **same** 749 dates.
Across them I have chosen the fold sizing, chosen to disable the gate, chosen
the weighting hypotheses, chosen the grid, and chosen which controls to build.
None of those choices was fitted to returns by an optimiser — but they were
made by someone who had already seen the results, which is the same thing
happening more slowly.

This is now a larger threat to the conclusions than any single bug. The
appropriate responses, in order of value:

1. **Freeze the research parameters** and let the paper ledger accumulate
   genuinely unseen data. This costs nothing but time, and time is the only
   thing that produces a clean sample.
2. **Test on a different venue or a wider universe** as a pseudo-out-of-sample
   before trusting anything above.
3. **Stop adding studies to this dataset.** Every further test raises the
   chance that something looks significant by accident.

### Standing conclusion (updated)

**No capital should follow this model** — but the reason has narrowed again. The
ranking is *not* decoration: it beats a coin flip on the same opportunity set
by ~+0.14R, on an unmatched sample and at ~1.5 standard errors. What remains
unsupported is the *five-factor composite specifically*, since a single
zero-IC factor does just as well. The next tests are trade structure (stop
multiple, reward-to-risk, exits) and a trade-count-matched selection control.
The paper ledger continues to run at zero cost.

---

## Executive summary (revised)

The platform was **well-engineered infrastructure wrapped around an
unvalidated model.** The infrastructure remains strong; the model is now
*testable*, which is the necessary precondition to being trustworthy.

What changed: `alpha validate` reconstructs what the model would have said on
every historical date and subjects it to three independent tests. The
correctness defects that made live output misleading — costless paper trading,
lookahead fills, non-events counted as losses, suppressed alerts — are fixed.

What has not changed: **no verdict has been reached.** The tooling exists; the
evidence does not, because the answer depends on your real ingested history,
not on synthetic smoke tests. Running `alpha validate` will produce that
answer.

**Verdict: safe to run, honest about itself, verdict pending.**

---

## Severity definitions

| Level | Meaning |
|-------|---------|
| **Critical** | Produces materially misleading output, or invalidates conclusions drawn from the system |
| **High** | Structural weakness that will distort results as the system is used |
| **Medium** | Real limitation with bounded impact, or a gap versus stated requirements |
| **Low** | Housekeeping, robustness, or future-proofing |

---

## Critical findings

### C-1. The scoring model has never been backtested

**Evidence:** `grep -rn "composite" alpha_engine/backtesting/` returns nothing.
The `Backtester` accepts any `Strategy`, but the only implementation is
`MovingAverageCrossStrategy`. No code path connects `ScoringEngine` output to
historical simulation.

**Why this matters:** Every signal the system emits is a hypothesis presented
with the confidence of a conclusion. There is no evidence that composite 85
outperforms composite 65, that the ranking has any forward information, or
that the strategy would have made money in any historical period.

**Against the brief:** The founding requirement states *"Every feature must be
backtestable"* and *"Never recommend anything without evidence."* The feature
*is* backtestable; it simply has not been backtested. This is the single
largest gap between the system as specified and the system as built.

**Remediation:** Implement `CompositeScoreStrategy` conforming to the existing
`Strategy` interface, reconstruct the universe point-in-time (see H-3), and run
walk-forward validation using the existing `walkforward_windows` splitter.

---

### C-2. Factor independence is assumed, not established

**Evidence:** All five factors in `price_factors.py` derive from the same
OHLCV series. `TrendFactor` compares price to three SMAs; `MomentumFactor`
computes multi-horizon return divided by realized volatility. Both are
monotone transformations of recent price direction and will correlate
strongly — a plausible range is 0.7–0.9, though this has not been measured.
Combined weight: **0.50**.

**Why this matters:** The composite is presented as a five-dimensional
multi-factor model. In effective terms it is closer to two or three
dimensions, with price direction carrying roughly half the weight. A user
reading "trend 91, momentum 95" may believe two independent sources of
evidence agree, when they may be one source counted twice.

**Against the brief:** *"Every factor should produce an independent score."*

**Remediation:** Compute the empirical correlation matrix across the scored
universe from `ScoreSnapshot` history. Where |ρ| > 0.7, either orthogonalize
(residualize momentum on trend) or collapse into a single factor with
combined weight.

---

### C-3. Notification state is committed before delivery is confirmed

**Evidence:** `notifications/policy.py::should_send_watchlist` calls
`session.commit()` on the fingerprint and digest date *before* returning, and
the caller in `pipeline.py` only afterwards attempts `send_many`.

**Why this matters:** If Telegram is unreachable, the state records the
message as delivered. The watchlist is then suppressed as "unchanged" until
the next calendar day, silently swallowing the content. This defect was
introduced in commit `951a260` — by the change intended to make silence
unambiguous.

**Remediation:** Split the decision from the commit. Return the decision and
the new state, and persist only after `send_many` reports success.

---

## High findings

### H-1. Composite weights are unvalidated priors

`scoring.weights` (0.25 / 0.25 / 0.15 / 0.15 / 0.20) were chosen by judgment
during construction. No sensitivity analysis, no optimization, no
out-of-sample check. They are documented as configurable, which is correct,
but a reader may reasonably assume they were derived rather than assumed.

### H-2. The volatility factor's direction is an untested assumption

`VolatilityFactor.higher_is_better = False` — calmer assets score higher. The
justification (better risk-adjusted entry) is defensible but unverified. In
crypto, low realized volatility frequently indicates a declining or abandoned
asset rather than a stable one.

**Observed consequence:** On 2026-08-26 the top-ranked "crypto opportunity"
was **PAXG (tokenized gold)** at maximum position size, ranking first largely
on a volatility score of 91–93. The system produced a flight-to-safety
allocation that nothing in its design intended. That may be a happy accident;
it is not a designed behaviour, and undesigned behaviour in a risk system is
a defect regardless of its sign.

### H-3. Survivorship bias is latent in the scoring path

`ScoringEngine.scan` iterates `get_active_assets(session)` — only assets
currently in the universe. Delisted assets retain history (correct), but any
backtest built on this path would see only today's survivors. Executing C-1
without first fixing this would produce inflated and untrustworthy results.

### H-4. The regime gate is unvalidated and maximally consequential

`classify_regime` gates 100% of signal output. During the BEAR period it
blocked every candidate. There is no evidence it improves expectancy. It may
be preventing losses or forfeiting gains; the system cannot currently tell.

The watchlist (added 2026-08-26, extended 2026-08-27) begins generating the
counterfactual record needed to answer this, which is the right instinct, but
the answer does not yet exist.

### H-5. Pending signals never expire

`PaperTrader.open_from_signals` creates a `pending` trade filled by the next
bar. If that bar never arrives — delisting, ingestion gap, exchange outage —
the trade remains pending indefinitely, permanently reserving portfolio
exposure and blocking future signals on that symbol via the dedupe rule.

No maximum pending age is configured or enforced.

### H-6. Invalid fills are recorded as zero-PnL closed trades

`_try_fill` closes a trade with `exit_reason="invalid"` and `pnl_usd=0.0` when
geometry is broken. `compute_performance` counts any `pnl <= 0` as a loss,
so an administrative rejection is scored as a losing trade, depressing win
rate and expectancy with a non-event.

---

## Medium findings

| ID | Finding |
|----|---------|
| M-1 | **Single venue.** All price and volume data comes from one exchange (Kraken in cloud runs). Venue volume ≠ global volume; this already caused one production defect (ADV floor rejecting TRX). |
| M-2 | **Five specified modules absent.** `onchain`, `sentiment`, `macro`, `portfolio`, `execution` do not exist. No funding rates, open interest, TVL, developer activity, or sentiment — all named in the founding brief. The "multi-factor" model is entirely price and volume derived. |
| M-3 | **No correlation or concentration control.** `max_concurrent_positions: 5` with `max_total_exposure_fraction: 0.80`. Five simultaneous high-beta altcoin longs is functionally one leveraged bet on Bitcoin. Position-level risk is controlled; portfolio-level risk is not. |
| M-4 | **Long-only.** In BEAR regimes the system is structurally idle. No short capability, and adding it is non-trivial: sizing, stops, funding costs, and squeeze risk all differ. |
| M-5 | **Walk-forward splitter unused.** `walkforward_windows` is implemented and tested but called from no production path. |
| M-6 | **4h timeframe ingested but never scored.** `market_data.timeframes` includes `4h`; `scoring.timeframe` is `1d`. Storage and API budget are spent on data nothing consumes. |
| M-7 | **Scheduler unreliability is unhandled.** GitHub cron drops runs silently. Observed cadence on 2026-08-26: 02:43, 09:08, 11:27, 15:38, 19:59 IST against a requested 4-hour interval. The heartbeat line mitigates detection but nothing retries. |
| M-8 | **`ScoreSnapshot` history is written but never read.** The feedback loop it exists to serve has not been built. |

---

## Low findings

| ID | Finding |
|----|---------|
| L-1 | `format_watchlist_note` in `telegram.py` is defined and never called — dead code. |
| L-2 | No `mypy` in CI despite `strict = true` configured in `pyproject.toml`. |
| L-3 | Migration `_SQL_TYPES` mapping is SQLite-oriented; Postgres column types are passed through unvalidated. |
| L-4 | `Asset.listing_age_days` from CoinGecko is always `None`; the field in `CoinListing` exists but is never populated. Dead schema. |
| L-5 | No index on `paper_trades.opened_at`; ledger queries scan the table. Irrelevant at current scale. |

---

## What is genuinely strong

An audit that lists only faults is not an audit. The following are above
retail standard and, in places, above professional standard:

**Structural no-lookahead prevention.** The backtester fills at next-bar open
by construction, and `test_no_lookahead_invariance` proves every factor
returns identical values when future bars are appended. This is a property
test, not a spot check.

**Behavioural data screening.** The peg screen classifies by what an asset
*does* — realized volatility plus distance from its own median — rather than
by symbol lists. It caught EURC (a euro-pegged token) with no euro-specific
logic, and would catch stablecoins that do not yet exist.

**One cost model.** As of `951a260`, paper trading and backtesting read the
same fee and slippage parameters. Comparability is enforced by construction
rather than by convention.

**Explainability.** Every exclusion states its evidence
(`"USDG excluded — pegged: annualized vol 0.5% < 15% and 100% of bars within
2% of median 1.0008"`). Every signal carries its reasoning. A reviewer can
reconstruct any decision.

**Honest self-reporting.** `LedgerPerformance.sample_is_meaningful` returns
False below 20 closed trades, and the HTML report renders an explicit warning
that the sample proves nothing. Systems rarely argue against their own
results.

**Test discipline.** 167 tests, 2,399 lines, ~0.51 test-to-source ratio, with
hand-computed expected values for all financial mathematics.

---

## Scorecard

| Dimension | Before | After | Note |
|-----------|--------|-------|------|
| Data integrity | Strong | **Strong** | Multi-layer gates, behavioural screening, full audit trail |
| Engineering quality | Strong | **Strong** | Typed, tested, configured, reproducible |
| Cost realism | Strong | **Strong** | Single cost model applied to paper trading and backtests alike |
| Explainability | Strong | **Strong** | Every decision states its evidence |
| Operational robustness | Adequate | **Strong** | Heartbeat, pending expiry, non-events excluded, delivery-confirmed alerts |
| Risk management (position) | Adequate | **Adequate** | Risk-based sizing, capacity gate, portfolio caps |
| Risk management (portfolio) | Weak | **Adequate** | Pairwise and average correlation limits |
| Factor design | Weak | **Weak** | Correlation now *measured* at 0.88 — the problem is confirmed, not fixed |
| Model validation | Absent | **Tooling complete** | IC, buckets, walk-forward all implemented; no verdict until run on real data |

---

## Remediation plan — completed 2026-08-30

Steps 1–5 of the original plan are implemented. Steps 6–7 are now *possible*
but deliberately not *done*, because they require evidence from your real
history rather than my judgment.

| Step | Original finding | Delivered |
|------|------------------|-----------|
| 1 | C-3 | `should_send_watchlist` is pure; `record_watchlist_sent` persists only after a successful send |
| 2 | H-5, H-6 | `expired` and `invalid` statuses; excluded from all performance statistics |
| 3 | H-3 | `research/panel.py` — point-in-time reconstruction including deactivated assets |
| 4 | C-1 | `research/validation.py`, `composite_strategy.py`, `portfolio_backtest.py`, `alpha validate` |
| 5 | C-2 | `factor_correlations` — measured, and the answer is 0.88 for trend/momentum |
| — | M-3 | `risk/concentration.py` — pairwise and average correlation limits |

### What remains genuinely open

**M-1 Single venue.** Still one exchange. Mitigated by separating global
liquidity (universe filter) from venue liquidity (capacity gate), but price
history is still one book's opinion.

**M-2 Five specified modules absent.** No `onchain`, `sentiment`, `macro`,
`portfolio`, `execution`. Given C-2's finding that the existing five factors
are effectively three, adding genuinely orthogonal inputs — funding rates,
open interest, TVL — is now the highest-value extension rather than a
completeness exercise.

**M-4 Long-only.** On trial since 2026-12-31: shorts are recorded on paper in
their own book.

**M-6 4h data ingested, never scored.** Storage spent on data nothing uses.

**M-7 Scheduler drops runs.** GitHub cron is unreliable; the heartbeat makes
gaps visible but nothing retries them.

**M-8 `ScoreSnapshot` history unread.** The panel is rebuilt from bars rather
than from stored snapshots. The snapshots remain the correct source for a
future live-vs-reconstructed consistency check.

### The step that must come next

Run `alpha validate` against your real ingested history. Until that output
exists, H-1 (weights), H-2 (volatility direction), and H-4 (regime gate) stay
open — and tuning any of them beforehand would be fitting parameters to an
untested model, which is where overfitting begins.

---

## Statement of limitations

This audit examines code, configuration, and design. It does not constitute
validation of the strategy, and nothing in this document should be read as
evidence that the system is profitable. Paper-trading results to date
(3 closed trades) are far below any threshold of statistical meaning.

This is research infrastructure. It is not financial advice, and no output it
produces is a recommendation to buy or sell any asset.
