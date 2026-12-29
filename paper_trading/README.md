# Paper-Trading Monitors

Standalone, read-only monitors built on the research-validated candidates (see `RESEARCH_FINDINGS.md`, `DEPLOYMENT_RISK_ASSESSMENT.md`). **None of them ever places a real order** — they only fetch public market data and simulate trades on paper (or, for `threshold_report.py`, just report status), logging results and sending Telegram notifications so you can decide whether to replicate a signal manually with real capital.

**Nicknames (2026-09-19, revised same day after the first pass — 基準版/強化版/穩健版 — read as meaningless marketing labels rather than describing what each one actually does)**, so the version numbers don't have to be memorized — used in Telegram message titles and `threshold_report.py`'s holdings overview for the 3 currently-active monitors. Named after the ONE mechanical difference from v1 each one has, not a vague quality judgment:

| Version | Nickname | What it actually does |
|---|---|---|
| v1 | **整點版** | Waits for the 1H bar to close, then enters — flat 2% risk per trade. The original locked spec, unchanged since the start; everything else is compared against it |
| v7 | **提早進場+重倉版** | Enters the INSTANT price touches the trigger within the still-forming hour (doesn't wait for the bar to close) AND sizes each trade 1%-3% by how strong the trend (ADX) is — the stronger the trend, the bigger the position |
| v8 | **快停利版** | Same timing as v1 (waits for the bar to close), but the take-profit target is closer (1.5:1 reward:risk instead of 2:1) — wins more often, each win is smaller |

v2/v3/v4/v5/v6 are currently paused (see "Scheduling" below) and don't have nicknames assigned; if any is re-enabled, give it one at that point.

- `momentum_monitor.py` — RSI(14) oversold/overbought momentum-continuation + volume-tercile confirmation (locked spec, `dev_momentum_continuation.py`).
- `momentum_monitor_v2.py` — **PAUSED (2026-09-19, scheduled task disabled, not deleted)** in favor of v7/v8 below — same locked entry/exit rules, plus two EXPERIMENTAL, never-holdout-validated additions: 1-minute SL/TP polling and a trend-following pyramid add. Its own separate state files, doesn't affect v1's track record. The pyramid-add leg open at pause time was discarded (not counted in `cumulative_pnl_pct`/`n_closed_legs`, no trades-log row) per the user's explicit instruction, rather than left open indefinitely — see "Scheduling" below.
- `momentum_monitor_v3.py` — same locked entry/exit rules, replaces "wait for the hour to close" with a real-time ANTICIPATORY ENTRY: solves for the RSI-cross threshold price from the last closed bar's Wilder state, polls 1-minute bars, and enters the instant price touches it AND a real-time volume projection clears a separately-calibrated causal cutoff (`thresholds.json`'s `..._causal_by_symbol`). Once the entry hour actually closes, re-checks the REAL volume ratio against the existing (non-causal) cutoff and immediately closes the position if it doesn't hold up (`VOL_UNCONFIRMED`). Dev-window backtested (six rounds of bug-hunting — two look-ahead bugs and a volume-cutoff calibration mismatch found and fixed along the way): n=6,139, PF 1.51, +387.23%/yr vs v1's +79.79%/yr. **HOLDOUT-VALIDATED, WEAK/MARGINAL (2026-09-17, corrected 2026-09-19)**: the first holdout run was invalidated by a mispricing bug (see below) — corrected, it scored n=565 (2.53x a same-window v1-style baseline's n=223) with win_rate 37.9%/PF 1.06 vs the baseline's 35.9%/0.98, only a thin edge, with BTC/NEAR net negative under v3 despite being positive under the baseline — see `RESEARCH_FINDINGS.md`. **Bug fixed (2026-09-19)**: `detect_entry()` used to solve a threshold on a side RSI had already crossed in a prior hour (e.g. a long threshold below the current price once RSI had been >70 for hours), letting the next candle "touch" it trivially — affected 37.5% of live trades and 27.7% of the first holdout run before the fix (a "fresh cross only" guard, matching `find_triggers()`). A separate real-time early-volume-rejection refinement was tested and found dev-window neutral (not implemented — see v3's own docstring). No pyramid add (kept isolated from v2's experiment so results can be attributed to one mechanism at a time). Its own state files, doesn't affect v1/v2's track records.
- `funding_monitor.py` — delta-neutral funding-rate carry, conditional variant (locked spec, `dev_funding_carry.py`), BTC + ETH only per the deployment risk assessment's recommendation.
- `momentum_monitor_v4.py` — **PAUSED (2026-09-19, scheduled task disabled, not deleted)** — superseded for further exploration by v8's 1.5:1 candidate below, though v4's own 2:1-wider-stop numbers were never disproven, just no longer the active research focus. EXPERIMENTAL, added 2026-09-11. Same locked entry/exit rules and same "wait for the bar to close" timing as v1 (no pyramid, no anticipatory entry) — the ONLY change is wider SL/TP: 2.5x/5.0xATR instead of v1's locked 2.0x/4.0xATR, same 2:1 reward:risk ratio. Motivated by the user asking about the locked spec's low (~40%) win rate: dev-window testing (`RESEARCH_FINDINGS.md` "v4 探索", `scripts/dev_momentum_v4_wider_stop.py`) found this widening gives a modest, consistent improvement (PF 1.22→1.27, annualized +82→+98%/yr, more quarters PF>1, lower concentration, no metric worse) by reducing noise-driven stop-outs — NOT by raising win rate much (40.6%→41.3%). A separate idea (moving the stop to breakeven once ahead — `scripts/dev_momentum_v4_lock_profit.py`) was tested first and found to be a severe net-negative (64.5% of would-be TP winners got diverted to breakeven) because this strategy's real winners routinely retrace before their move; that mechanism was rejected, not built into any monitor. v4 is dev-window-only, NOT holdout-validated — its own state files (`momentum_v4_state.json`/`momentum_v4_trades_log.csv`), doesn't affect v1/v2/v3's track records.
- `momentum_monitor_v5.py` — **PAUSED (2026-09-19, scheduled task disabled, not deleted)** — its vol-ratio-scaled risk idea was superseded by v6's ADX-scaled risk, which is now the one carried into v7. EXPERIMENTAL, added 2026-09-14. Same locked entry/exit rules, timing, and SL/TP (2.0x/4.0xATR) as v1 — the ONLY change is per-trade RISK SIZING: instead of a flat 2% of reference capital, risk scales 1%-3% (averaging back to ~2%) with how far a trade's volume ratio sits above its symbol's top-tercile cutoff, using a second calibrated anchor (`vol_ratio_p99_within_tercile_by_symbol` in `thresholds.json`) as the upper end of the scale. Motivated by this research line's own earlier finding that volume ratio at the trigger positively correlates with trade P&L — this acts on that gradient instead of only using it as a binary pass/fail gate. Dev-window testing (`RESEARCH_FINDINGS.md` "風險%與量能比連動", `scripts/dev_momentum_vol_scaled_risk.py`) found PF 1.22→1.24, annualized +82.3→+89.9%/yr, more quarters PF>1, at the cost of slightly higher concentration (2.4%→3.3%, still healthy) since strong signals now carry more weight; win rate is unchanged by design (this doesn't touch which trades win, only how much is risked). Dev-window-only, NOT holdout-validated, and NOT tested combined with v4's wider stop (a separate, untested combination) — its own state files (`momentum_v5_state.json`/`momentum_v5_trades_log.csv`), doesn't affect v1/v2/v3/v4's track records.
- `momentum_monitor_v6.py` — EXPERIMENTAL, added 2026-09-14. Same locked entry/exit rules, timing, and SL/TP (2.0x/4.0xATR) as v1 — the ONLY change is per-trade RISK SIZING: instead of a flat 2%, risk scales 1%-3% (averaging back to ~2%) with each trade's Wilder ADX(14) trend strength, using two calibrated anchors (`adx_p1_within_tercile_by_symbol` / `adx_p99_within_tercile_by_symbol` in `thresholds.json`, since ADX has no natural floor of its own to anchor to unlike v5's vol_ratio). Motivated by live paper-trading data (2026-09-09~14) confirming the user's suspicion that this strategy struggles in choppy markets — v1-v4 all underperformed their backtested win rates during a week ADX showed ETH/NEAR spent 81-85% of the time below 25 (genuinely choppy). A first fix attempt, a binary ADX>=25 skip gate, was net-negative (see v4-era `dev_momentum_adx_trend_filter.py` entry above/`RESEARCH_FINDINGS.md`); this scales size down in chop instead of skipping the trade, so trade count doesn't collapse. Dev-window testing (`scripts/dev_momentum_adx_scaled_risk.py`, "rank" mode) found PF 1.22→1.24, annualized +82.3→+88.1%/yr, same 19/24 quarters PF>1, concentration 2.4%→3.4% — a cruder fixed-anchor version looked better at first (+92.9%/yr) but that was partly illusory (avg risk crept to 2.12%, not exactly 2%); the rank-based version deployed here is the fair comparison. **HOLDOUT-VALIDATED** (2026-09-14, `scripts/holdout_v6_adx_scaled_risk.py`, this project's 2nd-ever use of the one-shot holdout window, at the user's explicit request): on 222 out-of-sample holdout candidates, ADX-scaled risk scored PF 1.13/compounded +29.76% vs the same trades' flat-2% baseline PF 1.04/+1.74% — the dev-window improvement replicated out of sample. Same thin-margin, mixed-by-symbol character as the original locked-spec holdout pass (BTC/NEAR positive, ETH/AVAX negative, SOL marginal). NOT tested combined with v4 or v5 (each a separate, untested combination) — its own state files (`momentum_v6_state.json`/`momentum_v6_trades_log.csv`), doesn't affect v1-v5's track records.
- `momentum_monitor_v7.py` — added 2026-09-19, DEV-WINDOW-VALIDATED ONLY (not holdout-validated). Combines v3's real-time anticipatory-entry mechanism (fresh-cross-guard-fixed) with v6's ADX-scaled risk sizing (1%-3%, same formula/anchors) — the ONE combination out of several tested on 2026-09-19 that showed a clean, consistent improvement: on v3's own trigger population, PF 1.11→1.15, total return +468.6%→+620.4%, quarterly PF>1 19/24→20/24, and — notably — ALL 5 symbols individually improved, including v3's weakest (BTC: -59.3→-12.8). See `scripts/dev_momentum_v3_plus_v6.py` and `RESEARCH_FINDINGS.md`. Its own state files (`momentum_v7_state.json`/`momentum_v7_trades_log.csv`/`momentum_v7_decision_log.csv` — the last one added 2026-09-26, a durable record of every signal found and whether it was entered or skipped for portfolio-risk-budget reasons, mirroring `live_trading/live_v7.py`'s own decision log so the two can be compared directly), doesn't affect v1-v6's track records.
- `momentum_monitor_v8.py` — added 2026-09-19, DEV-WINDOW-VALIDATED ONLY (not holdout-validated). Same locked entry/exit rules and timing as v1 (classic closed-bar entry, flat 2% risk, NOT ADX-scaled) — the ONLY change is a tighter TP: 3.0xATR instead of v1's 4.0xATR (SL stays 2.0xATR), i.e. reward:risk compressed from 2:1 to 1.5:1. Motivated by the user questioning the ~40% win rate; tested honestly against this research line's own prior finding that trying to raise win rate via a moving-to-breakeven stop was a proven disaster (PF collapsed to 0.06-0.67) — this is a different, from-entry-fixed-TP mechanism, and the user explicitly accepted the real trade-off it showed: same PF (1.22), meaningfully higher win rate (40.6%→47.8%), BETTER quarterly stability (19/24→22/24), at the cost of ~13% lower annualized return. See `scripts/dev_momentum_tighter_tp.py` and `RESEARCH_FINDINGS.md`. Also tested combined with v6's ADX-scaled risk and with v3's anticipatory entry — both combinations were found NOT worth it (weaker/no extra stability gain), so v8 stays on the classic v1 entry mechanism, undecorated. Its own state files (`momentum_v8_state.json`/`momentum_v8_trades_log.csv`), doesn't affect v1-v7's track records.
- `threshold_report.py` — NOT a monitor, doesn't open/close any position; only READS (never writes) the other monitors' state files. Runs hourly (`PaperTrading-ThresholdReport` below) and sends TWO separate Telegram messages, kept apart because they answer different questions:
  1. **`📊 【入場門檻快報】`** (2026-09-09) — reuses `momentum_monitor_v3.py`'s RSI-threshold math (`threshold_price()`) and live-price fetch to compute, for all 5 symbols, the exact price that would push this still-forming hour's RSI to 70 (`thr_long`, the LONG-entry trigger — momentum continuation, NOT mean reversion, so touching the *upper* threshold with volume confirmation means "go long, expect the breakout to continue," not "short the top") or to 30 (`thr_short`, the SHORT-entry trigger). Sorts by whichever threshold each symbol is closest to right now and reports only the nearest 2, so you don't get all 5 every run. Each of those 2 also gets a `⚠️ 目前已持倉: v1(空)、v3(空)` / `目前無持倉` line so a threshold reading for a symbol you already hold doesn't read like a brand-new signal is imminent — the threshold math itself doesn't know about existing positions or any monitor's cooldown, it's purely "what price would flip RSI right now."
  2. **`📂 【持倉總覽】`** (2026-09-11, `load_all_legs()`/`build_holdings_message()`) — EVERY currently open leg across v1-v8 (v2's pyramid add, if any, listed as its own leg), with entry price/SL/TP/current price for each, grouped by symbol. Added because message 1 only ever surfaces a held symbol if it's *also* one of the 2 nearest to a new threshold that hour — a held symbol sitting quietly mid-range between its SL and TP would never appear in message 1 at all.
- `watchdog.py` — NOT a trading monitor, added 2026-09-09 after the battery-setting incident below. Runs every 15 minutes and inspects (never touches trading state) all 8 `PaperTrading-*` scheduled tasks: flags a nonzero `LastTaskResult` (the script itself errored), flags+auto-heals staleness (a task more than 2.5x its own interval since its last run gets `Start-ScheduledTask`'d immediately to catch up) and its one known root cause (`DisallowStartIfOnBatteries`/`StopIfGoingOnBatteries` left `True` gets reset to `False`), flags a task that no longer exists, and flags (but never auto-kills) a task stuck in the `Running` state well past its interval — that judgment call is left to you. A freshly-registered task that has never fired yet reports Task Scheduler's sentinel "never run" timestamp (not null) instead of a real one; treating that as a real age caused a false staleness alert the day v4 was registered (fixed 2026-09-11 — staleness is now skipped whenever `LastTaskResult` is the "has not run yet" code, regardless of what `LastRunTime` says). Silent on a clean run; only messages Telegram when it finds or fixes something, to keep notification volume down. See "Scheduling" below for its own task registration.

## Bootstrapping this on a NEW machine (e.g. to run 24/7 somewhere other than where this was developed)

**Moving an already-running setup to another machine (keeping its state and scheduled tasks)? Follow `MIGRATION.md` at the repo root instead of this section.**

This code lives on the `paper-trading-monitors` git branch, not `main`. On the new machine:

```powershell
git clone https://github.com/sasojoy/ai_crypto_strategy.git
cd ai_crypto_strategy
git checkout paper-trading-monitors

python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

Then, before running anything:
1. **Create a `.env` file at the repo root** (same folder as `requirements.txt`, NOT inside `paper_trading/`) with `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`. This file is intentionally not in git (it's a credential); copy it over from wherever it already exists (the machine this was developed on), don't retype it from memory, and never commit it. Without it, both monitors still run and log to the console / CSV files, they just won't message you.
2. Run each monitor once by hand from inside `paper_trading/` (`..\venv\Scripts\python.exe momentum_monitor.py`, then `momentum_monitor_v2.py`, then `momentum_monitor_v3.py`, then `funding_monitor.py`) to confirm they complete with no errors and print "Run complete". The very first run on a fresh machine has no prior state, so each will print a "first run, baseline set" message and won't open any paper positions yet or send a Telegram message — that's expected, not a bug; state accumulates fresh on this machine from here on (it's not shared with any other machine already running these).
3. Only after that, register the scheduled tasks -- see "Scheduling" below.

## Calibration

`momentum_monitor.py`/`momentum_monitor_v2.py`/`momentum_monitor_v3.py` need `thresholds.json` (already committed, generated from data through 2026-09-08) -- a PER-SYMBOL volume-ratio top-tercile cutoff for each of the 5 symbols (a single pooled cutoff was found to screen BTC far more leniently than the altcoins, since BTC's volume-ratio distribution runs structurally higher -- see `RESEARCH_FINDINGS.md`'s 2026-09-08 audit section), plus the 5x5 daily-return correlation matrix used by the risk-budget position cap below. `thresholds.json` carries TWO cutoff sets: `vol_ratio_top_tercile_cutoff_by_symbol` (volume MA includes the bar's own volume -- correct only when evaluating an already-CLOSED bar, which is all v1/v2 ever do, and also what v3 uses for its post-close volume-confirmation checkpoint) and `vol_ratio_top_tercile_cutoff_causal_by_symbol` (volume MA excludes the current bar -- the only valid comparison for v3's real-time, still-forming-hour projection; reusing the non-causal cutoff there was tried and found to systematically under-screen by 7-13%, see `momentum_monitor_v3.py`'s docstring). Re-run `calibrate_momentum_threshold.py` every few months to keep all of this current as the market structure drifts (needs `data/backtest_cache/*_1h_full.csv`, which isn't in git -- regenerate it with `scripts/fetch_holdout_data.py` first if this machine doesn't already have it cached).

## Scheduling (Windows Task Scheduler)

`momentum_monitor.py`, `momentum_monitor_v4.py`, `momentum_monitor_v5.py`, `momentum_monitor_v6.py`, and `momentum_monitor_v8.py` should run roughly hourly (matches the 1H bar granularity). `momentum_monitor_v2.py`, `momentum_monitor_v3.py`, and `momentum_monitor_v7.py` should all run every 1-5 minutes (v2's whole point is faster SL/TP reaction; v3/v7's whole point is catching an intra-hour entry signal soon after it fires, not up to an hour later). `funding_monitor.py` should run roughly every 8 hours (matches the funding settlement cadence), though running it hourly too is harmless — it just finds nothing new most of the time. `threshold_report.py` runs hourly (a status ping, not tied to any bar close).

**Paused (2026-10-17): v1 and v8 as well** (`Disable-ScheduledTask`, same reversible mechanism as below; both were flat at pause time, so nothing had to be discarded). Reason: the 5-symbol paper monitors measure the same signal as the pre-registered 50-coin forward tracker (`scripts/forward_tracker.py`, 1,500-trade verdict) but at ~25 trades/month they can never reach a verdict of their own, so they were only generating interim numbers. v7 stays on as the like-for-like comparison for `live_trading/live_v7.py` (same rules; the paper-vs-live gap is the execution-cost measurement).

**Paused (2026-09-19): v2/v3/v4/v5/v6, in two rounds.** After v3+v6 (→ v7) and classic+1.5:1 (→ v8) emerged as the two best-supported next candidates (see `RESEARCH_FINDINGS.md`), the user first asked to trim observation down to v1 (reference baseline) / v3 / v6 / v7 / v8 (v2's pyramid and v5's vol-scaled risk superseded, v4's wider-stop idea subsumed by v8's tighter-TP exploration), then a second round trimmed further to just v1 / v7 / v8 -- since v7 IS v3+v6 combined, keeping v3/v6 running standalone was only useful for cross-checking that v7's improvement genuinely comes from the combination, not a hard requirement. Paused via `Disable-ScheduledTask -TaskName "PaperTrading-MomentumV2"` (and V3, V4, V5, V6) rather than deleted/unregistered, so any of them can be re-enabled (`Enable-ScheduledTask`) at any time without re-registering from scratch. `watchdog.py` was updated the same day to skip any task in the `Disabled` state entirely (otherwise its `LastRunTime` only gets older forever once paused, which would look identical to a silently-failed trigger and trip a false staleness alert). **Caveat (resolved 2026-09-19): pausing a monitor does not itself close out or resolve its in-flight positions** — a position open at pause time would otherwise just sit in `state/*.json` forever, never checked for SL/TP again. v2 (a still-open pyramid-add leg on ETH) and v4 (a still-open ETH position) each had exactly this at pause time; per the user's explicit instruction these were DISCARDED -- removed from `positions`/`open_positions` directly, with NO exit price/reason logged and NO effect on `cumulative_pnl_pct`/`n_closed(_legs)` (i.e. treated as void, not as a real closed trade at whatever price they happened to be at). v5 had no open position at pause time, so no action was needed there.

**Align every hourly task's trigger to shortly after the top of the hour (e.g. `:01:00`), not whatever minute/second `Get-Date` happened to return at registration time.** v1/v4/v5/v6/funding's tasks were originally each registered at a different ad-hoc offset (`:17:44` through `:37:16`, whatever `-At (Get-Date)` returned that day) and Windows Task Scheduler repeats a task at that SAME offset every hour forever — found 2026-09-18 after the user noticed a v6 entry alert's displayed price looked unreachable in practice. v6's task ran at `:21:31` every hour, so a 1H bar that closes at `:00:00` wasn't evaluated until `:21:31` -- a **fixed, permanent 21.5-minute detection lag every single hour**, yet the Telegram message displays the bar's CLOSE price as the "entry price" (`entry_price = df['close'].iloc[i]`, same convention in v1/v4/v5/v6) as if it were still achievable. For a momentum-CONTINUATION strategy this is a real bias, not just cosmetic: the trigger itself means price is already moving, so the price 20+ minutes later is very often further along in the trade's favor than the recorded "entry" -- the paper track record has likely been running more optimistically than a live trader could actually achieve. Re-registered all five tasks to `:01:00` on 2026-09-18 (`Set-ScheduledTask -Trigger (New-ScheduledTaskTrigger -Once -At <today's hour>:01:00 -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 3650))`, keeping the existing Action/Settings), matching `threshold_report.py`'s already-good `:02:00` offset. **Caveat: every closed trade recorded before 2026-09-18 in `momentum_trades_log.csv`/`momentum_v4_trades_log.csv`/`momentum_v5_trades_log.csv`/`momentum_v6_trades_log.csv` was detected under the old, larger offset -- treat pre-2026-09-18 win rate/PF as an upper bound on what live execution could have achieved, not a clean like-for-like number with post-fix trades.** When registering a NEW hourly task in the future, always pick an explicit `:01:00`-past-the-hour `-At` time rather than `(Get-Date)`.

All scheduled tasks below are registered with `-AllowStartIfOnBatteries -DontStopIfGoingOnBatteries` — without that, Task Scheduler's default AC-power-only settings silently skip every trigger while a laptop is unplugged, with no error recorded anywhere (found the hard way on 2026-09-09: the hourly tasks missed ~9 hours of runs this way before the fix).

Example (PowerShell, run once per machine to register the tasks -- adjust `$repo` to wherever you actually cloned this):

```powershell
$repo = "C:\Users\User\Documents\ai_crypto_strategy\paper_trading"
$python = (Resolve-Path "$repo\..\venv\Scripts\python.exe").Path
$batterySafe = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
# Every HOURLY task below anchors to :01:00 past the hour, not (Get-Date) -- a 1H bar closes at
# :00:00, so anchoring at whatever minute/second Get-Date happens to return locks in a fixed,
# permanent per-hour detection lag forever (found 2026-09-18: v6 had drifted to a 21.5-minute
# lag this way, and its Telegram alerts still display the bar's CLOSE price as the "entry
# price" as if it were still reachable -- see "Scheduling" above for the full writeup).
$hourlyAnchor = Get-Date -Minute 1 -Second 0

$a1 = New-ScheduledTaskAction -Execute $python -Argument "momentum_monitor.py" -WorkingDirectory $repo
$t1 = New-ScheduledTaskTrigger -Once -At $hourlyAnchor -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-MomentumV1" -Action $a1 -Trigger $t1 -Settings $batterySafe

$a2 = New-ScheduledTaskAction -Execute $python -Argument "momentum_monitor_v2.py" -WorkingDirectory $repo
$t2 = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 5) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-MomentumV2" -Action $a2 -Trigger $t2 -Settings $batterySafe

$a3v = New-ScheduledTaskAction -Execute $python -Argument "momentum_monitor_v3.py" -WorkingDirectory $repo
$t3v = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 5) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-MomentumV3" -Action $a3v -Trigger $t3v -Settings $batterySafe

$a3 = New-ScheduledTaskAction -Execute $python -Argument "funding_monitor.py" -WorkingDirectory $repo
$t3 = New-ScheduledTaskTrigger -Once -At $hourlyAnchor -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-Funding" -Action $a3 -Trigger $t3 -Settings $batterySafe

$a3w = New-ScheduledTaskAction -Execute $python -Argument "momentum_monitor_v4.py" -WorkingDirectory $repo
$t3w = New-ScheduledTaskTrigger -Once -At $hourlyAnchor -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-MomentumV4" -Action $a3w -Trigger $t3w -Settings $batterySafe

$a3x = New-ScheduledTaskAction -Execute $python -Argument "momentum_monitor_v5.py" -WorkingDirectory $repo
$t3x = New-ScheduledTaskTrigger -Once -At $hourlyAnchor -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-MomentumV5" -Action $a3x -Trigger $t3x -Settings $batterySafe

$a3y = New-ScheduledTaskAction -Execute $python -Argument "momentum_monitor_v6.py" -WorkingDirectory $repo
$t3y = New-ScheduledTaskTrigger -Once -At $hourlyAnchor -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-MomentumV6" -Action $a3y -Trigger $t3y -Settings $batterySafe

$a7 = New-ScheduledTaskAction -Execute $python -Argument "momentum_monitor_v7.py" -WorkingDirectory $repo
$t7 = New-ScheduledTaskTrigger -Once -At (Get-Date -Second 0) -RepetitionInterval (New-TimeSpan -Minutes 5) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-MomentumV7" -Action $a7 -Trigger $t7 -Settings $batterySafe

$a8 = New-ScheduledTaskAction -Execute $python -Argument "momentum_monitor_v8.py" -WorkingDirectory $repo
$t8 = New-ScheduledTaskTrigger -Once -At $hourlyAnchor -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-MomentumV8" -Action $a8 -Trigger $t8 -Settings $batterySafe

# On THIS machine, v2/v4/v5 are paused (see the "Paused" note above) -- uncomment to also pause
# them on a fresh machine that's replicating the current, trimmed observation set:
# Disable-ScheduledTask -TaskName "PaperTrading-MomentumV2"
# Disable-ScheduledTask -TaskName "PaperTrading-MomentumV4"
# Disable-ScheduledTask -TaskName "PaperTrading-MomentumV5"

$a4 = New-ScheduledTaskAction -Execute $python -Argument "threshold_report.py" -WorkingDirectory $repo
$t4 = New-ScheduledTaskTrigger -Once -At $hourlyAnchor -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-ThresholdReport" -Action $a4 -Trigger $t4 -Settings $batterySafe

# 2026-10-18: daily frenzy-regime monitor (BTC funding 30-day annualised vs 10 %, quarterly basis
# annualised vs 10 %); Telegram only when a flag flips or on Mondays; logs to data/forward/regime_log.csv.
# Research basis: RESEARCH_FINDINGS.md "更正與方法檢討（2026-10-18）". Runs from the repo root, not $repo.
$root = Split-Path $repo -Parent
$aR = New-ScheduledTaskAction -Execute "$root\venv\Scripts\pythonw.exe" -Argument "scripts\regime_monitor.py" -WorkingDirectory $root
$tR = New-ScheduledTaskTrigger -Daily -At 09:05
Register-ScheduledTask -TaskName "PaperTrading-RegimeMonitor" -Action $aR -Trigger $tR -Settings (New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -StartWhenAvailable)

$a5 = New-ScheduledTaskAction -Execute $python -Argument "watchdog.py" -WorkingDirectory $repo
$t5 = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 15) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-Watchdog" -Action $a5 -Trigger $t5 -Settings $batterySafe
```

## survival_monitor.py — 十天生存挑戰前向模擬（2026-12-19）

讀行情、不下單。每天 00:00 UTC（台北 08:00）把 6 位凍結的交易員各丟進一場新的 10 天挑戰（5,000 USDT 起），用第四輪回測引擎的規則逐根 15 分鐘 K 線重播到最後一根已收盤 K 線。交易員、規則與事先登記的判定方式見 `RESEARCH_FINDINGS.md`「十天生存挑戰：前向模擬（事先登記）」和 `survival_traders.json`。

- 生存型 A/B/C：目標 20,000（4 倍），每場最多 10 天，資金 < 50 或被強平就是死。
- 收益型 A/B/C：目標 10,000（2 倍），看的是 10 天後的平均資金。
- 全押型 A/B/C（2026-12-20 加入）：第十二輪流程凍結的 4 倍型交易員，用 `survival_engine_k.py`（多一個「全押收尾」規則）。和生存型同一天開始、同樣規則，前向比較兩組。
- 收益全押型 A/B/C（2026-12-20 加入）：第十四輪流程凍結的 2 倍型交易員，用 `survival_engine_m.py`。回測（第十三、十四輪）是第一個事先登記且重做成功的「平均資金 > 5,000」結果。
- 大幣收益型 A/B/C（2026-12-20 加入）：第十六輪流程凍結，同樣的 2 倍玩法但只交易 BTC、ETH（`survival_traders.json` 的 `universe` 欄位），對成交成本最不敏感。
- 每場結束會發 Telegram；滿 10 天後再跑「同進場、方向擲硬幣」的對照組（10 次），一起寫進 `state/survival_results.csv`。每天台北 08:00 後第一次執行發一則每日總結。
- 狀態檔：`state/survival_bars.npz`（自 2025-01-01 起的 15 分鐘行情，約 100 MB/年）、`state/survival_state.json`、`state/survival_results.csv`。換機器時跟其他 state 一起搬。
- 第一次執行會從 data.binance.vision 下載兩年歷史（約 5 分鐘），之後每次只補新 K 線（fapi.binance.com 公開接口）。
- numba 非必要：沒裝也能跑、主結果完全一樣（已核對），只是較慢；對照組的擲硬幣亂數序列會和裝了 numba 時不同（仍是公平對照）。想快一點：`venv\Scripts\pip install numba`。

先手動跑一次確認印出 `Run complete`：

```powershell
cd C:\Users\User\Documents\ai_crypto_strategy\paper_trading
..\venv\Scripts\python.exe survival_monitor.py
```

註冊排程（每 15 分鐘，錨在 :01，K 線 :00/:15/:30/:45 收盤後一分鐘）：

```powershell
$repo = "C:\Users\User\Documents\ai_crypto_strategy\paper_trading"
# pythonw.exe：沒有主控台視窗，每 15 分鐘執行時不會跳出黑色視窗（2026-12-20 改；python.exe 會跳）
$python = (Resolve-Path "$repo\..\venv\Scripts\pythonw.exe").Path
$batterySafe = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
$aS = New-ScheduledTaskAction -Execute $python -Argument "survival_monitor.py" -WorkingDirectory $repo
$tS = New-ScheduledTaskTrigger -Once -At (Get-Date -Minute 1 -Second 0) -RepetitionInterval (New-TimeSpan -Minutes 15) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-Survival" -Action $aS -Trigger $tS -Settings $batterySafe
```

`watchdog.py` 已把 `PaperTrading-Survival`（15 分鐘）加進監看清單。

### 12/28 檢查與備案（2026-12-20 訂，12/18 梯次結束前）

**先講清楚 12/28 能決定什麼。** 2 倍型回測的優勢是平均每 10 天約 +5%，但單場在「歸零」和「到 1 萬」之間跳，三到四成會死。要用前向結果證明這個優勢需要上千場獨立挑戰，90 天的前向模擬也做不到（事先登記已寫明檢定力很低）。所以 12/28 不判定策略好壞，事先登記的「中途只看不判、不改交易員、不改規則」照舊，正式判定仍是 2027-03-28。12/28 只決定一件事：**這套東西能不能信，可不可以進下一步**。

**12/28（台北 08:00 之後）跑一次：**

```powershell
cd C:\Users\User\Documents\ai_crypto_strategy\paper_trading
..\venv\Scripts\python.exe survival_checkpoint.py --until 2026-12-27
```

（封存檔晚一天出，所以比對到前一天。結束碼 0 通過、1 不通過、2 無法檢查。）

| 項目 | 通過條件 | 不通過代表 |
|---|---|---|
| 1a 監控健康 | 最新 K 線落後 < 1 小時、狀態檔 1 小時內更新過 | 排程沒在跑，先修 |
| 1b 即時行情 = 研究封存行情 | 12/17 起每一格 O/H/L/C/成交額完全相同 | 即時資料有缺口或錯，結果數字都不能看 |
| 1c 兩份行情重播結果相同 | 所有場次狀態與資金相同 | 同上 |
| 2 結果警戒（只報告） | 對照事先登記的「明顯差於回測」線 | 12/28 每位只有 1 場結束，低於線也不代表失敗；只有極端崩壞（例如 2 倍型三組全部歸零）才值得當訊號 |

1a～1c 全部通過 = 前向模擬就是「用沒看過的新行情跑回測」，程式和資料沒有落差（2026-12-20 已試跑一次到 12/19，44,160 格、15 場全部 0 差異）。**模擬盤唯一量不到的是真實滑價和成交**：第十四輪壓力測試顯示 50 幣版本滑價 x2 時賺頭幾乎消失，只做 BTC、ETH 的版本 x3 仍 5,258（RESEARCH_FINDINGS.md「成本壓力測試」與第十六輪）。這一項只能靠真的下單量。

**備案（不互斥，可以同時跑；全部是研究裡已經做過的東西，不是新想法）：**

| | 內容 | 證據 | 現況與下一步 | 限制 |
|---|---|---|---|---|
| A | 主案：十天生存挑戰 2 倍型（大幣收益型 `ev2xP` 對成本最不敏感） | 第十四、十六輪事先登記通過：5,246／5,379 | 前向模擬在跑；12/28 檢查通過後，要不要用小額真錢量實際滑價，是使用者自己的決定 | 2025、2026 大幣版低於 5,000，優勢可能在縮小 |
| B | 橫截面資金費率套息 K1（多最低費率 10 幣、空最高 10 幣，每週換） | 本研究唯一 2026 和開發區一致的規則：2026 年化 +18.5%、Sharpe 1.20、回撤 8%（p 0.150 未過門檻） | 2026-10-25 使用者已選「小資金實作」，程式在 `live_trading/live_funding_carry.py`。**這台主機沒有 `LiveTrading-FundingCarry` 排程**：要確認是否在另一台跑；沒有的話照 `live_trading/README.md` 補註冊（預設 `dry` 只記錄名單） | 每週一次，10 天內看不出好壞；2026 Q3 -34.9%，要撐得住約 30% 回撤 |
| C | 群眾多空比反向，只做空側（E2） | 2026 全部 +30.1 bp（p 0.117），做空側 +75.7 bp、做多側 -16.6 bp；做空側四年半都正 | 研究紀錄寫明「只做空側」是看完結果才選的，必須當新假設、凍結規則、用新資料前向追蹤，目前沒有監控程式 | 2～5 天持有，每 10 天的樣本比生存挑戰多，但優勢從開發區的 +51 bp 往下掉 |
| D | 等狂熱再出手：P6 爆量掃描、動能延續（只在 BTC 資金費率 30 日年化 > 10% 時開） | P6 開發區每筆 +0.054R、t 4.09；V7 方向性動能在費率閘門關時 -0.12、開時 +1.46（RESEARCH_FINDINGS.md「閘門關的時候做什麼」第四輪表） | 2026-11-08 費率 6.5%，閘門關，整個 2026 沒開過。這台主機沒有 `PaperTrading-RegimeMonitor`、`PaperTrading-VolBurstScanner` 排程，要確認是否在另一台 | 不是 10 天內能用的東西，是「市場變熱時的武器」 |

已經在研究裡失敗、不列為備案的（不要再回頭試）：EMA20 反彈、純技術分析（67 個事先登記假設沒有一個過）、v7 提早進場（實際成交價下 2026 為 -0.039R）、XS7 動能、VRP、配對、波動壓縮、情緒反向、訂單流、總經、相對強弱 ML、斐波那契。

**2026-12-23 補查（不動凍結的交易員與事先登記的判定，只是不想光等）：**

- 前向模擬判不出來的程度：用 2026-04～12 每天開一場的重播（15 位各 257 場）估雜訊，就算回測的優勢是真的，2027-03-28 通過的機率只有 8%～17%，跑滿兩年也只有 19%～64%。所以 03-28 只能抓「明顯變差」，不能當成策略成立與否的答案。
- 一次性獨立檢定（假設在資料下載完之前寫下）：12 位 50 幣交易員放到養蠱沒看過的 48 個幣（幣安 USDT 永續、2022 前上市、不在名單內、依現在成交額取前 48；BTC、ETH 只供訊號），2021-01～2026-11 每天一場共 2,150 個開始日。4 倍型存活率 16.5% 對分身 15.1%（+1.3 點，p 0.013）；2 倍型平均 5,495（> 5,000，p < 0.001），對分身 +188（p 0.003）。兩項都過：**交易員的本事不是靠那 50 個幣背出來的**。
- 但同一份結果逐年看，優勢在消失：4 倍型對分身 2021～2024 為 +2.8／+0.4／+3.8／+0.1 點，2025 +0.8、2026 −0.1；2 倍型 6,332／5,601／5,788／5,302／5,150／**4,709**（2026 低於 5,000 也低於分身 4,880）。50 幣本身的 2026-04～12 重播也一樣：4 倍型對分身 Q2 +7.6 點、Q3 +0.2、Q4 +0.1；大幣收益型平均 4,862（分身 5,209）。
- 衰退不是費率閘門能解釋的：費率 > 10% 時對分身的差反而較小（2 倍型 +87 對 +224），高低波動也沒有差別。目前找不到「什麼時候才開」的開關。
- 分身（方向擲硬幣）的平均資金本身就高於 5,000（48 幣上 5,307），所以「平均 > 5,000」不等於方向有本事，要看對分身的差；分身為什麼會高於 5,000 還沒查清楚。

**2026-12-23 備案補查（`scripts/active_checks_20261223/f1.py`、`g2.py`、`g3.py`、`h1.py`；假設都在跑之前寫在腳本開頭，規則照原登記腳本、不調參數）：** 突破訊號和養蠱在 2026 都接近沒有優勢，所以把研究紀錄裡不靠突破順勢、還沒被判死的規則，放到它們從沒看過的 48 個幣上（2020-01～2026-11）各做一次檢定。

| 備案 | 48 個沒看過的幣，全期 | 逐年 | 2026 | 結論 |
|---|---|---|---|---|
| B／K1 橫截面資金費率套息 | 年化 +30.4%、Sharpe 1.04、回撤 41%、p 0.007（Holm 過） | 2020～2025 每年為正（+79／+72／+8／+16／+28／+22%） | **−27%**（同期養蠱 50 幣 +44%、98 幣合併 +18.5%） | 長期有效在新幣上重現；單一幣池一年的結果雜訊很大，幣池放大到 98 幣（每邊約 18 幣）後 Sharpe 1.38、三段都正 |
| C／E2S 散戶多空比反向，只做空側 | 4,313 筆、每筆 +139bp、p < 0.0001（Holm 過） | 2022～2026 每年為正（+379／+33／+29／+167／+168bp） | +168bp | 登記的檢定通過，**但後續對照把它降級了，見下方「備案 C 更正」** |
| E2 多空都做 | 每筆 +37bp、p 0.034 | 2024-25 為負（−17bp） | +50bp | 未通過；多側每筆 −52bp，是拖累 |
| U1L 極負費率後做多 2 天 | 5,147 筆、每筆 +58bp、p 0.028（Holm 不過） | 2021 +7、2025 +35bp | +7bp（養蠱 50 幣 2026：+10bp、p 0.40） | 歷史上有，2026 幾乎沒有 |
| R1 山寨失血（費率閘門關的週） | 年化 +18.8%、Sharpe 0.80、p 0.042（Holm 不過） | 2021 −4% | −3%（養蠱 50 幣 2026：−16%） | 2026 轉負 |
| CE 全市場急跌後多籃子 24 小時 | 55 事件、每事件 +0.056R、p 0.20 | 只有 2024、2025 為正 | 10 事件 −0.06R | 沒有證據 |

- K1 在 98 幣上拆開看：**資金費那一段每年都是正的**（+7.8%～+19.3%／年），輸贏都來自價差那一段（2022～2024 為 −10／−15／−2%）；最大回撤 46%（2023-10～2024-03，單週最差 −20.9%），2024 起最大回撤 26%。空方最常出現的是 BTCDOM、TRB、HOT、ALICE、XMR。
- 注意：這裡的「50 幣」是養蠱的 50 幣名單，不是 K1 原研究的 50 幣（15 幣籃＋35 新幣），所以 50 幣那幾列只當描述。養蠱 50 幣上 K1 全期只有年化 +6%、回撤 82%，和 48 幣差很多：**K1 對幣池很敏感，幣要多**。
- 資料限制：幣是「現在還在交易」的，做空類規則（E2S、R1）因此偏保守、做多類偏樂觀；LUNA 那種歸零只出現在養蠱 50 幣裡。持倉比資料從 2021-12 起（`g1.py` 從 data.binance.vision 抓每日檔）。
- 還沒做：L1 穩定幣供給（要重抓 CoinMetrics 資料，28 天一筆、很慢）。

**備案 C 更正（同日稍晚，`g3.py`、`g4.py`、`j1.py`、`k1.py`）：**

- 每筆 +139bp 裡，約 75bp 是「這幾年任何一天空山寨都賺」。第一次做的安慰劑（`g3.py`，每個幣各自平移訊號日）得到超額 +68bp、p < 0.002，**這個 p 太樂觀**：各自平移打散了「很多幣同一天一起出訊號」的群聚。改成所有幣平移同一個天數（`g4.py`）：超額仍是 +68bp，**p 0.011**；逐年 p 為 2022 0.015、2023 0.065、2024 0.34、2025 0.52、2026 0.20。
- 優勢是「挑對時間」不是「挑對幣」：訊號單同期只比幣池其他幣多 +3.5bp；訊號日之後整個幣池做空平均 +140bp，任意日 +75bp。挑時間的規則換一批幣不算獨立樣本（同一批日子），所以「48 個沒看過的幣」對它的獨立性沒有表面上那麼強。
- 第三批幣（2022-01～2024-06 上市的 60 個，`third60`）上**沒有重現**：每筆 +63bp，低於同期任意日做空的 +106bp，共同平移安慰劑 p 0.69。
- 結論：備案 C 在老幣上有（p 0.011，主要來自 2022、2023），在新幣上沒有；算「有線索、未證實」。前向監控照跑（見下面 crowd_short_monitor），判定看的是對「同期任意一天做空」的超額。

**第三批幣上的橫截面檢定（`k1.py`，假設寫在開頭；2022-07～2026-11）：** K1 單獨在 third60 年化 +12.3%、Sharpe 0.41、p 0.21（2023 −13%，當時只有約 22 個幣；2024～2026 為 +6／+26／+28%），未通過；「反著大戶持倉做」（研究紀錄 E3 的反面，之前沒人檢定過）在 other48 +0.4%、在 third60 +11%（p 0.23），未通過。

**K1 的整體樣子（`k2.py`，描述用）：** 三批單獨看分別是 p 0.007（2026 −27%）、不顯著（養蠱 50 幣，年化 +6%）、不顯著（third60），但只要把幣池合起來就穩：98 幣 Sharpe 1.38、158 幣 Sharpe 1.60（2024 起 1.32，每邊約 30 個幣，2024 起最大回撤 23%、最差一週 −12%）。158 幣逐年淨報酬 +53／+104／−0.5／−1.3／−0.1／+34.5／+28.3%：**2022～2024 連三年打平**，資金費那段每年 +10%～+21%，被價差吃掉。它是目前唯一在 2025、2026 還賺、而且換幣池方向不變的規則，但單一小幣池一年的結果幾乎是擲骰子。`live_trading/live_funding_carry.py` 用的是原研究 50 幣。

**停損點：** 若 12/28 執行檢查不通過，先修程式，前向模擬的日期不重來（事先登記的開始日不變）。若到 2027-03-28 主案 A 正式判定不成立，且 B 的前向追蹤也是負的，研究紀錄的總結就是「有狂熱才有錢」：在費率回到 10% 以上之前，沒有任何備案有證據支持。

### signal_live.py / signal_monitor.py — 即時進場訊號（2026-12-22）

回答「現在能不能進場、做多還是做空、停損停利放哪」，並在時機到時用 Telegram 通知。唯讀、不下單。`signal_live.py` 是常駐程式：每根 15 分 K 收盤後直接向幣安抓 BTC、ETH 的 K 線、判斷、發通知（原本靠排程要 1～3 分鐘）。歷史資料仍來自 `survival_monitor.py` 的檔案；50 幣爆量 S1 也等那個檔案，約慢 1～2 分鐘。

| 訊號 | 幣 | 條件 | 停損／停利 |
|---|---|---|---|
| 突破＋爆量（PC、PA，大幣收益型 C、A 的進場規則） | 只有 BTC、ETH | 15 分收盤突破 24 小時（或 4 小時）高低點，且 4 小時內有 1H RSI >70／<30＋量 >2 倍同方向 | 0.5（0.75）× 日波動＝1R；停利 5R（3.35R）；停損跟在最佳收盤後 2R；最長 240（24）小時 |
| 爆量順勢 S1（P6） | 50 幣 | BTC 費率 30 日年化 >10% 才啟用；1H 量比 > 凍結門檻；不逆套息 | 2×／4× ATR，固定不動，最長 7 天 |

- **預告**：收盤前 2 分鐘假設現在就收盤先算一次，可能成立就發 👀，沒成立會通知取消。近 180 天（1 分 K 重算）84% 會成立、抓到 88% 的訊號。
- **Telegram 指令**（長輪詢，馬上回）：`/now` 目前判斷與還缺的條件；`多 BTC 45600`／`空 SOL 130` 算自己那筆單的停損停利；`/help`。
- **主動通知**：新訊號 → 成交／1 小時沒成交取消 → 停損移動（每 0.5R）→ 出場。收盤後超過 5 分鐘才算出來的訊號不發（電腦關機、斷線）。
- **成績**（`signal_backtest.py` → `signal_stats.json`，通知裡引用同一份）：BTC、ETH 2020-06～2026-12 共 1,166 筆，勝率 32%，扣手續費、滑價、資金費後平均 +0.20R（以天分群 t 2.9；隨機方向 +0.01R）；2025 起約 +0.11R，統計上分不出是不是 0。最大回撤 37R、最長連虧 19 筆。
- **下單延遲**（`signal_delay.py` → `signal_delay.json`，1 分 K 重算；通知引用 2 分鐘那列）：收盤後 0／2／5／15 分鐘掛限價，全期每筆 +0.22／+0.19／+0.15／+0.14R，2025 起 +0.12／+0.06／+0.02／−0.01R。所以 5 分鐘內沒掛就跳過。
- **要打折**：規則參數就是在這段歷史上挑出來的（樣本內）。同樣規則套到其他 48 幣，2025 年起 8,055 筆平均 +0.006R，等於沒有優勢，所以不對其他幣發。沒有事先登記檢定，不算研究結論；真正的驗證是上線後的紀錄。
- **30 天＋3 天趨勢標示**（2026-12-23）：通知和 `/now` 會寫這筆是順或逆 30 天漲跌方向、3 天回歸線方向，不影響訊號。兩個都順的單回測 +0.47R（2025 起 +0.45R），都逆 −0.33R（−0.57R）；3 天是從約 60 個短期指標裡挑的，會偏樂觀。回測（收盤後 2 分鐘掛單）2025 年起順勢 +0.28R、逆勢 −0.41R；但 30 天是試過 7 種天數裡最好的，套到其他 48 幣沒有效果，不算證實。
- **開單前評估** `trade_check.py`（2026-12-29）：自己隨時想開單時傳「想多 BTC」「想空 NEAR」（任何幣安永續；也可以 `/check 多 btc`）。回覆四段：現在的情境、歷史上同情境進場的結果與判讀（🟢 順風／⚪ 沒有優勢／🔴 逆風）、如果還是要做的停損停利與倉位算法、冷靜檢查（24 小時內問了幾次、記了幾筆單、幾筆已碰停損；停損 1 筆、2 筆、問超過 4 次各有提醒）。唯讀、不下單。傳「多 BTC 45600」時會順便把這筆記進 `state/own_trades.json`（只用於冷靜檢查）。
  - **進場之後**：傳「多 BTC 45600」（任何幣安永續）會記下這筆並回停損停利；planner 每分鐘用幣安 15 分 K 照同一個框架重走一遍（停利 5R、獲利後停損跟在最佳收盤後 2R、最長 240 小時），停損移動達 0.25R、碰停損、到停利、到期時各發一則 Telegram。`/pos` 看進行中和已結束的單（R 未扣手續費），「平 BTC」標成自己平倉。同一個幣再記一筆會取代前一筆。進場那根 15 分 K 內的走勢不算（看不出先後）。
  - **情境分三件事**（切點事先定死）：趨勢＝雙順／混合／雙逆（30 天漲跌、3 天回歸線）；1 小時 RSI＝追（往進場方向過熱，>70 做多／<30 做空）／中性／接刀（反方向極端）；位置＝現價在 24 小時區間裡貼近進場方向那端 20%／中段／另一頭。山寨幣多一項：三天漲跌超過 30% 算暴漲／暴跌。
  - **歷史表怎麼來的**（`scripts/active_checks_20261223/q1.py`、`q2.py`，假設寫在檔頭）：每小時（山寨每 4 小時）假設市價做多、做空各一次，1R = 0.5 × 日波動，停利 5R、獲利後停損跟在最佳收盤後 2R、最長 240 小時，扣吃單手續費、滑價（BTC/ETH 0.03%、山寨 0.06%）、資金費。BTC/ETH 用 2013～2026 共 41.7 萬次、分 5 段時期；山寨用 96 個幣 2020～2026 共 226 萬次、分 3 段。判讀規則寫死：順風＝平均 R > 0、以日分群 t > 2、各段幾乎都為正（5 段至少 4 段／3 段全部）；逆風＝反過來；其餘沒有優勢。
  - **BTC/ETH 的結果**：任何時間進場平均 −0.02R（勝率 28%）。雙順 +0.12R（t +4.9，5 段 4 段正，但 2020 年後只有 −0.02／+0.02／+0.05R）、混合 −0.03R、雙逆 −0.16R（5 段全負）。「追」+0.12R（5 段全正）、「接刀」−0.27R（t −10，5 段全負）。27 格裡順風的只有雙順＋追（貼近突破 +0.19R、區間中段 +0.44R）和雙順＋中性＋貼近突破（+0.23R）——也就是突破訊號本來在抓的情境；雙逆的每一格、接刀的每一格都是負的。停利 2R、最長一天的短打幾乎每格都是負的。
  - **山寨幣的結果**：沒有任何一格為正。全部平均 −0.10R（t −10.9），做多 −0.16R、做空 −0.03R；雙順也是 −0.06R。三天暴漲後追多 −0.06R、暴漲後放空 −0.14R（t −4.7，3 段全負）、暴跌後放空 −0.37R；暴跌後做多 +0.18R 但只有 225 天、t +1.3，不算數。NEAR 單看 −0.08R、ADA −0.07R。所以對山寨幣這個工具只會回答「沒有優勢」或「逆風」，用途是擋掉明顯不該做的單和把停損、倉位算好。
  - **妖幣細看**（`q4.py`，描述用）：同樣 96 個山寨，只看剛大漲大跌的時點。24 小時漲 20～50% 後追多 −0.06R、放空 −0.13R（t −3.6）；漲 50% 以上追多 −0.07R、放空 −0.04R；三天漲 50～100% 追多 −0.02R、放空 −0.15R（t −4.0）；三天翻倍以上追多 −0.14R、放空 −0.04R；24 小時跌 20% 以上後放空 −0.34R（t −3.2）、做多 +0.14R（t +1.1，394 天，不算數）。沒有一個方向是正的；最穩定虧的是「暴漲後放空」和「暴跌後追空」。這些時點的 1R 距離中位數是 5～8%，倉位要比平常小很多。這 96 個幣都是上市已久的；剛上市就暴漲的新幣不在資料裡。
  - **資金費**：回覆會列最近 6 次資金費換算的每日成本（以 R 計），每天超過 0.15R 會警告只適合短抱。
  - **前後兩段一致嗎**（`q3.py`，事後補查）：BTC/ETH 各格用 2013～2019 的平均 R 排序，和 2020～2026 的等級相關 0.87，19 格裡 15 格同號。舊資料為負的 11 格在 2020～2026 平均 −0.16R（2025 起 −0.17R），所以「逆風」很可靠；舊資料為正的 8 格在 2020～2026 合計只有 −0.05R，只有雙順＋追的兩格守住（+0.43、+0.14R），雙順＋中性＋貼近突破從 +0.43 掉到 +0.05R。結論：這個工具說「不要做」比說「可以做」可信得多；回覆裡順風的格子若 2025 年起不到長期一半會另外標註。不是順風時，回覆會寫這個方向要等到什麼條件（RSI、價位）歷史上才是順風。
  - **限制**：每小時一筆的樣本彼此高度重疊（所以用天分群算 t）；分類是我事前定的 27 格，沒有另外留資料驗證格子的排序；出場用固定框架，沒有涵蓋你自己看盤的判斷。這是歷史統計，不是對單筆結果的預測，也不是投資建議。
- **服務健康檢查** `health.py`（2026-12-25）：傳 `/health` 列出即時訊號、Planner、行情更新、背景對照、備案 C、備案 B 各自多久前更新過。任何一項過期（依序 5 分鐘、5 分鐘、20 分鐘、25 分鐘、26 小時、26 小時）且持續一段時間（2～10 分鐘，備案 B、C 1 小時；給開機後補跑的時間，避免每次開機誤報）就發一則 Telegram，恢復再發一則。planner 每分鐘檢查其他四項；planner 自己停了由常駐的 `signal_live.py` 發。兩支同時都停（例如沒登入 Windows）就沒有人能通知，只能靠 `/health` 沒回應來發現。
- **備案 C 每日監控** `crowd_short_monitor.py`（2026-12-23，排程 `PaperTrading-CrowdShort` 每天台北 08:10，`pythonw.exe`、`-StartWhenAvailable`）：91 個幣（養蠱 50＋另外 48 裡還在交易的），每天 UTC 00:00 收盤後算散戶多空比對自己 90 天的 z，z > 1 記一筆做空、抱 5 天；有新訊號或有單到期才發一則 Telegram，傳 `/crowd` 看全部。唯讀、不下單。前向紀錄從 2026-12-01 起（12-01～12-22 補算，之後即時），寫 `state/crowd_short.json`、`state/crowd_short_trades.csv`。判定指標是「超額」＝訊號單每筆平均 − 同期幣池任意一天做空 5 天的平均；判定線（寫死）：停損＝真有 +0.68% 超額時的 5% 分位、確認＝沒有擇時本事時的 95% 分位，第 91／182／365 天判定（2027-03-02、06-01、12-01）。就算是真的，一年後超過確認線的機率約 24%，所以它主要用來抓「明顯不行」。補算的 12-01～12-22：73 筆、每筆 +4.51%、同期任意做空 +1.04%（只有三週、一段行情，不代表什麼）。
- **備案 B 每週紙上追蹤** `carry_monitor.py`（2026-12-29，排程 `PaperTrading-Carry` 每天台北 08:20，`pythonw.exe`、`-StartWhenAvailable`）：橫截面資金費率套息（K1），158 幣裡還在交易的 151 個。每週日 UTC 收盤（台北週一 08:00）換倉：分數＝過去 7 天每日資金費合計的平均，做多最低 20%、做空最高 20%（每邊約 30 個），各 0.5、等權，權重變動每邊扣 0.07%。每天更新這週暫計，只有換倉那天發一則 Telegram（上週結果、累計、這週兩邊名單）；傳 `/carry` 看全部。唯讀、不下單。寫 `state/carry.json`、`state/carry_weeks.csv`。
  - **和回測核對過**：用幣安 API 資料重算 2026-10-04～11-22 共 8 週，選出的幣和每週價差、資金費、成本與研究回測（`k2.py`）逐週相同到小數第三位。和回測的三個差別寫在程式開頭：資金費只算進場後實際拿得到的（每週約少 0.02%）；不知道哪個幣會在週內下市；分數相同時固定照幣池順序（很多幣費率貼在預設 0.01%，同分很常見，回測在同分時的先後是偶然的，2026-09-27 那週因此選到不同的做空名單）。
  - **判定線（2026-12-29 訂，之後不改）**：用回測 2024 年起的水準（每週 +0.415%、標準差 2.269%，151 週）。停損線＝真有這個優勢時累計報酬的 5% 分位，確認線＝沒優勢時的 95% 分位；只在第 13、26、52 週結束判定（2027-02-28、05-30、11-28 收盤）：停損 −8.1／−8.2／−5.3%，確認 +13.5／+19.0／+26.9%。就算是真的，一年後過確認線的機率約 37%。
  - **前向紀錄從 2026-11-29 那次換倉起**（回測資料到 11-30；到 12-27 那次換倉為止是補算，2027-01-03 起即時）。補算的前 4 週：−3.5、−2.1、+1.0、−0.6%，累計 −5.26%（價差 −6.17、資金費 +1.14、成本 −0.23），第 4 週的停損線是 −5.8%，還在兩線之間但已經貼近。資金費照預期在收，虧的是價差（做多的低費率幣跌得比做空的多）。
- **養蠱每週報告**（2026-12-29）：planner 每週一台北 09:00 之後自動發一次各組已結束場次對照警戒線的表（`survival_checkpoint.results`，只報告、不判定），傳 `/survival` 隨時看。12/28 的一次性檢查訊息因為子程序用 cp950 輸出而變成亂碼、警戒表整段被漏掉，已改成指定 UTF-8。
- **背景對照 5R／10R／順勢／雙順**（`signal_compare.py`，2026-12-22 台北 20:00 起，不發通知）：同一套進場，一邊是現行出場，一邊把 PC 改成停利 10R、停損不移動，另一邊是現行出場但跳過逆 30 天趨勢的訊號（12/23 加入，規則在 12/22 定好），還有一組 30 天和 3 天都順才做（12/23 加入）；各自走完整流程，比總 R。planner 在行情更新後整段重算，寫 `state/signal_compare.json`、`state/signal_compare.csv`；傳 `/compare` 看結果。判定用「收盤後 2 分鐘掛單」那欄（R2）。
  - 事先講好：歷史上 10R 每月平均多 2.25R，但每月差距的標準差 9.5R，照這個大小約要 70 個月才分得出來，所以幾個月的對照**不能證明** 10R 比較好。它能看的是即時流程下 10R 有沒有明顯走樣、連虧和回撤撐不撐得住。`signal_compare.py --history` 可重算。
  - **判定線（2026-12-23 訂，之後不改）**：光等對照組不會有答案（照 2025 年以來的波動，跑 12 個月後現行 5R 只有 15% 的機率能和運氣分開，雙順 46%），所以把判定寫死。停損線＝策略維持 2025 年以來水準時累計 R 的 5% 分位；確認線＝完全沒優勢時的 95% 分位（2025-01～2026-12 每日 R、以週為區塊重抽 2 萬次）。只在三個日子判定：2027-03-23、2027-06-22、2027-12-22（第 91、182、365 天）；其他時候 `/compare` 只顯示位置。

    | | 第 91 天 停損／確認 | 第 182 天 | 第 365 天 |
    |---|---|---|---|
    | 5R（現行） | −20.9R／+29.8R | −27.7R／+41.5R | −32.6R／+57.7R |
    | 雙順 | −8.8R／+23.8R | −6.9R／+32.5R | +1.6R／+44.7R |

    判定日跌破停損線＝那個做法判定失效、停用；超過確認線＝判定有效；在中間＝還分不出來，繼續到下一個判定日。第 365 天還在中間就是「沒有證實」，不再延長。
  - **2026-12-24 優化重測（`scripts/active_checks_20261223/m0_fetch.py`、`m1.py`～`m3.py`；假設寫在 `m1.py` 開頭）**：把當初在 BTC／ETH 2020～2026 上挑出來的七項優化原封不動拿到別的資料上：Bitfinex BTC／ETH 2013-04～2017-08（完全沒用過，487 筆）、幣安現貨 2017-08～2019-12（只測過雙順，334 筆）、另外 48 幣與養蠱 48 幣 2020～2026（現行規則在這些幣上本來就沒優勢）。差＝該做法總 R − 現行總 R，p 用每日差以 10 天為區塊重抽。

    | 優化 | 2013–17 | 2017–19 | BTC/ETH 2020–24（挑參數用） | 2025–26 | 四組山寨（方向） | 結論 |
    |---|---|---|---|---|---|---|
    | 10R、停損不移動 | +196R（p<0.001） | +106R（p 0.006） | +130R（0.06） | +48R（0.16） | 4／4 為正 | **重現** |
    | 順勢（30 天） | −10R | −14R | +10R | +25R | 2／4 | 沒重現（總 R） |
    | 雙順（30 天＋3 天） | −13R | −14R | +6R | +44R | 2／4 | 總 R 沒重現；回撤變小在 8 組裡 7 組成立 |
    | RSI 走反就退場 | −3R | −5R | +10R | +2R | 3／4，都很小 | 沒重現 |
    | 12 小時沒到 +1R 就出場 | +1R | +12R | +8R | +12R | 2／4 | 小、方向大致為正，分不出來 |
    | 波動在一年內前 10% 高不做 | −8R | +10R（0.009） | +23R（0.02） | +7R | 4／4 | 8 組裡 7 組為正，幅度小 |
    | 最長抱 48 小時 | +5R | +5R | +8R | +4R | 2／4 | 沒差 |

    - 10R 的拆解（`m3.py`，描述）：2013–17 現行 +41R → 5R 不移動 +87R → 7.5R +163R → 10R +237R → 15R +300R；2017–19 為 +72／+88／+137／+178／+195R。停利放遠但照舊 2R 移動停損則沒用（2013–17 +29R），所以起作用的是「停損不跟上來」加「停利放遠」一起。不靠少數幾筆（拿掉最大 5 筆後 2013–17 仍 +186R、現行 +16R），多空、BTC／ETH 都為正，2013～2025 每年都不輸現行太多、多數年份贏。代價：勝率從 31～34% 掉到約 20%，最長連虧 17～36 筆，2025–26 回撤 57R（現行 37R），**2026 年 −1R（現行 +17R）**。
    - 互相印證：10R 多出來的 R 在四段 BTC／ETH 資料裡都集中在雙順單（雙順單 +132／+70／+122／+76R，非雙順單 +81／+19／+52／−42R）。也就是「順著 30 天和 3 天趨勢的突破比較會走遠」這件事有重現，但用 5R＋移動停損的出場吃不到，所以雙順過濾單獨看沒有多賺。「雙順＋10R」：2013–17 +159R（回撤 30R）、2017–19 +129R（回撤 12R）、2020–24 +319R（16R）、2025–26 +161R（20R，2026 年 +36R）；這個組合是看完結果才拼的，不算檢定。
    - 雙逆單（30 天、3 天都逆）每筆：2013–17 −0.29R（t −2.1）、2017–19 +0.02R、2020–24 −0.25R、2025–26 −0.25R；山寨幣上沒有這個現象。
    - 「順勢機率太低就放棄」那類提前退場（RSI、12 小時未到 1R）在新資料上沒有幫助，和 10R 的結果是同一件事的兩面：這套進場賺的是少數走很遠的單，提早處理部位（移動停損、提前退場）都是在砍那幾筆。
    - 沒重測：同時出訊號的後到單（2013–17 ETH 只有一年資料）、下單延遲（沒有 1 分 K）。Bitfinex 沒成交的 K 沿用前收；山寨幣滑價照 0.03% 算，偏樂觀。
  - **2026-12-24 加第五組「雙順10R」**（雙順進場＋10R、停損不移動）。判定線同樣做法（`n1.py`）：第 91／182／365 天停損 −10.7／−5.0／+15.2R、確認 +38.0／+52.4／+72.7R；若維持 2025 年以來水準，一年後超過確認線的機率 57%。這組是看過重測才拼的，基準偏樂觀，所以停損線偏嚴。加入前 12/22 以來沒有任何雙順訊號，沒有回頭補單。
  - **2026-12-24 停損後二次進場（`p1.py`，假設寫在開頭）**：虧損停損後 4／24／72 小時內，同方向只補一次；RE-A＝15m 收盤站回原進場價就再進，RE-B＝再次突破（不要求 RSI＋爆量）。現行 5R 與順勢 5R 各測，共 12 個比較 × 4 段資料。
    - 虧損停損的單有 60～68% 會在 24 小時內收盤站回原進場價（四段資料都一樣），所以「被掃掉後又回來」是常態。
    - 但補進去的單沒有比較好：現行 5R 的 RE-A 24h 在四段（2013–17／2017–19／2020–24／2025–26）每筆 −0.05／+0.13／+0.19／+0.02R，總 R 的差 −20／+22／−10／−20R，回撤多半變大（2013–17 由 35R 到 59R，2025–26 由 37R 到 52R）。RE-B 也是正負各半。
    - 12 個裡最好的是「順勢 5R＋RE-A 72h」：二次進場單四段每筆 +0.12／+0.28／+0.35／+0.28R（t 0.7～2.2），總 R 的差 −3／+31／+23／+9R。四段同向，但這是 12 個裡挑的、沒有一段單獨顯著，算線索，不採用。
    - 和 10R 的結果互相印證：問題出在停損被雜訊掃到，而不是方向看錯。「停損不移動」直接處理這件事，重現得比「掃掉再補進」清楚得多。
  - 訂線時一併查到的事（2026-12-23）：現行規則每筆淨利逐年下滑（2020 +0.37R、2023 +0.34R、2024 +0.20R、2025 +0.11R、2026 +0.10R；2026 成本 0.08R，吃掉毛利 45%），2026 年任取 180 天有 70% 是虧的。雙順過濾拿到挑選時沒用過的 2018-01～2019-12 幣安現貨 BTC、ETH 上一次性檢定：現行 324 筆 +0.21R、總 +68R、回撤 18R；雙順 190 筆 +0.31R、總 +59R、回撤 10R；雙順單比其餘單高 0.11R 但 t 只有 0.51。也就是回撤變小有重現，「多賺」沒有重現。BTC、ETH 同向重疊的單結果相關 0.47，後到那筆的期望值和單獨的差不多：兩筆都做是兩倍風險，不是漏洞。
- **檔案**：`signal_rules.py`（規則，回測與即時共用）、`signal_monitor.py`（判斷與文字）、`signal_live.py`（常駐）、`signal_backtest.py`、`signal_stats.json`；狀態在 `state/signal_snapshot.json` 、`state/live_state.json`、`state/live_heartbeat.json`、`state/tg_offset.json`。
- **排程**：每分鐘嘗試啟動，已在跑就略過，所以當掉後一分鐘內會回來；程式檔有改會自己重啟。心跳停 5 分鐘由 `planner.py` 發警告。

```powershell
$repo = "C:\Users\User\Documents\ai_crypto_strategy\paper_trading"
$pyw = (Resolve-Path "$repo\..\venv\Scripts\pythonw.exe").Path
$set = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
$a = New-ScheduledTaskAction -Execute $pyw -Argument "signal_live.py" -WorkingDirectory $repo
$t = New-ScheduledTaskTrigger -Once -At (Get-Date -Second 10) -RepetitionInterval (New-TimeSpan -Minutes 1) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-SignalLive" -Action $a -Trigger $t -Settings $set
```

### planner.py — 策略規劃台（2026-12-21）

唯讀。排程 `PaperTrading-Planner` 每分鐘用 `pythonw.exe` 跑一次（不開視窗）：

- **儀表板** `state/planner.html`：市場狀態（BTC 價格、資金費率 30 日年化與 10% 閘門、7 日波動對一年中位）、五組交易員每場挑戰的資金條、備案 A～D 現況（會查本機有沒有對應排程）、決策日程，加上情境試算器。模擬盤狀態一更新就重建。
- **Telegram**（由 `signal_live.py` 收訊息，只回應 `.env` 的 `TELEGRAM_CHAT_ID`）：傳 `/status` 收到模擬盤文字摘要和整頁儀表板檔；進場判斷用 `/now`（見上一節）。
- **提醒**（只在變化時）：費率閘門開／關、模擬盤停擺／恢復、2026-12-28 台北 09:00 起自動跑 `survival_checkpoint.py --until 2026-12-27` 並發結論、2027-03-28 正式判定日。
- **情境試算器**：資料是 `planner_backtest.json`（`build_planner_data.py` 從 `scripts/survival/*/wf_*.json` 整理，五組的平均值已核對研究紀錄）。手機版是 claude.ai 上的私人 artifact「策略規劃台」，用 `planner.py --artifact DIR` 產生。

```powershell
$repo = "C:\Users\User\Documents\ai_crypto_strategy\paper_trading"
$pyw = (Resolve-Path "$repo\..\venv\Scripts\pythonw.exe").Path
$set = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
$a = New-ScheduledTaskAction -Execute $pyw -Argument "planner.py" -WorkingDirectory $repo
$t = New-ScheduledTaskTrigger -Once -At (Get-Date -Second 30) -RepetitionInterval (New-TimeSpan -Minutes 1) -RepetitionDuration (New-TimeSpan -Days 3650)
Register-ScheduledTask -TaskName "PaperTrading-Planner" -Action $a -Trigger $t -Settings $set
```

## Timezone

Every timestamp inside `state/*.json` and `*_trades_log.csv` is UTC (as ccxt/Binance returns it) and MUST stay that way — internal logic (cooldowns, max-hold windows, `last_processed` comparisons) is keyed on it. Telegram messages are display-only, though, so `src/tz.py`'s `fmt_taipei()` converts just the printed text to Taiwan local time (fixed +8h, no DST in Taiwan) before it goes into a message string. Added 2026-09-09 after a live entry notification showed a raw UTC time and read as 8 hours off local. If a new message string is added anywhere in `momentum_monitor*.py`, wrap any timestamp going into it with `fmt_taipei()` too.

## Dollar-denominated sizing in Telegram messages

Every entry/pyramid-add message (`momentum_monitor.py`/`v2`/`v3`) now also shows a risk amount, suggested quantity, and notional value in USD, e.g. `風險金額: $20.00（模擬本金 $1,000 的 2%）  建議部位: 155.5556（名目 $403.36）`. This comes from a `REFERENCE_CAPITAL_USD = 1000` constant (each script's own copy, added 2026-09-09) fed through `position_size_usd()`: `risk_usd = REFERENCE_CAPITAL_USD * BASE_RISK_PER_TRADE` (2%), then `qty = risk_usd / |entry_price - sl_price|`, `notional = qty * entry_price` — i.e. "if you actually had $1,000 and wanted to risk exactly 2% of it on this trade, this is the size that puts your stop-loss at that exact dollar loss." **Display-only**: `cumulative_pnl_pct`/`n_closed` and everything in `state/*.json` and the trade-log CSVs still track P&L purely in percentage terms, same as before — changing `REFERENCE_CAPITAL_USD` only changes what the Telegram text shows, not any stored number. To use a different assumed capital, edit the constant in whichever monitor(s) you want and don't forget it's duplicated three times (one per script, matching this codebase's existing pattern of not sharing state between v1/v2/v3).

## Known bug fixed: v2's look-ahead SL on the original leg (2026-09-10)

`momentum_monitor_v2.py`'s new-entry code sets `ts = df['timestamp'].iloc[i]` (the trigger 1H bar's OPEN time, ccxt convention) but `entry_price = df['close'].iloc[i]` — that same bar's CLOSE, only known/actionable an hour later, at `ts + 1h`. The bug: `entry_time`/`last_checked` were stored as `str(ts)` instead of `str(ts + 1h)`, and `process_position()`'s 1-minute SL/TP scan starts from `last_checked` — so it was re-checking price action from the entry bar's OWN hour, i.e. BEFORE the position could have actually existed. Caught in production on 2026-09-10 when BTC/ETH/SOL short legs all logged `entry_time == exit_time` (an instant SL that's impossible in real trading — you can't be stopped out before you've entered). Fixed by storing `entry_moment = ts + pd.Timedelta(hours=1)` instead. `momentum_monitor.py` (v1) uses the same `ts` convention for `entry_time` but is NOT affected the same way — its SL/TP scan matches bars by that same `ts` key and explicitly starts at `entry_idx + 1`, so it never evaluates the trigger bar itself; only its Telegram display was off by an hour, cosmetically fixed alongside this (state/log `entry_time` there is left as `ts`, since it's still used as a bar-matching key). `momentum_monitor_v3.py` was never affected — its `entry_time` is already a real 1-minute clock timestamp from the moment the anticipatory trigger fired, not a 1H bar's open time.

## Known bug fixed: v3's wrong-side threshold when RSI already past 70/30 (2026-09-19)

`momentum_monitor_v3.py`'s `detect_entry()` solved `threshold_price()` for both the long (RSI=70) and short (RSI=30) sides on every hour, with no check on which side the LAST CLOSED bar's own RSI was already on. During a strong sustained trend, RSI routinely stays above 70 (or below 30) for many hours in a row — exactly the regime this momentum-continuation strategy targets — and solving "what price makes RSI=70" starting from an already-overbought state yields a price on the WRONG side of the current close (e.g. a long threshold BELOW the market), which the very next candle then "touches" almost trivially, producing an entry with no real relationship to an actual breakout. Caught 2026-09-19 after the user noticed a live NEAR entry recorded @3.5211 while the market was trading ~3.70-3.75 — NEAR's RSI had already been above 70 for 5 straight hours by the time that threshold was solved. Auditing the trade history found 12/32 (37.5%) of v3's live trades and 209/754 (27.7%) of the just-completed holdout validation run were affected the same way, invalidating that holdout result (redone after the fix — see `RESEARCH_FINDINGS.md` and v3's own docstring for the corrected, much weaker numbers). Fixed by adding a "fresh cross only" guard before solving either threshold — the same discipline `find_triggers()` (used by v1/v2/v4/v5/v6's entry logic) already applies on closed bars — so a side is only considered when the last closed bar's own RSI hasn't already crossed it. A position opened before this fix keeps its already-recorded (possibly mispriced) entry; only NEW entries after 2026-09-19 are affected by the fix.

## Monitoring & auto-healing

`watchdog.py` (see above) is the only auto-healing in place, and it only heals the failure modes already seen in production, not a general-purpose supervisor. It does NOT: restart a hung monitor process automatically, validate that a monitor's *logic* is producing correct signals, or catch a monitor that's running successfully but silently wrong (e.g. computing a bad price). Those still require a human glancing at Telegram / the state files / `RESEARCH_FINDINGS.md` periodically. If a new failure mode shows up, extend `watchdog.py`'s checks rather than starting a second, separate watchdog.

Not registered automatically — run this (or have it run) once the manual test runs above all completed cleanly.

## State files (`state/`, gitignored)

- `momentum_state.json` / `momentum_v2_state.json` / ... / `momentum_v8_state.json` / `funding_state.json` — current open paper positions / on-off status and cumulative paper P&L, one file per monitor (v1-v8 each track a completely independent record). Safe to delete to reset (loses that monitor's paper track record).
- `momentum_trades_log.csv` / `momentum_v2_trades_log.csv` / ... / `momentum_v8_trades_log.csv` / `funding_events_log.csv` — append-only history of every simulated close / regime toggle. v3/v7's logs include a `VOL_UNCONFIRMED` reason for entries whose real-time volume projection didn't hold up once the entry hour actually closed.
- Not in git, so a freshly-cloned machine starts with empty state (see "Bootstrapping" above) -- it does not inherit any other machine's paper-trading history.

## Position sizing / risk cap

Momentum monitor sizing is fixed-notional (2% of a fixed reference capital per trade) per the correction in `scripts/dev_momentum_fixed_notional.py` — not the original backtest's compounding number. New signals are gated by a correlation-aware portfolio-risk budget (`RISK_BUDGET = 3.0`, see `scripts/dev_momentum_portfolio_risk.py`) instead of a flat headcount cap: same-direction positions in correlated symbols (the 5 symbols' daily returns run 0.55-0.80 correlated) count for more than one slot each, opposite-direction ("hedging") positions count for less. A flat `MAX_CONCURRENT(_GROUPS) = 5` is still kept as an absolute backstop underneath the risk budget.

## Known limitations (carried over from `DEPLOYMENT_RISK_ASSESSMENT.md`)

- Neither monitor simulates margin/liquidation, execution slippage, or exchange/counterparty risk — see the risk assessment for what real deployment still needs to account for.
- Funding monitor's paper P&L doesn't include the resimulated fixed-notional sizing work — it directly sums the raw funding-rate percentages exactly as `dev_funding_carry.py`'s conditional() variant does.
- BTC exclusion was considered (dev-window backtests showed it as a drag) but shelved: it contradicted the actual holdout run, where BTC was the single best-performing symbol. That contradiction turned out to be explained by the per-symbol tercile fix above, not a reason to exclude BTC — see `RESEARCH_FINDINGS.md`'s 2026-09-08 audit section for the full account.
