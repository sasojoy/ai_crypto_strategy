"""
PRE-REGISTERED TEST, round 29 CE (RESEARCH_FINDINGS.md "第二十九輪"). DEV DATES ONLY (2020-01..2025-12).
Market-wide crash -> long for 24 h, counted PER EVENT (1R per event). Usage: prereg_ta_crashevent.py selftest | calib | run

Why: round 28 found longs after a 24 h drop of 3-4 sigma positive in both coin pools (+0.08..+0.17R per trade,
24 h hold), only when BTC fell too, and 254 of 265R on the best 5 days. Summing 50 coins on a crash day lets a
few days decide everything. Here every event carries the same risk (the basket's mean R), which asks whether
the rebound is a property of most events or of the few largest.
CHOSEN AFTER SEEING ROUND 28 ON THE SAME DATES (trigger, 24 h hold instead of 48 h): a pass here is contaminated
and only qualifies for a separately registered 2026 test.

4H bars (frozen builders). z = BTC's 24 h log return / (sd * sqrt(6)), sd from the 180 one-bar returns ending
6 bars earlier (round 28's definition, imported). Event k: BTC's z crosses below -k (k = 3, 4); an event within
6 bars of the previous taken event is skipped (the basket is still in the trade).
At the close of the event bar every coin of the basket goes long: stop 3 ATR(14, 4H) of its own, no target,
exit at the close 6 bars later, cost 0.14 %, funding paid, 1R = 3 ATR (frozen kernel). The event's result =
mean R of the basket's coins (equal risk, total 1R per event).
Baskets: BTC alone, the 50 DEV coins, the 54 new coins.  Series: k {3, 4} x 3 baskets = 6.

Test (replaces the round-8 block bootstrap, which passed 2 of 19 random-event runs with only 25-52 events):
the same long is computed at EVERY BTC bar; the null moves the whole set of event times by one random circular
shift (5,000 shifts), which keeps the number of events and their clustering and breaks only their link to the
crash. Statistic per series = mean R per event; studentised by the null's mean and sd; the adjusted p of a
series = share of shifts whose largest studentised statistic over the 6 series is >= its own.
H_CE pass = adjusted p < 0.05 AND mean R per event > 0 in 2020-23 and in 2024-25 AND, for the same k, the
50-coin and 54-coin baskets both > 0 in both periods.
Secondary (no verdict): events and mean R per year, share of events > 0, best / worst 5 events, the null's mean
(what going long the basket at an arbitrary time earns).
Calibration (calib): 400 sets of random event bars at the real counts, each put through the same test.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
sys.argv = sys.argv[:1]

import prereg_ta_shock as SK  # noqa: E402  (frozen round 28: zscore, btc_z; imports the frozen builders)

SH, T, X = SK.SH, SK.T, SK.X
KS, BASKETS = (3, 4), ('BTC', 'P50', 'P54')
SERIES = [(k, b) for k in KS for b in BASKETS]
ALPHA, SEED, N_SHIFT, N_CAL, WARM, HOLD, SLM = 0.05, 20261216, 5000, 400, SK.WARM, 6, 3.0


def thin(e):
    """Drop events within HOLD bars of the previous kept one."""
    out, last = np.zeros(len(e), bool), -10 ** 9
    for i in np.where(e)[0]:
        if i - last > HOLD:
            out[i], last = True, i
    return out


def events(zb):
    z, zp = zb.values, zb.shift(1).values
    return {k: thin((z <= -k) & (zp > -k) & (np.arange(len(z)) >= WARM)) for k in KS}


def every_bar(a, atr, fcum):
    """R of the long at every bar (the kernel takes one trade at a time, so 7 interleaved passes)."""
    n = len(a['close'])
    r = np.full(n, np.nan)
    for j in range(HOLD + 1):
        sig = np.ascontiguousarray(np.arange(n) % (HOLD + 1) == j)
        idx, out = T.run_system(sig, 1, a['open'], a['high'], a['low'], a['close'], atr, fcum, SLM, 0.0, HOLD, T.COST, WARM)
        r[idx] = out
    return r


def basket_grid(grid):
    """Mean R per BTC bar for each basket (NaN where no coin of the basket has a trade)."""
    tot = {b: np.zeros(len(grid)) for b in BASKETS}
    cnt = {b: np.zeros(len(grid)) for b in BASKETS}
    for b, pool in [(b, 'P50') for b in SH.universe()] + [(b, 'P54') for b in SH.NEW]:
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == 'P50' else SH.frame_new(b)
        r = pd.Series(every_bar(a, atr, fcum), index=close_t).reindex(grid).values
        m = np.isfinite(r)
        for key in ([pool, 'BTC'] if b == 'BTC' else [pool]):
            tot[key][m] += r[m]
            cnt[key][m] += 1
    return {b: np.where(cnt[b] > 0, tot[b] / np.maximum(cnt[b], 1), np.nan) for b in BASKETS}


def test(M, ev, rng):
    """Returns per series: n, mean, studentised stat, adjusted p, null mean; M: {basket: R per bar}, ev: {k: bool per bar}."""
    lo = WARM
    n = len(next(iter(M.values()))) - lo
    shifts = rng.integers(1, n, N_SHIFT)
    real, null = np.zeros(len(SERIES)), np.zeros((N_SHIFT, len(SERIES)))
    cnt = np.zeros(len(SERIES), int)
    for j, (k, b) in enumerate(SERIES):
        m, e = M[b][lo:], np.where(ev[k][lo:])[0]
        real[j], cnt[j] = np.nanmean(m[e]), np.isfinite(m[e]).sum()
        null[:, j] = np.nanmean(m[(e[None, :] + shifts[:, None]) % n], axis=1)
    mu, sd = np.nanmean(null, 0), np.nanstd(null, 0, ddof=1)
    zr, zn = (real - mu) / sd, (null - mu) / sd
    mx = np.nanmax(zn, 1)
    return cnt, real, zr, np.array([(mx >= x).mean() for x in zr]), mu


def periods(M, ev, grid):
    out = []
    for k, b in SERIES:
        e = ev[k] & np.isfinite(M[b])
        out.append((np.mean(M[b][e & (grid < T.SPLIT)]) if (e & (grid < T.SPLIT)).any() else np.nan,
                    np.mean(M[b][e & (grid >= T.SPLIT)]) if (e & (grid >= T.SPLIT)).any() else np.nan))
    return np.array(out)


def verdict(p_adj, per):
    both = (per > 0).all(1)
    pools = np.array([both[SERIES.index((k, 'P50'))] and both[SERIES.index((k, 'P54'))] for k, _ in SERIES])
    return (p_adj < ALPHA) & both & pools


def report(M, ev, grid, tag):
    cnt, real, zr, p_adj, mu = test(M, ev, np.random.default_rng(SEED))
    per = periods(M, ev, grid)
    passed = verdict(p_adj, per)
    print(f'\n=== H_CE [{tag}]: {len(grid) - WARM} bars, {len(SERIES)} series, {N_SHIFT} circular shifts ===')
    for j, (k, b) in enumerate(SERIES):
        e = ev[k] & np.isfinite(M[b])
        r, yrs = M[b][e], grid[e].year
        yr = ' '.join(f'{y}:{int((yrs == y).sum())}ev {r[yrs == y].mean():+.2f}' if (yrs == y).any() else f'{y}:0ev' for y in range(2020, 2026))
        print(f'   k={k} {b:4s} events={cnt[j]:3d} R/event={real[j]:+.3f} ({per[j, 0]:+.3f} / {per[j, 1]:+.3f}) random-time={mu[j]:+.3f} z={zr[j]:+.2f} p_adj={p_adj[j]:.3f} '
              f'win={100 * (r > 0).mean():.0f}% total={r.sum():+.1f}R best5={np.sort(r)[-5:].sum():+.1f}R worst5={np.sort(r)[:5].sum():+.1f}R  {yr}' + ('  PASS' if passed[j] else ''))
    print(f"  -> H_CE [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def calibrate(M, ev, grid):
    rng = np.random.default_rng(SEED + 1)
    n, hits, minp = len(grid), 0, []
    for _ in range(N_CAL):
        fake = {}
        for k in KS:
            e = np.zeros(n, bool)
            e[rng.choice(np.arange(WARM, n), int(ev[k].sum()), replace=False)] = True
            fake[k] = thin(e)
        _, _, _, p_adj, _ = test(M, fake, rng)
        hits += int(verdict(p_adj, periods(M, fake, grid)).any())
        minp.append(p_adj.min())
    print(f'CALIBRATION: {N_CAL} sets of random event bars -> pass {hits} ({100 * hits / N_CAL:.1f} %), '
          f'adjusted p < {ALPHA} before the sign conditions {int((np.array(minp) < ALPHA).sum())} ({100 * (np.array(minp) < ALPHA).mean():.1f} %)')


def selftest():
    zb = SK.btc_z()
    ev = events(zb)
    for k in KS:
        i = np.where(ev[k])[0]
        assert (zb.values[i] <= -k).all() and (zb.values[i - 1] > -k).all() and (np.diff(i) > HOLD).all()
    assert thin(np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1], bool)).tolist() == [True] + [False] * 6 + [True] + [False] * 6 + [True]
    df, a, atr, fcum, close_t = X.coin_frame('ETH', '4h')
    r = every_bar(a, atr, fcum)
    assert np.isfinite(r[WARM:len(r) - HOLD - 1]).all()
    for i in (WARM + 11, 5000, len(r) - 400):                 # one trade alone equals the interleaved value
        sig = np.zeros(len(r), bool)
        sig[i] = True
        idx, out = T.run_system(sig, 1, a['open'], a['high'], a['low'], a['close'], atr, fcum, SLM, 0.0, HOLD, T.COST, WARM)
        assert idx[0] == i and abs(out[0] - r[i]) < 1e-12
    M = {b: np.r_[np.zeros(WARM), np.arange(100.0)] for b in BASKETS}
    e = np.zeros(WARM + 100, bool)
    e[[WARM + 10, WARM + 50]] = True
    cnt, real, zr, p_adj, mu = test(M, {3: e, 4: e}, np.random.default_rng(0))
    assert (cnt == 2).all() and np.allclose(real, 30.0) and np.all(np.abs(mu - 49.5) < 2.0)
    print(f'SELFTEST OK: events and spacing, every-bar R equals single trades, shift test on a toy series; BTC events k=3: {int(ev[3].sum())}, k=4: {int(ev[4].sum())}')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        zb = SK.btc_z()
        grid, ev = zb.index, events(zb)
        M = basket_grid(grid)
        if MODE == 'calib':
            calibrate(M, ev, grid)
        else:
            report(M, ev, grid, 'REAL')
