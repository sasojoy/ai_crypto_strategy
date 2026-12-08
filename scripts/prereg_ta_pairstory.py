"""
PRE-REGISTERED TEST, round 42 PS (RESEARCH_FINDINGS.md "第四十二輪"). DEV DATES ONLY (2020-01..2025-12).
The data-driven story model on the coin / BTC ratio, traded as a hedged pair, holds of 3, 5 and 7 days.
Usage: prereg_ta_pairstory.py selftest | counts | calib <n> | run

Why: rounds 40-41 (daily story model, outright longs and shorts): positive in every year 2022-26 but never
significant - the picks sit on few days (shorts: 23-61 days a year), so a year holds only a few dozen
independent bets, all on the direction of the market. A pair (coin against BTC) removes the market move; the
bets of different coins are then far less tied to each other. Fixed rules on the ratio line failed at 4H and
1D with holds up to 2 days (round 26); a learned model on the ratio with 3-7 day holds has not been run.
Contamination: method of rounds 34-41; I know weekly cross-sectional momentum worked in 2024-25 and crashed
in 2026 (XS7). A pass only qualifies for a separately registered one-shot 2026 test.

Daily bars (frozen round-24 builder), both pools without BTC, rows before 2026. q = coin close / BTC close.
Story of day t (round 40's steps: 20, 5, 2, 1 days; sd and usual volume from the 60 days ending 28 days before):
  m0..m3 = moves of q;  v0..v3 = the coin's volume;  b0..b3, bv3 = BTC's own moves and volume      (13 numbers)
Pair trade, side +1 = long coin / short BTC, -1 = the reverse, equal notional, entered at the close of day t.
  u = 3 x mean |daily log change of q| over the 14 days to t (1R). Exit at the close H days later (H = 3, 5, 7),
  or earlier at the first daily close where the pair has moved against by >= u (checked at closes only).
  R = (side x (coin return - BTC return) - 0.28 % - side x (coin funding - BTC funding)) / u.
Walk-forward 2022-25 exactly as round 40: per side and H a boosted model (same settings) fitted on the 50-pool
coins' days closing at least 8 days before the test year; traded when prediction > 0 and above the 95th
percentile of the training predictions; one trade per series per coin at a time; both pools.
Series: long-coin / short-coin x H 3, 5, 7 = 6. Reference: every day.
H_PS: round-8 reality check on the daily raw R sum of 2022-25 (>= 300 trades in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2022-23 and 2024-25 in the 50 pool AND in the 54 pool.
(Round 40's report code is reused, so the printout is headed H_SW.)
Calibration (calib <n>): round 40's time shift of the real picks. At most 5 % of such runs may pass.
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
NCAL = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sys.argv = sys.argv[:1]

import prereg_ta_swing as SW  # noqa: E402  (frozen round 40: moves, fit_predict, shifted, report, describe)

T, DB = SW.T, SW.DB
FEATS, HOLDS, SERIES, NT, ND, D0, YEARS, WARM = SW.FEATS, SW.HOLDS, SW.SERIES, SW.NT, SW.ND, SW.D0, SW.YEARS, SW.WARM
UM, UN, COST = 3.0, 14, 2 * T.COST


@njit(cache=True)
def pair(i, s, c, b, lq, u, fc, fb, hold, cost):
    j = i + 1
    while j < i + hold and s * (lq[j] - lq[i]) > -u:
        j += 1
    ret = s * ((c[j] / c[i] - 1.0) - (b[j] / b[i] - 1.0)) - cost - s * ((fc[j] - fc[i]) - (fb[j] - fb[i]))
    return ret / u, j


@njit(cache=True)
def run_pairs(sig, s, c, b, lq, u, fc, fb, hold, cost, first):
    n = len(c)
    idx, out, m, busy = np.empty(n, np.int64), np.empty(n, np.float64), 0, -1
    for i in range(first, n - hold):
        if (not sig[i]) or i <= busy or not (u[i] > 0.0):
            continue
        r, j = pair(i, s, c, b, lq, u[i], fc, fb, hold, cost)
        idx[m], out[m], m, busy = i, r, m + 1, j
    return idx[:m], out[:m]


@njit(cache=True)
def every(s, c, b, lq, u, fc, fb, hold, cost, first):
    n = len(c)
    out = np.full(n, np.nan)
    for i in range(first, n - hold):
        if u[i] > 0.0:
            out[i] = pair(i, s, c, b, lq, u[i], fc, fb, hold, cost)[0]
    return out


def unit(lq):
    return UM * pd.Series(lq).diff().abs().rolling(UN).mean().values


def load():
    dfb, ab, _, fb_all, ctb = DB.frame('BTC', False)
    bt = pd.DataFrame(SW.moves(ab['close'], dfb['volume'].values)[:, [0, 1, 2, 3, 7]], index=ctb, columns=FEATS[8:])
    bclose, bfund = pd.Series(ab['close'], index=ctb), pd.Series(fb_all, index=ctb)
    coins, frames = [], []
    names = [(b, '50') for b in DB.universe() if b != 'BTC'] + [(b, '54') for b in DB.NEW if b != 'BTC']
    for ci, (name, pool) in enumerate(names):
        df, a, atr, fcum, close_t = DB.frame(name, pool == '54')
        assert close_t.isin(ctb).all(), name
        b = np.ascontiguousarray(bclose.reindex(close_t).values)
        fb = np.ascontiguousarray(bfund.reindex(close_t).values)
        c = a['close']
        lq = np.ascontiguousarray(np.log(c / b))
        u = np.ascontiguousarray(unit(lq))
        F = np.column_stack([SW.moves(c / b, df['volume'].values), bt.reindex(close_t).values])
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        coins.append((name, pool, c, b, lq, u, np.ascontiguousarray(fcum), fb, day))
        d = pd.DataFrame(F, columns=FEATS)
        d['ci'], d['pool'], d['t'], d['day'] = ci, pool, np.arange(len(d)), day
        for s, side in (('L', 1), ('S', -1)):
            for h in HOLDS:
                d[f'r{s}{h}'] = every(side, c, b, lq, u, coins[-1][6], fb, h, COST, WARM)
        frames.append(d[np.isfinite(F).all(1) & (day < ND)])
    return pd.concat(frames, ignore_index=True), coins


def trade(D, coins, picks):
    S = {p: np.zeros((ND, 2 * NT)) for p in ('50', '54')}
    N = {p: np.zeros((ND, 2 * NT)) for p in ('50', '54')}
    test = D.day.values >= D0[YEARS[0]]
    by, tt = D.groupby('ci').indices, D.t.values
    for ci, (name, pool, c, b, lq, u, fc, fb, day) in enumerate(coins):
        g = by.get(ci)
        if g is None:
            continue
        for k, (s, h) in enumerate(SERIES):
            for col, flag in ((k, picks[:, k]), (NT + k, test)):
                sig = np.zeros(len(day), np.bool_)
                sig[tt[g][flag[g]]] = True
                idx, out = run_pairs(sig, 1 if s == 'L' else -1, c, b, lq, u, fc, fb, h, COST, WARM)
                if len(idx):
                    S[pool][:, col] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                    N[pool][:, col] += np.bincount(day[idx], minlength=ND + 1)[:ND]
    return S, N


def selftest():
    c = np.array([10.0, 11.0, 12.1, 9.0, 9.0, 9.0])
    b = np.array([100.0, 100.0, 110.0, 110.0, 110.0, 110.0])
    lq, z = np.log(c / b), np.zeros(6)
    f = np.array([0.0, 0.001, 0.002, 0.003, 0.004, 0.005])
    r, j = pair(0, 1, c, b, lq, 0.5, f, z, 3, 0.0028)                       # no stop: exit at day 3
    assert j == 3 and abs(r - ((9 / 10 - 1) - (110 / 100 - 1) - 0.0028 - 0.003) / 0.5) < 1e-12
    r, j = pair(0, -1, c, b, lq, 0.05, f, z, 3, 0.0028)                     # short coin: q +9.5 % on day 1 >= 5 % -> out at that close
    assert j == 1 and abs(r - (-(0.1 - 0.0) - 0.0028 + 0.001) / 0.05) < 1e-12
    r, j = pair(0, 1, c, b, lq, 0.05, f, f, 2, 0.0028)                      # equal funding on both legs cancels
    assert j == 2 and abs(r - ((0.21 - 0.10) - 0.0028) / 0.05) < 1e-12
    sig = np.ones(6, np.bool_)
    idx, out = run_pairs(sig, 1, c, b, lq, np.full(6, 0.5), f, z, 2, 0.0028, 0)
    assert list(idx) == [0, 3]                                              # one at a time; needs a full window
    lq2 = np.cumsum(np.random.default_rng(0).normal(0, 0.03, 60))
    assert abs(unit(lq2)[40] - 3 * np.abs(np.diff(lq2))[26:40].mean()) < 1e-12 and np.isnan(unit(lq2)[13])
    df, a, atr, fcum, close_t = DB.frame('ETH', False)
    dfb, ab, _, _, ctb = DB.frame('BTC', False)
    q = a['close'] / pd.Series(ab['close'], index=ctb).reindex(close_t).values
    full, t = SW.moves(q, df['volume'].values), len(q) - 50
    assert np.allclose(SW.moves(q[:t + 1], df['volume'].values[:t + 1]), full[:t + 1], equal_nan=True)
    assert SW.GAP_DAYS >= max(HOLDS) + 1 and COST == 0.0028
    print('SELFTEST OK: pair kernel by hand (time exit, close-only stop, funding of both legs, one at a time), risk unit, ratio story without look-ahead, gap')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = load()
        P = SW.fit_predict(D)
        picks = np.nan_to_num(P, nan=-1.0) > 0
        if MODE == 'counts':
            print(f'rows {len(D)}; coins {len(coins)}; training rows for 2022: {int(((D.pool == "50") & (D.day < D0[2022] - SW.GAP_DAYS)).sum())}')
            for y in YEARS:
                m = (D.day.values >= D0[y]) & (D.day.values < D0[y + 1])
                print(f'  {y}: ' + '  '.join(f'{s}H{h} {int(picks[m, k].sum())} on {len(np.unique(D.day.values[m & picks[:, k]]))}d' for k, (s, h) in enumerate(SERIES)) + f'  (test rows {int(m.sum())})')
        elif MODE == 'calib':
            rng = np.random.default_rng(42000)
            res = [SW.report(*trade(D, coins, SW.shifted(D, picks, rng.uniform(0.1, 0.9))), '', quiet=True) for _ in range(NCAL)]
            print(f'CALIB: {sum(r[0] for r in res)} of {NCAL} pass; runs with an adjusted p < 0.05: {sum(r[1] > 0 for r in res)}; runs with a four-cell series: {sum(r[2] > 0 for r in res)}; max t range {min(r[3] for r in res):+.2f}..{max(r[3] for r in res):+.2f}; crit {min(r[4] for r in res):.2f}..{max(r[4] for r in res):.2f}')
        else:
            SW.report(*trade(D, coins, picks), 'REAL')
            SW.describe(D, P)
