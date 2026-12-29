"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第九輪 Y", 2026-11-25).
Follow-up of round 8. There, reversion entries on system-days with few
entries looked good (+0.215 R) and on busy days bad (-0.102 R), but the
split used the whole day's entry count, unknown at entry. Here the same
idea - fade a coin only when the move is its own, not the market's - is
defined with information available at the signal bar's close.

Everything else is round 8 unchanged (prereg_ta_library.py, frozen): 50
coins, 1H, DEV 2020-01 .. 2025-12, 2026 not read, entry at the signal-bar
close, 0.14 % + funding, the 14 reversion rules x long/short x exits A/B/C
(84 systems), one position per system per coin, every trade risks 1 R.

A reversion signal is taken only if:
  H_Y1  few coins gave it: among the OTHER coins with data, the share
        whose same rule and side fired in the last 24 bars (signal bar
        included) is <= 20 %  (at least 10 coins with data).
  H_Y2  the market is not moving that way: m = mean over coins of the
        24-hour log return, z = m / std of m over the previous 720 hours
        (>= 360, current bar excluded); a LONG signal needs z >= -0.5, a
        SHORT signal needs z <= +0.5.

Inference (2 hypotheses, Bonferroni alpha 0.025 each): net R per trade
pooled over the 84 filtered systems; one-sided p from a circular block
bootstrap over calendar days (5-day blocks, 10,000 draws; all trades
entered the same day stay together). Pass = mean > 0, p < 0.025, mean > 0
in all four cells (2020-23 / 2024-25 x 15 basket / 35 unseen).

Printed, never gating: the unfiltered pool (must reproduce round 8: long
-0.084 R n=1,278,170, short -0.053 R n=1,340,064), the complements, both
filters together, per rule and side, per year. Nothing is re-tuned; run once.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_library as T  # noqa: E402

WIN, BREADTH_MAX, MIN_COINS, MKT_Z, ZWIN, ZMIN = 24, 0.20, 10, 0.5, 720, 360
ALPHA, N_BOOT, SEED = 0.05 / 2, 10000, 20261126
KEYS = [(r, k) for r in T.R_RULES for k in (0, 1)]            # k: 0 long, 1 short
VARIANTS = ['base', 'Y1', 'Y1c', 'Y2', 'Y2c', 'both']


def collect():
    """Pass 1: per-coin signals, plus the cross-coin counts on the common hourly grid."""
    hn = int((T.END - T.START) / pd.Timedelta(hours=1))
    cnt = {key: np.zeros(hn) for key in KEYS}
    avail, rsum, rn = np.zeros(hn), np.zeros(hn), np.zeros(hn)
    store = []
    for b in T.universe():
        df, ts, a, atr, fcum = T.frame(b)
        sg = T.signals(df)
        n, h0 = len(df), int((ts[0] - np.datetime64(T.START)) / np.timedelta64(1, 'h'))
        live = np.arange(n) >= T.WARM
        avail[h0:h0 + n] += live
        c = a['close']
        r24 = np.full(n, np.nan)
        r24[24:] = np.log(c[24:] / c[:-24])
        ok = live & np.isfinite(r24)
        rsum[h0:h0 + n][ok] += r24[ok]
        rn[h0:h0 + n][ok] += 1
        sig = {}
        for r, k in KEYS:
            s = sg[r][k] & live
            cs = np.cumsum(s)
            cnt[(r, k)][h0:h0 + n] += (cs - np.r_[np.zeros(WIN, dtype=cs.dtype), cs[:-WIN]]) > 0
            sig[(r, k)] = s
        store.append((b, h0, a, atr, fcum, sig))
        print(f'  {b}', flush=True)
    m = pd.Series(np.where(rn >= MIN_COINS, rsum / np.maximum(rn, 1), np.nan))
    z = (m / m.rolling(ZWIN, min_periods=ZMIN).std().shift(1)).values
    return store, cnt, avail, z


def simulate(store, cnt, avail, z):
    basket = set(T.ORIGINAL + T.MAJORS)
    out = {v: [] for v in VARIANTS}
    for b, h0, a, atr, fcum, sig in store:
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        hh = h0 + np.arange(len(c))
        grp = 0 if b in basket else 1
        zz = z[hh]
        for ki, (r, k) in enumerate(KEYS):
            s = sig[(r, k)]
            breadth = (cnt[(r, k)][hh] - 1) / np.maximum(avail[hh] - 1, 1)
            f1 = s & (breadth <= BREADTH_MAX) & (avail[hh] >= MIN_COINS)
            f2 = s & np.isfinite(zz) & ((zz >= -MKT_Z) if k == 0 else (zz <= MKT_Z))
            masks = {'base': s, 'Y1': f1, 'Y1c': s & ~f1, 'Y2': f2, 'Y2c': s & ~f2, 'both': f1 & f2}
            for _, slm, tpm, hold in T.EXITS:
                for v, mk in masks.items():
                    idx, res = T.run_system(mk, 1 if k == 0 else -1, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
                    if len(idx):
                        out[v].append((((hh[idx] + 1) // 24).astype(np.int32), res,
                                       np.full(len(idx), grp, dtype=np.int8), np.full(len(idx), ki, dtype=np.int8)))
    return {v: tuple(np.concatenate(x) for x in zip(*p)) for v, p in out.items()}


def judge(name, d, r, g, ki, rng, test):
    n_days, split = (T.END - T.START).days, (T.SPLIT - T.START).days
    print(f'\n=== {name} ===')
    s, n = np.bincount(d, r, minlength=n_days)[T.FIRST_DAY:], np.bincount(d, minlength=n_days)[T.FIRST_DAY:].astype(float)
    cells = [r[(per) & (g == gi)].mean() if ((per) & (g == gi)).any() else np.nan
             for per in (d < split, d >= split) for gi in (0, 1)]
    t = r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))
    line = (f'  n={len(r):8d}  mean={r.mean():+.4f} R  win={(r > 0).mean() * 100:4.1f}%  trade-level t={t:+.2f}  '
            f'cells 2020-23 15/35, 2024-25 15/35: ' + ' / '.join(f'{x:+.3f}' for x in cells))
    ok = False
    if test:
        W = T.block_weights(len(s), N_BOOT, rng)
        p = float((((W @ s) / (W @ n)) <= 0).mean())
        ok = bool(r.mean() > 0 and p < ALPHA and all(x > 0 for x in cells))
        line += f'  block-bootstrap p={p:.4f}'
    print(line)
    long_, short = (ki % 2) == 0, (ki % 2) == 1
    print(f'  long n={int(long_.sum())} mean={r[long_].mean():+.4f} R   short n={int(short.sum())} mean={r[short].mean():+.4f} R')
    yr = pd.Series(r).groupby((T.START + pd.to_timedelta(d, unit='D')).year)
    print('  by year: ' + '  '.join(f'{y}: {x.mean():+.3f} (n={len(x)})' for y, x in yr))
    if test:
        tab = pd.DataFrame({'ki': ki, 'r': r}).groupby('ki').r.agg(['size', 'mean'])
        print('  per rule and side (R per trade, exits pooled): ' + '  '.join(
            f'{KEYS[i][0]}{"L" if KEYS[i][1] == 0 else "S"} {row["mean"]:+.3f} (n={int(row["size"])})' for i, row in tab.iterrows()))
        print(f'  -> {name.split()[0]} {"PASS" if ok else "FAIL"}')
    return ok


def main():
    rng = np.random.default_rng(SEED)
    store, cnt, avail, z = collect()
    tr = simulate(store, cnt, avail, z)
    judge('base: all reversion signals, no filter (pipeline check)', *tr['base'], rng, False)
    ok1 = judge('H_Y1 few coins gave the same signal in the last 24 h (<= 20 %)', *tr['Y1'], rng, True)
    judge('descriptive: complement of Y1 (many coins gave it)', *tr['Y1c'], rng, False)
    ok2 = judge('H_Y2 market 24 h move not in the direction being faded (|z| side <= 0.5)', *tr['Y2'], rng, True)
    judge('descriptive: complement of Y2 (market moving that way)', *tr['Y2c'], rng, False)
    judge('descriptive: both filters', *tr['both'], rng, False)
    print(f'\nSUMMARY: Y1 {"PASS" if ok1 else "FAIL"}  Y2 {"PASS" if ok2 else "FAIL"}')


if __name__ == '__main__':
    main()
