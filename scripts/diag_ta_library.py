"""
CORRECTION of round 8 (RESEARCH_FINDINGS.md "第八輪 W"), written AFTER the
registered run of prereg_ta_library.py (commit 2a26243), which is left
untouched.

The registered daily series scaled a day with more than 10 entries down
to 10 R in total. That scale uses the number of entries of the WHOLE day,
which is not known when a trade is opened (and it grows when trades are
stopped out and re-entered, i.e. on losing days). The registered W2 / W3
numbers are therefore not obtainable. This script recomputes the same
hypotheses, same code path (adaptive / composite / reality_check of the
frozen module), with sizing that only uses what is known at entry:

  U    every trade risks 1 R, no cap
  C10  every trade risks 1 R; per system only the first 10 entries of a
       UTC day (time order, then coin order) are taken, later ones skipped

Not a new test and not a rescue: a PASS that survives here would still be
post-hoc; a FAIL here is the verdict for W2 / W3.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_library as T  # noqa: E402

NAMES = ['X', 'E', 'N', 'S', 'SE', 'X15', 'X35', 'N15', 'N35', 'S15', 'S35']


def trades():
    """Trade-level rows per system: day, hour-of-entry index, R, excess R, group."""
    coins, basket = T.universe(), set(T.ORIGINAL + T.MAJORS)
    parts = [[] for _ in T.SYSTEMS]
    sid = {s: k for k, s in enumerate(T.SYSTEMS)}
    for ci, b in enumerate(coins):
        df, ts, a, atr, fcum = T.frame(b)
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        sg = T.signals(df)
        close_t = pd.DatetimeIndex(ts) + pd.Timedelta(hours=1)
        hour = ((close_t - T.START) / pd.Timedelta(hours=1)).astype(int).values
        month = ((close_t.year - T.START.year) * 12 + close_t.month - 1).values
        for ename, slm, tpm, hold in T.EXITS:
            for side, s in (('L', 1), ('S', -1)):
                bench = T.bench_all(s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
                ok = np.isfinite(bench)
                bm = np.bincount(month[ok], bench[ok], minlength=73) / np.maximum(np.bincount(month[ok], minlength=73), 1)
                for r in T.RULES:
                    idx, out = T.run_system(sg[r][0 if s > 0 else 1], s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
                    if len(idx):
                        parts[sid[(r, side, ename)]].append(
                            (hour[idx], out, out - bm[month[idx]], np.full(len(idx), 0 if b in basket else 1), np.full(len(idx), ci)))
    return [tuple(np.concatenate(x) for x in zip(*p)) if p else None for p in parts]


def matrices(tr, cap):
    n_days, K = (T.END - T.START).days, len(T.SYSTEMS)
    M = {k: np.zeros((n_days, K)) for k in NAMES}
    kept = total = 0
    for k, p in enumerate(tr):
        if p is None:
            continue
        hour, r, ex, g, ci = p
        d = hour // 24
        total += len(d)
        if cap:
            order = np.lexsort((ci, hour))
            d, r, ex, g = d[order], r[order], ex[order], g[order]
            first = np.r_[0, np.flatnonzero(np.diff(d)) + 1]
            rank = np.arange(len(d)) - np.repeat(first, np.diff(np.r_[first, len(d)]))
            keep = rank < cap
            d, r, ex, g = d[keep], r[keep], ex[keep], g[keep]
        kept += len(d)
        one = np.ones(len(d))
        bc = lambda m, val: np.bincount(d[m], val[m], minlength=n_days)  # noqa: E731
        every, g0, g1 = np.ones(len(d), bool), g == 0, g == 1
        M['X'][:, k] = M['S'][:, k] = bc(every, r)
        M['E'][:, k] = M['SE'][:, k] = bc(every, ex)
        M['N'][:, k] = bc(every, one)
        M['X15'][:, k] = M['S15'][:, k] = bc(g0, r)
        M['X35'][:, k] = M['S35'][:, k] = bc(g1, r)
        M['N15'][:, k], M['N35'][:, k] = bc(g0, one), bc(g1, one)
    return M, kept, total


def main():
    z = np.load(os.path.join(T.CACHE, 'ta_library_W.npz'), allow_pickle=True)
    valid, off = z['valid'], z['off']
    split_day = (T.SPLIT - T.START).days
    tr = trades()
    for label, cap in (('U: 1 R per trade, no cap', 0), ('C10: 1 R per trade, first 10 entries of the day per system', 10)):
        rng = np.random.default_rng(T.SEED + 1)
        M, kept, total = matrices(tr, cap)
        print(f'\n################ {label}  (trades used {kept:,} of {total:,}; pooled raw R per trade {M["S"].sum() / M["N"].sum():+.4f})')
        if not cap:
            assert np.allclose(M['S'], z['S']) and np.allclose(M['N'], z['N']), 'rebuild differs from the registered run'
            print('rebuild check: trade set identical to the registered run')
        T.family_table(M, valid, off)
        res = T.reality_check(M, valid, off, split_day, rng)
        pos = res[(res.p_adjusted < T.ALPHA)]
        print(f'  pairs with adjusted p < {T.ALPHA} on EXCESS: {len(pos)}; best raw R per trade among them: '
              f'{pos.raw_R.max() if len(pos) else float("nan"):+.3f}')
        T.adaptive(M, valid, split_day, rng)
        T.composite(M, valid, off, split_day, rng)


if __name__ == '__main__':
    main()
