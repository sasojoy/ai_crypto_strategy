"""
PRE-REGISTERED TEST, round 23 RP (RESEARCH_FINDINGS.md "第二十三輪"). DEV WINDOW ONLY (2020-01..2025-12, 50 coins).
Pick a few (coin, method) pairs on RAW R, walk-forward. Usage: prereg_ta_rawpick.py 1h|4h [dry]

User, 2026-12-03: a strategy does not have to work on all 50 coins; the top five or specific coins are fine.
Rounds 15-16 picked coins on EXCESS (timing against the same coin's every-bar entry) and never on raw R, and
they tested hundreds to thousands of series. Here the score is the raw R itself (so a coin's own drift counts,
which the user accepts) and only 18 series per bar size are tested.

Frozen round-15 build (486 systems = 81 rules x long/short x exits A/B/C, cost 0.14 %, 1R per trade).
Levels: systems (coin x system, 24,300 pairs), pools (coin x family pool, 1,800), sides (coin x long/short, 100).
Score of a pair for month m: t of its daily raw-R series up to the end of month m-2 (round-16 function, fed
with raw R); windows ex = whole history, tr = last 365 days; at least 20 days with trades.
Pick: the k pairs with the highest positive score over ALL coins and columns of the level, k in {1, 5, 20};
traded during month m (2021-03 .. 2025-12), every trade 1R.
3 levels x 2 windows x 3 k = 18 series. H_RP1 (1H) / H_RP2 (4H): round-8 reality check on the daily raw R sum
(circular 5-day blocks, 5,000 draws, >= 100 trades), alpha 0.05 / 2; pass = adjusted p < 0.025 AND raw R per
trade > 0 in 2021-23 and in 2024-25.
Secondary (no verdict): share of short trades, the coins held most, per-year raw R per trade.
Dry run (random signals at the same rate): NOT a null here - a raw score can pick up a coin's drift with random
entries. It is the "direction only" baseline: what picking coin x side on past raw R earns without any rule.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_strictpick as P  # noqa: E402  (frozen; parses the command line: mode [dry], env FC_DRY_COINS / FC_DRY_SEED)

F, T = P.F, P.T
MODE, DRY = F.MODE, F.DRY
ALPHA, MIN_TR, SEED = 0.05 / 2, 100, 20261210
KS, WINDOWS, LEVELS = [1, 5, 20], {'ex': None, 'tr': 365}, ['systems', 'pools', 'sides']
SERIES = [(lvl, w, k) for lvl in LEVELS for w in WINDOWS for k in KS]


def pick_top(t, k):
    """For every month: the k (coin, column) pairs with the highest positive score."""
    sel = np.zeros(t.shape, bool)
    for m in range(t.shape[1]):
        v = t[:, m, :].ravel()
        top = np.argsort(-v, kind='stable')[:k]
        mask = np.zeros(len(v), bool)
        mask[top[np.isfinite(v[top]) & (v[top] > 0)]] = True
        sel[:, m, :] = mask.reshape(t.shape[0], -1)
    return sel


def run():
    coins, SYS, S, E, N, start = F.build(MODE)
    del E
    months = pd.period_range(T.OOS_START, T.END - pd.Timedelta(days=1), freq='M')
    G = F.membership(SYS)
    G2 = np.array([[1.0 if s[1] == side else 0.0 for side in 'LS'] for s in SYS])
    Nf = N.astype(float)
    arrs = {'systems': (S, Nf, [s[1] for s in SYS]), 'pools': (S @ G, Nf @ G, [p[1] for p in F.PS]),
            'sides': (S @ G2, Nf @ G2, ['L', 'S'])}
    out, info = {}, {}
    for lvl in LEVELS:
        s_l, n_l, side_of = arrs[lvl]
        is_short = np.array([x == 'S' for x in side_of])
        for w, win in WINDOWS.items():
            t, _ = P.scores_win(s_l, n_l, start, months, win)
            for k in KS:
                sel = pick_top(t, k)
                rs, rn = F.realise(sel, months, [s_l, n_l], True)
                out[(lvl, w, k)] = (rs.sum(1), rn.sum(1))
                share = sel.sum((1, 2)) / max(sel.sum(), 1)
                info[(lvl, w, k)] = (rn[:, is_short].sum() / max(rn.sum(), 1),
                                     ' '.join(f'{coins[c]} {share[c]*100:.0f}%' for c in np.argsort(-share)[:5]))
        print(f'  picks done: {lvl}', flush=True)
    return out, info


def rc(D, ok, rng):
    n = len(D)
    W = T.block_weights(n, T.N_RC, rng)
    mu, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(n)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(ok & (se > 0), mu / se, np.nan)
        tb = np.where((ok & (se > 0))[None, :], ((W @ D) / W.sum(1)[:, None] - mu[None, :]) / se[None, :], -np.inf)
    mx = tb.max(1)
    return t, np.array([(mx >= x).mean() if np.isfinite(x) else np.nan for x in t]), np.quantile(mx, 1 - ALPHA)


def report(out, info):
    nd = (T.END - T.START).days
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(nd), 'D'))
    oos = days >= T.OOS_START
    early, late = oos & (days < T.SPLIT), oos & (days >= T.SPLIT)
    Sm = np.column_stack([out[s][0] for s in SERIES])
    Nm = np.column_stack([out[s][1] for s in SERIES])
    ok = Nm[oos].sum(0) >= MIN_TR
    t, p_adj, crit = rc(Sm[oos], ok, np.random.default_rng(SEED))
    per = lambda m: Sm[m].sum(0) / np.maximum(Nm[m].sum(0), 1)  # noqa: E731
    ce, cl, ca = per(early), per(late), per(oos)
    passed = (p_adj < ALPHA) & (ce > 0) & (cl > 0) & ok
    tag = ('DRY ' if DRY else '') + MODE
    print(f'\n=== H_RP [{tag}]: {int(oos.sum())} days, {len(SERIES)} series ({int(ok.sum())} with >= {MIN_TR} trades) ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   '
          f'both periods > 0: {int(((ce > 0) & (cl > 0) & ok).sum())}   PASS: {int(passed.sum())}')
    for i in np.argsort(-np.nan_to_num(t, nan=-99)):
        lvl, w, k = SERIES[i]
        sh, held = info[SERIES[i]]
        yr = ' '.join(f'{y}:{Sm[oos & (days.year == y), i].sum()/max(Nm[oos & (days.year == y), i].sum(), 1):+.2f}' for y in range(2021, 2026))
        print(f'   {lvl:7s} {w} top{k:<2d} t={t[i]:+.2f} p_adj={p_adj[i]:.3f} n={int(Nm[oos, i].sum()):6d} R/trade={ca[i]:+.3f} '
              f'({ce[i]:+.3f} / {cl[i]:+.3f}) short {sh*100:3.0f}%  {yr}  [{held}]' + ('  PASS' if passed[i] else ''))
    print(f"  -> H_RP [{tag}]: {'PASS' if passed.any() else 'FAIL'}")
    if not DRY:
        pd.DataFrame({'series': [f'{a}|{b}|top{c}' for a, b, c in SERIES], 't': t, 'p_adj': p_adj, 'n': Nm[oos].sum(0),
                      'R': ca, 'early': ce, 'late': cl, 'pass': passed}).to_csv(
            os.path.join(T.ROOT, 'scripts', f'ta_rawpick_RP_{MODE}_tests.csv'), index=False)


def selftest():
    rng = np.random.default_rng(4)
    t = rng.normal(0, 1, (7, 5, 11))
    t[rng.random(t.shape) < 0.2] = -np.inf
    for k in KS:
        sel = pick_top(t, k)
        for m in range(5):
            flat = sorted([(-t[c, m, j], c, j) for c in range(7) for j in range(11) if np.isfinite(t[c, m, j]) and t[c, m, j] > 0])[:k]
            assert {(c, j) for _, c, j in flat} == {(c, j) for c in range(7) for j in range(11) if sel[c, m, j]}
    print('SELFTEST OK: pick_top matches a plain loop')


if __name__ == '__main__':
    selftest()
    report(*run())
