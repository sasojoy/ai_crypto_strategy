"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第十五輪 FC", 2026-11-28).
The user's direction after round 14: run a few coins instead of 50. Every
earlier round pooled 50 coins. Here the same 81 entry rules are judged on
small fixed sets of coins, and on coins / coin-rule pairs picked from their
own past.

  python scripts/prereg_ta_fewcoins.py 1h|4h [check|dry]

Data, signals, costs, funding and the trade kernel are the frozen ones:
50 coins, DEV 2020-01 .. 2025-12 (2026 and the 54 new coins are NOT read),
81 rules x long / short x exits A, B, C = 486 systems, entry at the close of
the signal bar, cost 0.14 %, one position per system per coin. R = net
return / stop distance. EXCESS R = R minus the mean R of entering at every
bar of the same coin, side, exit and calendar month. A "pool" = all rules of
a family (M R P G K C) x side x exit traded together (36 pools).

FIXED SETS (written down before any per-coin number of these rules was
looked at; no return information used): BTC; BTC+ETH; LIVE5 = BTC ETH SOL
NEAR AVAX (the list the live executor trades).

HYPOTHESES, Bonferroni alpha = 0.05 / 4. Each is the round-8 reality check
(daily EXCESS series, all days and OFF days, 5-day blocks, 5,000 draws,
>= 100 trades):
  FC1 / FC2  fixed sets, 1H / 4H: 3 sets x (486 systems + 36 pools) = 1,566
             series. Pass = adjusted p < alpha and raw R per trade > 0 in
             2020-23 and in 2024-25.
  FC3 / FC4  walk-forward picking, 1H / 4H, months 2021-03 .. 2025-12.
             Score of a (coin, system) or (coin, pool) = t of its daily
             excess series from the coin's first day to the end of the
             month before last (every benchmark it uses is complete by
             then), at least 20 days with trades.
             (a) each of the 486 systems and 36 pools traded only on its 5
                 coins (of 50) with the highest positive score: 522 series
             (b) specialisation: the top decile of (coin, pool) pairs and of
                 (coin, system) pairs, positive scores only, within BTC+ETH,
                 within LIVE5 and within all 50 coins: 6 series
             Pass = adjusted p < alpha and raw R per trade > 0 in 2021-23
             and in 2024-25.
SECONDARY ANALYSIS (registered; explains, does not gate):
  S1 do coins differ persistently? Per pool, excess R per trade of every
     coin in 2020-23 against 2024-25 (>= 50 trades in each, >= 20 coins):
     Spearman rank correlation over coins, averaged over the 36 pools; p
     from 10,000 joint permutations of the coins. Same for the 486 systems
     (>= 20 trades). "Persistent" = mean correlation > 0 and p < 0.05 for
     the pools.
  S2 the same between odd and even calendar months (are the differences
     between coins more than noise at all?).
  S3 does picking coins add anything? Pooled excess R per trade of (a)
     minus the same systems on all 50 coins, by side, for systems and for
     pools (4 differences, joint block bootstrap, one-sided). "Picking
     helps" = adjusted p < 0.05 and the difference > 0 in 2021-23 and in
     2024-25.
Printed, never gating: the per-coin table, the fixed sets by family, where
each fixed set stands among 20,000 random sets of the same size, which coins
the walk-forward picked, and the smallest excess R per trade each test could
have detected. Nothing is re-tuned; run once per bar size. A passer is not a
strategy yet: it gets one read of 2026 on the same coins in a separately
registered step.

CALIBRATION done before freezing (dry runs: all 50 coins, every signal
replaced by random bars at the same rate; 19 per bar size): all four gates
FAIL in every run (highest t 3.8 against critical values 4.4-4.6), the S1 /
S2 correlations average 0.00, the S3 t never exceeds 2.04 (critical 2.2).
"""
import contextlib
import io
import os
import re
import sys

import numpy as np
import pandas as pd

MODE = sys.argv[1] if len(sys.argv) > 1 else ''
CHECK = len(sys.argv) > 2 and sys.argv[2] == 'check'     # code check only: synthetic numbers, no result
DRY = len(sys.argv) > 2 and sys.argv[2] == 'dry'         # code test of the whole report: 8 coins, every signal replaced by random bars
DRY_COINS, DRY_SEED = int(os.environ.get('FC_DRY_COINS', 8)), int(os.environ.get('FC_DRY_SEED', 0))   # used by the dry run only
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_library as T  # noqa: E402
import prereg_ta_patterns as X  # noqa: E402

LIB_FAMILY = dict(T.FAMILY)                               # taken before anything patches the library globals
T.ALPHA, T.MIN_TRADES = 0.05 / 4, 100
SEED = 20261203
SETS = {'BTC': ['BTC'], 'BTC+ETH': ['BTC', 'ETH'], 'LIVE5': ['BTC', 'ETH', 'SOL', 'NEAR', 'AVAX']}
RULES = T.RULES + X.GEO_RULES + X.CANDLE + X.CONF
FAMILY = {**LIB_FAMILY, **X.FAMILY}
FAMS = ['M', 'R', 'P', 'G', 'K', 'C']
FAM_ALL = {**FAMILY, **{f: f for f in FAMS}, 'SPEC': 'W'}
PS = [(f, side, e) for f in FAMS for side in 'LS' for e in 'ABC']      # pools: family x side x exit
PID = {p: k for k, p in enumerate(PS)}
TOPC, DECILE, MIN_DAYS = 5, 0.10, 20
N_PERM, N_RAND, MIN_S1 = 10000, 20000, {'pools': 50, 'systems': 20}
MIN_COINS = 20 if not DRY or DRY_COINS >= 40 else 5
# round 8 / 10 / 12 results that the 50-coin totals of this build must reproduce: rule, side, n, raw R (exit A)
REF = {'4h': [('diverg', 'L', 3140, 0.0855), ('tl_brk4', 'L', 2616, 0.1010), ('tl_brk4', 'S', 2293, 0.1302)],
       '1h': [('tl_brk4', 'S', 9360, 0.0662), ('dbl4', 'S', 2215, 0.0968), ('rect4', 'S', 991, 0.1502)]}
# reference, printed next to S1 / S2 and not part of any verdict: the largest mean rank correlation in 19 dry runs per bar size
# with random signals on all 50 coins (2026-11-28, before the real run; their mean was 0.00 and the permutation p was < 0.05 in 4 of 152)
CAL = {'4h': {('S1', 'pools'): 0.053, ('S1', 'systems'): 0.033, ('S2', 'pools'): 0.037, ('S2', 'systems'): 0.017},
       '1h': {('S1', 'pools'): 0.041, ('S1', 'systems'): 0.012, ('S2', 'pools'): 0.031, ('S2', 'systems'): 0.019}}


class Tee:
    def __init__(self, *f):
        self.f = f

    def write(self, s):
        for x in self.f:
            x.write(s)

    def flush(self):
        for x in self.f:
            x.flush()


# ---------------------------------------------------------------- data
def coin_signals(b, mode, ci):
    df, a, atr, fcum, close_t = X.coin_frame(b, mode)
    o, h, l, c = a['open'], a['high'], a['low'], a['close']
    lib = T.signals(df)
    pat, _ = X.entry_signals(df, o, h, l, c, atr)
    sig = {}
    for side, k in (('L', 0), ('S', 1)):
        for r in T.RULES:
            sig[(r, side)] = np.ascontiguousarray(np.asarray(lib[r][k], dtype=np.bool_))
        for r in X.GEO_RULES + X.CANDLE + X.CONF:
            sig[(r, side)] = np.ascontiguousarray(np.asarray(pat[r][side][0], dtype=np.bool_))
    if DRY:                                                  # same number of signals, at random bars: the output means nothing
        rng = np.random.default_rng(1000 * (1 + DRY_SEED) + ci)
        sig = {k: rng.random(len(c)) < max(v.mean(), 0.003) for k, v in sig.items()}
    return (o, h, l, c, atr, fcum), sig, close_t


def build(mode):
    """coins x days x systems: sum of raw R, sum of excess R, number of trades, booked on the entry day."""
    exits = X.EXITS[mode]
    SYS = [(r, side, e[0]) for r in RULES for side in 'LS' for e in exits]
    sid = {s: k for k, s in enumerate(SYS)}
    coins = T.universe()[:DRY_COINS] if DRY else T.universe()
    n_days = (T.END - T.START).days
    S = np.zeros((len(coins), n_days, len(SYS)))
    E = np.zeros_like(S)
    N = np.zeros(S.shape, np.uint16)
    start = np.zeros(len(coins), int)
    for ci, b in enumerate(coins):
        arr, sig, close_t = coin_signals(b, mode, ci)
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        month = ((close_t.year - T.START.year) * 12 + close_t.month - 1).values
        start[ci] = day[min(T.WARM, len(day) - 1)]
        for side, s in (('L', 1), ('S', -1)):
            for ename, slm, tpm, hold in exits:
                bench = T.bench_all(s, *arr, slm, tpm, hold, T.COST, T.WARM)
                ok = np.isfinite(bench)
                bm = np.bincount(month[ok], bench[ok], minlength=73) / np.maximum(np.bincount(month[ok], minlength=73), 1)
                for r in RULES:
                    idx, out = T.run_system(sig[(r, side)], s, *arr, slm, tpm, hold, T.COST, T.WARM)
                    if len(idx):
                        k, d = sid[(r, side, ename)], day[idx]
                        S[ci, :, k] = np.bincount(d, out, minlength=n_days)
                        E[ci, :, k] = np.bincount(d, out - bm[month[idx]], minlength=n_days)
                        N[ci, :, k] = np.bincount(d, minlength=n_days)
        print(f'  {b}', flush=True)
    return coins, SYS, S, E, N, start


def membership(SYS):
    G = np.zeros((len(SYS), len(PS)))
    for k, (r, side, e) in enumerate(SYS):
        G[k, PID[(FAMILY[r], side, e)]] = 1.0
    return G


def agg(A, mask):
    """coins x days x K -> coins x K, summed over the days of a mask."""
    return np.stack([A[c][mask].sum(0) for c in range(A.shape[0])]).astype(float)


def total(A, ci):
    """days x K, summed over the coins ci."""
    return (A.sum(0) if len(ci) == A.shape[0] else A[ci].sum(0)).astype(float)


# ---------------------------------------------------------------- inference
def two_cells(M, k, mask, split_day):
    """Raw net R per trade before and from the split day, within a day mask."""
    d, out = np.arange(len(mask)), []
    for per in (d < split_day, d >= split_day):
        m = mask & per
        n = M['N'][m, k].sum()
        out.append(M['S'][m, k].sum() / n if n else np.nan)
    return out


def rc(label, tag, M, names, mask, off, split_day, rng, mode, group):
    print(f'\n################ {label} ################')
    print('  (in this round "cells" = raw R per trade in the early / late period of the test, not the four cells of earlier rounds)')
    T.SYSTEMS, T.FAMILY, T.cells = names, FAM_ALL, two_cells
    buf = io.StringIO()
    with contextlib.redirect_stdout(Tee(sys.stdout, buf)):
        res = T.reality_check(M, mask, off, split_day, rng)
    crit = float(re.search(r'critical t for adjusted p < \S+: (\S+)', buf.getvalue()).group(1))
    res['group'] = res.system.apply(group)
    a = res[(res.slice == 'all') & res.t.notna()].copy()
    a['need'] = crit * (a.excess_R / a.t.where(a.t.abs() > 1e-9)).abs()
    print(f'  by group (all days, >= {T.MIN_TRADES} trades): series, raw R > 0, both periods > 0, median raw / excess R per trade, median trades, '
          f'excess R per trade a series needed to reach the critical t {crit:.2f} (median / smallest)')
    for g, x in a.groupby('group', sort=False):
        print(f'    {g:22s} {len(x):4d}  raw>0 {int((x.raw_R > 0).sum()):4d}  both>0 {int(x.cells_positive.sum()):4d}  median raw {x.raw_R.median():+.4f}  '
              f'excess {x.excess_R.median():+.4f}  trades {int(x.n.median()):6d}  needed {x.need.median():.3f} / {x.need.min():.3f}')
        best = x[x.cells_positive].sort_values('t', ascending=False).head(5)
        if len(best):
            print('      highest t with both periods > 0: ' + '   '.join(
                f'{r.system} n={r.n} raw={r.raw_R:+.3f} ex={r.excess_R:+.3f} t={r.t:+.2f} p_adj={r.p_adjusted:.3f}' for r in best.itertuples()))
    res.drop(columns='cells').assign(cell_early=res.cells.apply(lambda x: x[0]), cell_late=res.cells.apply(lambda x: x[1])).to_csv(
        os.path.join(T.ROOT, 'scripts', f'ta_fewcoins_FC_{mode}_{tag}.csv'), index=False)
    ok = bool(res['pass'].any())
    print(f'  -> {label}: {"PASS" if ok else "FAIL"}')
    return ok


# ---------------------------------------------------------------- fixed sets
def fixed_sets(coins, SYS, S, E, N, G):
    cols, names = {'S': [], 'SE': [], 'N': []}, []
    for g, members in SETS.items():
        ci = [coins.index(b) for b in members]
        for key, A in (('S', S), ('SE', E), ('N', N)):
            x = total(A, ci)
            cols[key] += [x, x @ G]
        names += [(r, side, e, g) for r, side, e in SYS] + [(f, side, e, g) for f, side, e in PS]
    M = {k: np.hstack(v) for k, v in cols.items()}
    M['E'] = M['SE']
    return M, names


def set_table(coins, S, E, N, G, valid, split_day):
    print('\n=== descriptive: the fixed sets by family and side, exit A, all rules of the family pooled (not a test) ===')
    days = np.arange(len(valid))
    early, late = valid & (days < split_day), valid & (days >= split_day)
    for g, members in list(SETS.items()) + [('ALL50', coins)]:
        ci = [coins.index(b) for b in members]
        s, e, n = (total(A, ci) @ G for A in (S, E, N))
        print(f'  {g}')
        for f in FAMS:
            for side in 'LS':
                k = PID[(f, side, 'A')]
                nn = n[valid, k].sum()
                if nn:
                    print(f'    {f} {"long " if side == "L" else "short"} n={int(nn):7d}  raw={s[valid, k].sum() / nn:+.3f}  excess={e[valid, k].sum() / nn:+.3f}  '
                          f'raw 2020-23 {s[early, k].sum() / max(n[early, k].sum(), 1):+.3f}  2024-25 {s[late, k].sum() / max(n[late, k].sum(), 1):+.3f}')


def coin_table(coins, SYS, S, E, N, valid, split_day, mode):
    """Per coin, all rules and exits pooled by side. Returns coins x 2 sums (long, short) of raw, excess, trades."""
    days = np.arange(len(valid))
    early, late = valid & (days < split_day), valid & (days >= split_day)
    side_cols = [[k for k, s in enumerate(SYS) if s[1] == side] for side in 'LS']
    tot = {}
    for m, mask in (('all', valid), ('early', early), ('late', late)):
        tot[m] = []
        for A in (S, E, N):
            x = agg(A, mask)
            tot[m].append(np.column_stack([x[:, ks].sum(1) for ks in side_cols]))
    s, e, n = tot['all']
    rows = []
    print('\n=== descriptive: per coin, all rules and exits pooled (not a test; picking coins from this table is hindsight) ===')
    print('    coin: trades, raw R, excess R per trade, long | short | excess of both sides in 2020-23 / 2024-25')
    for c, b in enumerate(coins):
        ee, el = tot['early'][1][c].sum() / max(tot['early'][2][c].sum(), 1), tot['late'][1][c].sum() / max(tot['late'][2][c].sum(), 1)
        rows.append(dict(coin=b, n_long=int(n[c, 0]), raw_long=s[c, 0] / max(n[c, 0], 1), ex_long=e[c, 0] / max(n[c, 0], 1),
                         n_short=int(n[c, 1]), raw_short=s[c, 1] / max(n[c, 1], 1), ex_short=e[c, 1] / max(n[c, 1], 1), ex_early=ee, ex_late=el))
        r = rows[-1]
        print(f'    {b:9s} long n={r["n_long"]:6d} raw={r["raw_long"]:+.3f} ex={r["ex_long"]:+.3f} | short n={r["n_short"]:6d} raw={r["raw_short"]:+.3f} '
              f'ex={r["ex_short"]:+.3f} | excess {ee:+.3f} / {el:+.3f}')
    pd.DataFrame(rows).to_csv(os.path.join(T.ROOT, 'scripts', f'ta_fewcoins_FC_{mode}_percoin.csv'), index=False)
    return s, e, n


def standing(coins, s, e, n, rng):
    print(f'\n=== descriptive: where the fixed sets stand among {N_RAND} random sets of the same size from all coins (all rules and exits pooled; not a test) ===')
    C = len(coins)
    for g, members in SETS.items():
        ci = [coins.index(b) for b in members]
        pick = np.argsort(rng.random((N_RAND, C)), axis=1)[:, :len(ci)]
        line = []
        for j, side in enumerate(('long', 'short')):
            for lab, x in (('raw', s), ('excess', e)):
                val = x[ci, j].sum() / n[ci, j].sum()
                rnd = x[pick, j].sum(1) / n[pick, j].sum(1)
                line.append(f'{side} {lab} {val:+.4f} (median of random sets {np.median(rnd):+.4f}, beats {(val > rnd).mean() * 100:.0f}%)')
        print(f'  {g:8s} ' + '   '.join(line))


# ---------------------------------------------------------------- walk-forward picking
def scores(E, N, start, months):
    """coins x months x K: t of the daily excess series over the days [coin's first day, first day of the previous month)."""
    C, _, K = E.shape
    cut = np.array([((m - 1).start_time - T.START).days for m in months])
    t = np.full((C, len(months), K), -np.inf)
    for c in range(C):
        x = E[c].astype(float)
        cs, cs2, cd = np.cumsum(x, 0)[cut - 1], np.cumsum(x * x, 0)[cut - 1], np.cumsum(N[c] > 0, 0)[cut - 1]
        D = (cut - start[c]).astype(float)[:, None]
        with np.errstate(divide='ignore', invalid='ignore'):
            mean = cs / D
            var = (cs2 - D * mean * mean) / (D - 1)
            tt = mean / np.sqrt(var / D)
        ok = (cd >= MIN_DAYS) & (D > 1) & (var > 0)
        t[c] = np.where(ok, tt, -np.inf)
    return t, cut


def pick_coins(t):
    """For every month and column: the TOPC coins with the highest positive score."""
    order = np.argsort(-t, axis=0, kind='stable')[:TOPC]
    sel = np.zeros(t.shape, bool)
    np.put_along_axis(sel, order, True, axis=0)
    return sel & (t > 0)


def pick_pairs(t, ci):
    """For every month: the top decile of (coin, column) pairs among the coins ci, positive scores only."""
    sel = np.zeros(t.shape, bool)
    for m in range(t.shape[1]):
        v = t[ci, m, :].ravel()
        n = int(np.isfinite(v).sum())
        if not n:
            continue
        top = np.argsort(-v, kind='stable')[:max(1, int(round(DECILE * n)))]
        mask = np.zeros(len(v), bool)
        mask[top[v[top] > 0]] = True
        sel[ci, m, :] = mask.reshape(len(ci), -1)
    return sel


def realise(sel, months, arrs, by_column):
    """Daily sums over the selected (coin, column) pairs during the month they were selected for."""
    n_days = arrs[0].shape[1]
    out = [np.zeros((n_days, sel.shape[2] if by_column else 1)) for _ in arrs]
    for j, m in enumerate(months):
        d0, d1 = (m.start_time - T.START).days, (m.end_time.normalize() - T.START).days + 1
        w = sel[:, j, :].astype(float)
        for o, a in zip(out, arrs):
            x = np.einsum('cdk,ck->dk', a[:, d0:d1, :].astype(float), w)
            o[d0:d1] = x if by_column else x.sum(1, keepdims=True)
    return out


def walk(coins, SYS, S, E, N, G, start):
    months = pd.period_range(T.OOS_START, T.END - pd.Timedelta(days=1), freq='M')
    SP, EP, NP = S @ G, E @ G, N @ G
    tS, _ = scores(E, N, start, months)
    tP, _ = scores(EP, NP, start, months)
    selS, selP = pick_coins(tS), pick_coins(tP)
    aS, aP = realise(selS, months, [S, E, N], True), realise(selP, months, [SP, EP, NP], True)
    names = [(r, side, e, 'top5') for r, side, e in SYS] + [(f, side, e, 'top5') for f, side, e in PS]
    parts = {'S': [aS[0], aP[0]], 'SE': [aS[1], aP[1]], 'N': [aS[2], aP[2]]}
    print('\n=== descriptive: what the walk-forward picked (not a test) ===')
    for lab, sel, t in (('systems', selS, tS), ('pools', selP, tP)):
        per = sel.sum(0)
        share = sel.sum((1, 2)) / max(sel.sum(), 1)
        top = np.argsort(-share)[:8]
        print(f'  {lab}: column-months {per.size}, with 5 coins {int((per == TOPC).sum())}, with 1-4 {int(((per > 0) & (per < TOPC)).sum())}, flat {int((per == 0).sum())}; '
              f'coins with a score, median per column-month {int(np.median(np.isfinite(t).sum(0)))}')
        print('    most picked coins: ' + '  '.join(f'{coins[c]} {share[c] * 100:.1f}%' for c in top)
              + '   fixed-set coins: ' + '  '.join(f'{b} {share[coins.index(b)] * 100:.1f}%' for b in SETS['LIVE5']))
    for u, members in (('BTC+ETH', SETS['BTC+ETH']), ('LIVE5', SETS['LIVE5']), ('ALL50', coins)):
        ci = [coins.index(b) for b in members]
        for lvl, t, arrs in (('pools', tP, [SP, EP, NP]), ('systems', tS, [S, E, N])):
            sel = pick_pairs(t, ci)
            s, e, n = realise(sel, months, arrs, False)
            parts['S'].append(s)
            parts['SE'].append(e)
            parts['N'].append(n)
            names.append(('SPEC', lvl, u))
            print(f'  specialisation {lvl} within {u}: pairs held per month, median {int(np.median(sel.sum((0, 2))))} (min {int(sel.sum((0, 2)).min())}, '
                  f'max {int(sel.sum((0, 2)).max())}) of {len(ci) * t.shape[2]}')
    M = {k: np.hstack(v) for k, v in parts.items()}
    M['E'] = M['SE']
    return M, names, aS, aP


def picking_effect(SYS, aS, aP, ALL, oos, split_day, rng):
    """S3: pooled excess R per trade of 'each system / pool on its 5 best coins' minus the same on all coins."""
    print('\n=== SECONDARY S3: does picking coins add anything? (pooled by side; top-5 coins minus all coins) ===')
    days = np.arange(len(oos))
    masks = {'d_early': oos & (days < split_day), 'd_late': oos & (days >= split_day)}
    W = T.block_weights(int(oos.sum()), T.N_RC, rng)
    per = lambda x, n, m: x[m].sum() / n[m].sum()  # noqa: E731
    rows, boots = [], []
    for lvl, a, names in (('systems', aS, SYS), ('pools', aP, PS)):
        for side in 'LS':
            ks = [k for k, s in enumerate(names) if s[1] == side]
            ka = [k for k, s in enumerate(SYS) if s[1] == side]
            st, et, nt = (x[:, ks].sum(1) for x in a)
            sa, ea, na = (ALL[key][:, ka].sum(1) for key in ('S', 'SE', 'N'))
            rows.append(dict(level=lvl, side=side, n_top=int(nt[oos].sum()), n_all=int(na[oos].sum()), raw_top=per(st, nt, oos), raw_all=per(sa, na, oos),
                             ex_top=per(et, nt, oos), ex_all=per(ea, na, oos), diff=per(et, nt, oos) - per(ea, na, oos),
                             **{lab: per(et, nt, m) - per(ea, na, m) for lab, m in masks.items()}))
            boots.append((W @ et[oos]) / (W @ nt[oos]) - (W @ ea[oos]) / (W @ na[oos]))
    res, B = pd.DataFrame(rows), np.column_stack(boots)
    sd = B.std(0, ddof=1)
    res['t'] = res['diff'].values / sd
    mx = ((B - res['diff'].values[None, :]) / sd[None, :]).max(1)
    res['p_adj'] = [(mx >= v).mean() for v in res.t]
    res['helps'] = (res.p_adj < 0.05) & (res.d_early > 0) & (res.d_late > 0)
    print(f'  critical t of the maximum over the 4 differences: 5% {np.quantile(mx, 0.95):.2f}')
    for r in res.itertuples():
        print(f'  {r.level:7s} {"long " if r.side == "L" else "short"} top-5 coins: n={r.n_top:8d} raw={r.raw_top:+.4f} excess={r.ex_top:+.4f}   all coins: n={r.n_all:8d} raw={r.raw_all:+.4f} '
              f'excess={r.ex_all:+.4f}   diff={r.diff:+.4f} (t={r.t:+.2f}, p_adj={r.p_adj:.3f})  2021-23 {r.d_early:+.4f}  2024-25 {r.d_late:+.4f}' + ('  HELPS' if r.helps else ''))
    return res


# ---------------------------------------------------------------- persistence of coin differences
def rank_unit(x):
    r = pd.Series(x).rank().values
    r = r - r.mean()
    return r / np.sqrt((r * r).sum())


def persistence(label, EA, NA, EB, NB, min_tr, rng):
    """Mean over columns of the Spearman correlation over coins of excess R per trade in A against B; joint permutation p."""
    ok = (NA >= min_tr) & (NB >= min_tr)
    with np.errstate(divide='ignore', invalid='ignore'):
        a, b = EA / NA, EB / NB
    U = rng.random((N_PERM, ok.shape[0]))
    rho, perm = [], np.zeros(N_PERM)
    for k in range(ok.shape[1]):
        idx = np.where(ok[:, k])[0]
        if len(idx) < MIN_COINS:
            continue
        ra, rb = rank_unit(a[idx, k]), rank_unit(b[idx, k])
        if not (np.isfinite(ra).all() and np.isfinite(rb).all()):
            continue
        rho.append(float(ra @ rb))
        perm += rb[np.argsort(U[:, idx], axis=1)] @ ra
    if not rho:
        print(f'  {label}: no column with enough coins')
        return np.nan, np.nan
    stat, perm = float(np.mean(rho)), perm / len(rho)
    p = float((perm >= stat).mean())
    print(f'  {label}: columns used {len(rho)}, mean rank correlation {stat:+.3f} (share of columns > 0: {np.mean(np.array(rho) > 0) * 100:.0f}%), '
          f'permutation p={p:.4f}; 95% of permutations below {np.quantile(perm, 0.95):+.3f}')
    return stat, p


def coin_persistence(E, N, G, valid, split_day, rng, mode):
    print('\n=== SECONDARY S1 / S2: do coins differ persistently? (excess R per trade per coin, rank correlation over coins) ===')
    print('  largest mean rank correlation in 19 runs with random signals (reference only): ' + '   '.join(f'{k[0]} {k[1]} {v:+.3f}' for k, v in CAL[mode].items()))
    days = np.arange(len(valid))
    month = ((T.START + pd.to_timedelta(days, unit='D')).month.values % 2).astype(bool)
    halves = {'S1 2020-23 vs 2024-25': (valid & (days < split_day), valid & (days >= split_day)), 'S2 odd vs even months': (valid & month, valid & ~month)}
    out = {}
    for lab, (mA, mB) in halves.items():
        EA, NA, EB, NB = agg(E, mA), agg(N, mA), agg(E, mB), agg(N, mB)
        out[(lab[:2], 'pools')] = persistence(f'{lab}, 36 pools', EA @ G, NA @ G, EB @ G, NB @ G, MIN_S1['pools'], rng)
        out[(lab[:2], 'systems')] = persistence(f'{lab}, 486 systems', EA, NA, EB, NB, MIN_S1['systems'], rng)
    stat, p = out[('S1', 'pools')]
    print(f'  -> S1 "coins differ persistently": {"YES" if stat > 0 and p < 0.05 else "NO"}')
    return out


# ---------------------------------------------------------------- code checks
def selftest():
    """Synthetic numbers only: the walk-forward code against plain loops, and no use of data after the cut."""
    rng = np.random.default_rng(5)
    C, D, K = 9, 900, 7
    prob = np.array([0.004, 0.03, 0.15, 0.15, 0.3, 0.06, 0.5])       # sparse columns too, so that some cells have no score
    N = ((rng.random((C, D, K)) < prob[None, None, :]) * rng.integers(1, 4, (C, D, K))).astype(np.uint16)
    E = rng.normal(0, 1, (C, D, K)) * (N > 0)
    start = rng.integers(0, 420, C)
    for c in range(C):
        E[c, :start[c]], N[c, :start[c]] = 0, 0
    months = pd.period_range('2021-03', '2022-05', freq='M')
    t, cut = scores(E, N, start, months)
    assert cut[0] == (pd.Timestamp('2021-02-01') - T.START).days and cut[-1] == (pd.Timestamp('2022-04-01') - T.START).days
    for _ in range(300):
        c, j, k = int(rng.integers(C)), int(rng.integers(len(months))), int(rng.integers(K))
        x = E[c, start[c]:cut[j], k]
        ref = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if (N[c, start[c]:cut[j], k] > 0).sum() >= MIN_DAYS else -np.inf
        assert (np.isinf(ref) and np.isinf(t[c, j, k])) or abs(ref - t[c, j, k]) < 1e-8, (c, j, k, ref, t[c, j, k])
    assert np.isfinite(t).any() and np.isinf(t).any()
    sel = pick_coins(t)
    for j in range(len(months)):
        for k in range(K):
            v = t[:, j, k]
            ref = {int(c) for c in sorted(range(C), key=lambda c: -v[c])[:TOPC] if v[c] > 0}
            assert set(np.where(sel[:, j, k])[0].tolist()) == ref
    ci = [0, 3, 4]
    sp = pick_pairs(t, ci)
    assert not sp[[c for c in range(C) if c not in ci]].any()
    held = 0
    for j in range(len(months)):
        v = t[ci, j, :].ravel()
        elig = [i for i in range(len(v)) if np.isfinite(v[i])]
        k = max(1, int(round(DECILE * len(elig)))) if elig else 0
        ref = {i for i in sorted(elig, key=lambda i: -v[i])[:k] if v[i] > 0}
        assert set(np.where(sp[ci, j, :].ravel())[0].tolist()) == ref
        held += len(ref)
    assert held > 0
    j = 6
    E2, N2 = E.copy(), N.copy()
    E2[:, cut[j]:], N2[:, cut[j]:] = rng.normal(0, 5, E2[:, cut[j]:].shape), 1
    t2, _ = scores(E2, N2, start, months)
    assert np.array_equal(t[:, :j + 1], t2[:, :j + 1]) and not np.array_equal(t[:, j + 1:], t2[:, j + 1:])
    (se,), (sp1,) = realise(sel, months, [E], True), realise(sp, months, [E], False)
    for j, k in ((0, 1), (4, 2), (len(months) - 1, 6)):
        d0, d1 = (months[j].start_time - T.START).days, (months[j].end_time.normalize() - T.START).days + 1
        assert cut[j] <= d0 - 28
        assert np.allclose(se[d0:d1, k], sum(E[c, d0:d1, k] for c in np.where(sel[:, j, k])[0]) if sel[:, j, k].any() else 0.0)
        assert np.allclose(sp1[d0:d1, 0], sum(E[c, d0:d1, kk] for c in range(C) for kk in range(K) if sp[c, j, kk]) if sp[:, j, :].any() else 0.0)
    d_first = (months[0].start_time - T.START).days
    assert not se[:d_first].any() and not sp1[:d_first].any()
    a = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    assert abs(rank_unit(a) @ rank_unit(a) - 1) < 1e-12 and abs(rank_unit(a) @ rank_unit(-a) + 1) < 1e-12
    assert len(RULES) == 81 and len(PS) == 36
    print('selftest ok (synthetic numbers): scores equal a plain recomputation on 300 random cells; coin and pair picking equal plain loops; '
          'scores of a month do not change when everything from its cut-off on is replaced; realised series equal plain sums', flush=True)


def main():
    assert MODE in X.EXITS, 'usage: prereg_ta_fewcoins.py 1h|4h [check|dry]'
    selftest()
    if CHECK:
        return
    rng = np.random.default_rng(SEED + (0 if MODE == '1h' else 1))
    coins, SYS, S, E, N, start = build(MODE)
    G = membership(SYS)
    n_days = (T.END - T.START).days
    dates = T.START + pd.to_timedelta(np.arange(n_days), unit='D')
    ann = T.btc_ann30().shift(1).reindex(dates)
    ALL = {'S': S.sum(0), 'SE': E.sum(0), 'N': N.sum(0).astype(float)}
    first = int(np.argmax(ALL['N'].sum(1) > 0))
    valid = (np.arange(n_days) >= first) & ann.notna().values
    off = (ann <= T.GATE).values
    split_day = (T.SPLIT - T.START).days
    oos = valid & (np.arange(n_days) >= (T.OOS_START - T.START).days)
    col = {s: k for k, s in enumerate(SYS)}
    print(f'\n[{MODE}] coins={len(coins)}  systems={len(SYS)}  trades={int(ALL["N"].sum()):,}  days={int(valid.sum())}  off days={int((valid & off).sum())}  '
          f'walk-forward days={int(oos.sum())}  alpha={T.ALPHA}  min trades={T.MIN_TRADES}')
    if DRY:
        print(f'########## DRY RUN: {len(coins)} coins, every signal replaced by random bars (seed {DRY_SEED}) - every number below is meaningless ##########')
    print('pipeline check (the totals over all coins must reproduce the earlier rounds):')
    for r, side, n0, r0 in ([] if DRY else REF[MODE]):
        k = col[(r, side, 'A')]
        n1, r1 = int(ALL['N'][valid, k].sum()), ALL['S'][valid, k].sum() / ALL['N'][valid, k].sum()
        print(f'  {r}|{side}|A  n={n1} raw={r1:+.4f}   earlier: n={n0} raw={r0:+.4f}   {"ok" if n1 == n0 and abs(r1 - r0) < 6e-5 else "MISMATCH"}')
        assert n1 == n0 and abs(r1 - r0) < 6e-5, 'baseline not reproduced'
    for g, members in SETS.items():
        assert all(b in coins for b in members), g

    s, e, n = coin_table(coins, SYS, S, E, N, valid, split_day, MODE)
    set_table(coins, S, E, N, G, valid, split_day)
    names = ('FC1', 'FC3') if MODE == '1h' else ('FC2', 'FC4')
    M, sys_names = fixed_sets(coins, SYS, S, E, N, G)
    p1 = rc(f'{names[0]} fixed sets {MODE}', 'sets', M, sys_names, valid, off, split_day, rng, MODE,
            lambda x: f'{x.split("|")[3]} {"pools" if x.split("|")[0] in FAMS else "systems"}')
    pers = coin_persistence(E, N, G, valid, split_day, rng, MODE)
    standing(coins, s, e, n, rng)
    Mw, w_names, aS, aP = walk(coins, SYS, S, E, N, G, start)
    p2 = rc(f'{names[1]} walk-forward picking {MODE}', 'walk', Mw, w_names, oos, off, split_day, rng, MODE,
            lambda x: 'specialisation' if x.startswith('SPEC') else f'top5 {"pools" if x.split("|")[0] in FAMS else "systems"}')
    pe = picking_effect(SYS, aS, aP, ALL, oos, split_day, rng)
    pe.to_csv(os.path.join(T.ROOT, 'scripts', f'ta_fewcoins_FC_{MODE}_picking.csv'), index=False)
    st, pv = pers[('S1', 'pools')]
    print(f'\nSUMMARY [{MODE}]: {names[0]} {"PASS" if p1 else "FAIL"}   {names[1]} {"PASS" if p2 else "FAIL"}   '
          f'secondary: coins differ persistently (S1 pools): {"YES" if st > 0 and pv < 0.05 else "NO"} (mean rank correlation {st:+.3f}, p={pv:.4f});  '
          f'picking helps (S3): {", ".join(pe[pe.helps].level + ":" + pe[pe.helps].side) or "none"}')


if __name__ == '__main__':
    main()
