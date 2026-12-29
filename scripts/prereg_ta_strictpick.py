"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第十六輪 PK", 2026-11-28).
Round 15 found that coins really differ in how they respond to the 81 entry
rules and that trading each system only on its 5 best coins (walk-forward)
adds about +0.01R per trade at 1H - real, but a fifth of the cost. The user
chose the follow-up "pick more strictly". This round asks whether a stricter
pick (1-2 coins, a score threshold, the top 1 % / 3 % of coin-rule pairs, or
a score from the last 12 months only) adds enough to end up positive.

  python scripts/prereg_ta_strictpick.py 1h|4h [check|dry]

Everything up to the per-coin tensors is the frozen round-15 code
(prereg_ta_fewcoins.build): 50 coins, DEV 2020-01 .. 2025-12 (2026 and the 54
new coins are NOT read), 81 rules x long / short x exits A, B, C = 486
systems, 36 family pools, entry at the close of the signal bar, cost 0.14 %,
R = net return / stop distance, EXCESS R = R minus the mean R of entering at
every bar of the same coin, side, exit and month. Trading months 2021-03 ..
2025-12; every pick for a month uses trades up to the end of the month before
last only (as in round 15).

WHAT IS SCORED, three levels: a (coin, system) pair, a (coin, family pool)
pair, or a (coin, side) pair = all 243 long (or short) systems of the coin
together ("which 1-2 coins are best for technical analysis as a whole").
SCORE = t of the pair's daily excess series
  ex  from the coin's first day (the round-15 score)
  tr  over the last 365 days before the cut-off (round 15: differences between
      coins are much stronger within a period than across periods)
at least 20 days with trades in either case.

PICKS (all fixed here; TOP5 and F10 are the references - at the system and
pool level they are the round-15 picks):
  TOP1 / TOP2  each column on its 1 / 2 coins with the highest positive score
  T2 / T3      every pair with score >= 2 / >= 3
  F1 / F3      the top 1 % / 3 % of all pairs that have a score, positive only

HYPOTHESES, Bonferroni alpha = 0.05 / 4, round-8 reality check (daily EXCESS
series, all days and OFF days, 5-day blocks, 5,000 draws, >= 100 trades).
Pass = adjusted p < alpha and raw R per trade > 0 in 2021-23 and in 2024-25.
  PK1 / PK2  1H / 4H, pooled portfolios: 6 picks x 2 scores x 3 levels x
             long / short / both = 108 series
  PK3 / PK4  1H / 4H, single series: each of the 486 systems and 36 pools on
             its TOP1 and on its TOP2 coins, 2 scores = 2,088 series
SECONDARY ANALYSIS (registered; explains, does not gate):
  D1 is stricter better? Pooled excess R per trade of every pick minus its
     reference with the same score and level (TOP1, TOP2 - TOP5; T2, T3, F1,
     F3 - F10), by side: 72 differences. And is the recent score better? TOP5
     and F10 with the 365-day score minus the same with the full-history
     score: 12 differences. One joint block bootstrap over the 84 (one-sided,
     differences with < 100 trades in either period left out). "Helps" =
     adjusted p < 0.05 and the difference > 0 in 2021-23 and in 2024-25.
  D2 (printed, no test) realised R of the next month by the coin's rank and
     by the score itself; the gap to break-even of every portfolio.
Nothing is re-tuned; run once per bar size. A passer is not a strategy yet:
it gets one read of 2026 in a separately registered step.

CALIBRATION done before freezing (dry runs: all 50 coins, every signal
replaced by random bars at the same rate; 19 per bar size): all 76 main
verdicts FAIL. Highest t over runs / critical t: PK1 2.50 / 3.81-4.04,
PK2 2.88 / 4.01-4.21, PK3 3.97 / 4.61-4.73, PK4 4.01 / 4.50-4.64; smallest
adjusted p 0.077. D1: 0 of 2,707 differences "help", highest t 2.92 against
3.12-3.20; smallest detectable difference about 0.015-0.016R per trade.
Note: with random signals the best pooled portfolio has raw R > 0 in 11 / 18
of 19 runs (1H / 4H, mean +0.012 / +0.024R), so a positive raw R alone means
nothing - the significance gate is what matters.
"""
import contextlib
import io
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_fewcoins as F  # noqa: E402  (frozen round 15; parses the command line: mode [check|dry], env FC_DRY_COINS / FC_DRY_SEED)

T, X = F.T, F.X
MODE, CHECK, DRY = F.MODE, F.CHECK, F.DRY
T.ALPHA, T.MIN_TRADES = 0.05 / 4, 100
SEED = 20261204
WINDOWS = {'ex': None, 'tr': 365}
RANKS, CUTS, FRACS = {'TOP1': 1, 'TOP2': 2}, {'T2': 2.0, 'T3': 3.0}, {'F1': 0.01, 'F3': 0.03}
REFS = {'TOP5': 5, 'F10': 0.10}                                  # the round-15 picks
TESTED = list(RANKS) + list(CUTS) + list(FRACS)
LEVELS = ('systems', 'pools', 'coins')                            # what is scored per coin: one system, one family pool, or everything of one side
COIN_COLS = [('ALL', 'L', '-'), ('ALL', 'S', '-')]
SIDES = {'L': 'long ', 'S': 'short', 'LS': 'both '}
STRICT = [('TOP1', 'TOP5'), ('TOP2', 'TOP5'), ('T2', 'F10'), ('T3', 'F10'), ('F1', 'F10'), ('F3', 'F10')]
FAM_POOLED = {s: s for s in TESTED}
# round-15 results that this build must reproduce with the round-15 score: pick, level, side -> trades, excess R per trade
REF15 = {'1h': {('TOP5', 'systems', 'L'): (525934, 0.018412), ('TOP5', 'systems', 'S'): (548057, 0.002247), ('TOP5', 'pools', 'L'): (530617, 0.020267),
                ('TOP5', 'pools', 'S'): (543184, 0.002179), ('F10', 'pools', 'LS'): (736852, 0.018825), ('F10', 'systems', 'LS'): (960246, 0.020482)},
         '4h': {('TOP5', 'systems', 'L'): (142337, 0.012973), ('TOP5', 'systems', 'S'): (151591, -0.001200), ('TOP5', 'pools', 'L'): (148696, 0.012843),
                ('TOP5', 'pools', 'S'): (156655, -0.004783), ('F10', 'pools', 'LS'): (239276, 0.020392), ('F10', 'systems', 'LS'): (240574, 0.021431)}}


# ---------------------------------------------------------------- scores and picks
def scores_win(E, N, start, months, window):
    """coins x months x K: t of the daily excess series over the days [max(coin's first day, cut - window), cut);
    cut = first day of the previous month; window None = from the coin's first day (equals the round-15 score)."""
    C, _, K = E.shape
    cut = np.array([((m - 1).start_time - T.START).days for m in months])
    t = np.full((C, len(months), K), -np.inf)
    zero = np.zeros((1, K))
    for c in range(C):
        x = E[c].astype(float)
        cs, cs2, cd = (np.vstack([zero, np.cumsum(v, 0)]) for v in (x, x * x, (N[c] > 0).astype(float)))
        lo = np.minimum(cut, start[c] if window is None else np.maximum(start[c], cut - window))
        D = (cut - lo).astype(float)[:, None]
        s1, s2, nd = cs[cut] - cs[lo], cs2[cut] - cs2[lo], cd[cut] - cd[lo]
        with np.errstate(divide='ignore', invalid='ignore'):
            mean = s1 / D
            var = (s2 - D * mean * mean) / (D - 1)
            tt = mean / np.sqrt(var / D)
        ok = (nd >= F.MIN_DAYS) & (D > 1) & (var > 0)
        t[c] = np.where(ok, tt, -np.inf)
    return t, cut


def rank_of(t):
    """coins x months x K: 0-based rank of the coin within its (month, column), highest score first, ties to the earlier coin."""
    order = np.argsort(-t, axis=0, kind='stable')
    rk = np.empty(t.shape, int)
    np.put_along_axis(rk, order, np.arange(t.shape[0])[:, None, None], axis=0)
    return rk


def pick_frac(t, frac):
    """For every month: the top fraction of all (coin, column) pairs that have a score, positive scores only."""
    sel = np.zeros(t.shape, bool)
    for m in range(t.shape[1]):
        v = t[:, m, :].ravel()
        n = int(np.isfinite(v).sum())
        if not n:
            continue
        top = np.argsort(-v, kind='stable')[:max(1, int(round(frac * n)))]
        mask = np.zeros(len(v), bool)
        mask[top[v[top] > 0]] = True
        sel[:, m, :] = mask.reshape(t.shape[0], -1)
    return sel


def selections(t):
    rk, pos, fin = rank_of(t), t > 0, np.isfinite(t)
    sel = {name: (rk < k) & pos for name, k in {**RANKS, 'TOP5': REFS['TOP5']}.items()}
    sel.update({name: t >= c for name, c in CUTS.items()})
    sel.update({name: pick_frac(t, f) for name, f in {**FRACS, 'F10': REFS['F10']}.items()})
    by_rank = {'rank 1': pos & (rk == 0), 'rank 2': pos & (rk == 1), 'rank 3-5': pos & (rk >= 2) & (rk <= 4), 'rank 6-10': pos & (rk >= 5) & (rk <= 9),
               'rank 11+': pos & (rk >= 10), 'score <= 0': fin & ~pos, 'no score': ~fin}
    by_score = {'no score': ~fin, 't <= 0': fin & ~pos, '0 < t <= 1': pos & (t <= 1), '1 < t <= 2': (t > 1) & (t <= 2), '2 < t <= 3': (t > 2) & (t <= 3),
                't > 3': t > 3}
    return sel, by_rank, by_score


def side_cols(names):
    return {side: [k for k, s in enumerate(names) if s[1] in side] for side in SIDES}


def portfolios(coins, SYS, S, E, N, G, start, months):
    """P[(pick, score, level, side)] = daily sums (raw R, excess R, trades) of the pooled portfolio; single[...] = the same per column."""
    G2 = np.array([[1.0 if s[1] == side else 0.0 for side in 'LS'] for s in SYS])          # all long systems / all short systems of a coin
    arrs = {'systems': ([S, E, N], SYS), 'pools': ([S @ G, E @ G, N @ G], F.PS), 'coins': ([S @ G2, E @ G2, N @ G2], COIN_COLS)}
    P, single, buckets, held = {}, {}, [], {}
    for lvl in LEVELS:
        a3, names = arrs[lvl]
        cols = side_cols(names)
        for w, win in WINDOWS.items():
            t, _ = scores_win(a3[1], a3[2], start, months, win)
            sel, by_rank, by_score = selections(t)
            for pick, m in sel.items():
                a = F.realise(m, months, a3, True)
                for side, ks in cols.items():
                    P[(pick, w, lvl, side)] = tuple(x[:, ks].sum(1) for x in a)
                if pick in RANKS:
                    single[(pick, w, lvl)] = a
                per, share = m.sum((0, 2)), m.sum((1, 2)) / max(m.sum(), 1)
                held[(pick, w, lvl)] = (int(np.median(per)), int(per.min()), int(per.max()), m.shape[0] * m.shape[2],
                                        '  '.join(f'{coins[c]} {share[c] * 100:.1f}%' for c in np.argsort(-share)[:6]))
            for table, bs in (('rank', by_rank), ('score', by_score)):
                assert np.array_equal(sum(b.astype(int) for b in bs.values()), np.ones(t.shape, int)), 'buckets must partition the pairs'
                for b, m in bs.items():
                    a = F.realise(m, months, a3, True)
                    for side in 'LS':
                        buckets.append((table, lvl, w, b, side) + tuple(x[:, cols[side]].sum(1) for x in a))
            print(f'  picks done: {lvl} {w}', flush=True)
    return P, single, buckets, held


# ---------------------------------------------------------------- inference
def rc(label, tag, M, names, fam, mask, off, split_day, rng, mode, group):
    print(f'\n################ {label} ################')
    print('  (in this round "cells" = raw R per trade in 2021-23 / 2024-25, not the four cells of rounds 8-13)')
    T.SYSTEMS, T.FAMILY, T.cells = names, fam, F.two_cells
    buf = io.StringIO()
    with contextlib.redirect_stdout(F.Tee(sys.stdout, buf)):
        res = T.reality_check(M, mask, off, split_day, rng)
    crit = float(re.search(r'critical t for adjusted p < \S+: (\S+)', buf.getvalue()).group(1))
    res['group'] = res.system.apply(group)
    a = res[(res.slice == 'all') & res.t.notna()].copy()
    a['need'] = crit * (a.excess_R / a.t.where(a.t.abs() > 1e-9)).abs()
    print(f'  by group (all days, >= {T.MIN_TRADES} trades): series, raw R > 0, both periods > 0, median raw / excess R per trade, median trades, '
          f'excess R per trade a series needed to reach the critical t {crit:.2f} (median / smallest), highest t')
    for g, x in a.groupby('group', sort=False):
        print(f'    {g:18s} {len(x):4d}  raw>0 {int((x.raw_R > 0).sum()):4d}  both>0 {int(x.cells_positive.sum()):4d}  median raw {x.raw_R.median():+.4f}  '
              f'excess {x.excess_R.median():+.4f}  trades {int(x.n.median()):7d}  needed {x.need.median():.3f} / {x.need.min():.3f}  max t {x.t.max():+.2f}')
        best = x[x.cells_positive].sort_values('t', ascending=False).head(3)
        if len(best):
            print('      highest t with both periods > 0: ' + '   '.join(
                f'{r.system} n={r.n} raw={r.raw_R:+.3f} ex={r.excess_R:+.3f} t={r.t:+.2f} p_adj={r.p_adjusted:.3f}' for r in best.itertuples()))
    res.drop(columns='cells').assign(cell_early=res.cells.apply(lambda x: x[0]), cell_late=res.cells.apply(lambda x: x[1])).to_csv(
        os.path.join(T.ROOT, 'scripts', f'ta_strictpick_PK_{mode}_{tag}.csv'), index=False)
    ok = bool(res['pass'].any())
    print(f'  -> {label}: {"PASS" if ok else "FAIL"}')
    return ok


def differences(P, pairs, oos, split_day, rng):
    """Pooled excess R per trade of series a minus series b, joint one-sided block bootstrap over all pairs with enough trades."""
    days = np.arange(len(oos))
    masks = {'all': oos, 'early': oos & (days < split_day), 'late': oos & (days >= split_day)}
    keys = sorted({k for p in pairs for k in p[2:]})
    idx = {k: i for i, k in enumerate(keys)}
    Em, Nm = np.column_stack([P[k][1] for k in keys]), np.column_stack([P[k][2] for k in keys])
    W = T.block_weights(int(oos.sum()), T.N_RC, rng)
    BE, BN = W @ Em[oos], W @ Nm[oos]
    tot = {m: (Em[mask].sum(0), Nm[mask].sum(0)) for m, mask in masks.items()}

    def per(k, m):
        e, n = tot[m]
        return e[idx[k]] / n[idx[k]] if n[idx[k]] else np.nan

    rows, boots = [], []
    for lab, kind, a, b in pairs:
        enough = all(tot[m][1][idx[k]] >= T.MIN_TRADES for k in (a, b) for m in ('early', 'late'))
        rows.append(dict(kind=kind, comparison=lab, score=a[1], level=a[2], side=a[3], n_a=int(tot['all'][1][idx[a]]), n_b=int(tot['all'][1][idx[b]]),
                         ex_a=per(a, 'all'), ex_b=per(b, 'all'), diff=per(a, 'all') - per(b, 'all'), d_early=per(a, 'early') - per(b, 'early'),
                         d_late=per(a, 'late') - per(b, 'late'), tested=enough))
        if enough:
            with np.errstate(divide='ignore', invalid='ignore'):
                boots.append(BE[:, idx[a]] / BN[:, idx[a]] - BE[:, idx[b]] / BN[:, idx[b]])
    res = pd.DataFrame(rows)
    res['t'], res['p_adj'], res['detectable'], crit = np.nan, np.nan, np.nan, np.nan
    if boots:
        B = np.column_stack(boots)
        sd = np.nanstd(B, 0, ddof=1)
        good = sd > 0                                            # two identical series are not a test
        res.loc[res.tested, 'tested'] = good
        B, sd = B[:, good], sd[good]
    if res.tested.any():
        d = res.loc[res.tested, 'diff'].values
        z = np.where(np.isfinite(B), (B - d[None, :]) / sd[None, :], -np.inf)
        mx = z.max(1)
        res.loc[res.tested, 't'] = d / sd
        res.loc[res.tested, 'p_adj'] = [(mx >= v).mean() for v in d / sd]
        res.loc[res.tested, 'detectable'] = np.quantile(mx, 0.95) * sd
        crit = float(np.quantile(mx, 0.95))
    res['helps'] = res.tested & (res.p_adj < 0.05) & (res.d_early > 0) & (res.d_late > 0)
    return res, crit


# ---------------------------------------------------------------- printed tables
def per_trade(x, n, m):
    return x[m].sum() / n[m].sum() if n[m].sum() else np.nan


def pooled_table(P, held, ALL, oos, split_day):
    days = np.arange(len(oos))
    early, late = oos & (days < split_day), oos & (days >= split_day)
    print('\n=== the pooled portfolios, trading months 2021-03 .. 2025-12 (descriptive; the tests follow) ===')
    print('    bench = raw - excess = what entering at every bar of the same coin-months earns; "to zero" = extra excess R per trade the portfolio still lacks')
    rows = []
    for side, lab in SIDES.items():
        s, e, n = ALL[side]
        print(f'  all 50 coins, all systems, no picking, {lab}: n={int(n[oos].sum()):8d}  raw={per_trade(s, n, oos):+.4f}  excess={per_trade(e, n, oos):+.4f}')
    for lvl in LEVELS:
        for w in WINDOWS:
            print(f'  {lvl}, score {"from the first day" if w == "ex" else "from the last 365 days"} ({w})')
            for pick in list(REFS)[:1] + list(RANKS) + list(REFS)[1:] + list(CUTS) + list(FRACS):
                h = held[(pick, w, lvl)]
                print(f'    {pick:5s}{" (reference)" if pick in REFS else ""}: pairs held per month, median {h[0]} (min {h[1]}, max {h[2]}) of {h[3]}; most picked coins: {h[4]}')
                for side, lab in SIDES.items():
                    s, e, n = P[(pick, w, lvl, side)]
                    nn = int(n[oos].sum())
                    raw, ex = per_trade(s, n, oos), per_trade(e, n, oos)
                    rows.append(dict(level=lvl, score=w, pick=pick, side=side, n=nn, raw=raw, excess=ex, raw_early=per_trade(s, n, early),
                                     raw_late=per_trade(s, n, late), ex_early=per_trade(e, n, early), ex_late=per_trade(e, n, late)))
                    if nn:
                        print(f'      {lab} n={nn:8d}  raw={raw:+.4f}  excess={ex:+.4f}  bench={raw - ex:+.4f}  to zero={max(-raw, 0):.4f}  '
                              f'raw 2021-23 {rows[-1]["raw_early"]:+.4f} / 2024-25 {rows[-1]["raw_late"]:+.4f}  excess {rows[-1]["ex_early"]:+.4f} / {rows[-1]["ex_late"]:+.4f}')
                    else:
                        print(f'      {lab} no trades')
    return pd.DataFrame(rows)


def bucket_table(buckets, ALL, oos, split_day):
    days = np.arange(len(oos))
    early, late = oos & (days < split_day), oos & (days >= split_day)
    print('\n=== SECONDARY D2: what the score of a pair says about its next month (pooled R per trade; descriptive, no test) ===')
    rows, last = [], None
    for table, lvl, w, b, side, s, e, n in buckets:
        if (table, lvl, w) != last:
            last = (table, lvl, w)
            print(f'  {lvl}, score {w}, by {"rank of the coin within its column" if table == "rank" else "score"}:')
        rows.append(dict(table=table, level=lvl, score=w, bucket=b, side=side, n=int(n[oos].sum()), raw=per_trade(s, n, oos), excess=per_trade(e, n, oos),
                         ex_early=per_trade(e, n, early), ex_late=per_trade(e, n, late)))
        r = rows[-1]
        if side == 'S':
            q = rows[-2]
            print(f'    {b:11s} long n={q["n"]:8d} raw={q["raw"]:+.4f} excess={q["excess"]:+.4f} ({q["ex_early"]:+.4f} / {q["ex_late"]:+.4f})   '
                  f'short n={r["n"]:8d} raw={r["raw"]:+.4f} excess={r["excess"]:+.4f} ({r["ex_early"]:+.4f} / {r["ex_late"]:+.4f})')
    res = pd.DataFrame(rows)
    for (table, lvl, w, side), x in res.groupby(['table', 'level', 'score', 'side']):
        assert x.n.sum() == int(ALL[side][2][oos].sum()), 'the buckets must add up to all trades'
    return res


def difference_table(res, crit):
    print('\n=== SECONDARY D1: is stricter better, is the recent score better? (pooled excess R per trade, a minus b; one joint bootstrap) ===')
    print(f'  differences tested {int(res.tested.sum())} of {len(res)}; critical t of the maximum, 5%: {crit:.2f}; '
          f'smallest difference this could detect, median {res.detectable.median():.4f} (range {res.detectable.min():.4f} .. {res.detectable.max():.4f})')
    for r in res.itertuples():
        head = f'  {r.level:7s} {r.score if r.kind == "strict" else "--"} {SIDES[r.side]} {r.comparison:27s}'
        if not r.tested:
            print(f'{head} n={r.n_a:8d} / {r.n_b:8d}  too few trades in one of the periods')
            continue
        print(f'{head} n={r.n_a:8d} / {r.n_b:8d}  excess {r.ex_a:+.4f} / {r.ex_b:+.4f}  diff={r.diff:+.4f} (t={r.t:+.2f}, p_adj={r.p_adj:.3f})  '
              f'2021-23 {r.d_early:+.4f}  2024-25 {r.d_late:+.4f}' + ('  HELPS' if r.helps else ''))
    for kind, lab in (('strict', 'stricter than the reference'), ('recent', 'recent score instead of the full history')):
        x = res[res.kind == kind]
        print(f'  -> {lab}: helps in {int(x.helps.sum())} of {int(x.tested.sum())} tested; difference > 0 in {int((x[x.tested]["diff"] > 0).sum())}, '
              f'> 0 in both periods in {int(((x.d_early > 0) & (x.d_late > 0) & x.tested).sum())}; median difference {x[x.tested]["diff"].median():+.4f}')


# ---------------------------------------------------------------- code checks
def selftest():
    """Synthetic numbers only: scores, picks and realised series against the round-15 code and plain loops; no use of data after the cut."""
    rng = np.random.default_rng(7)
    C, D, K = 9, 1100, 7
    prob = np.array([0.004, 0.03, 0.15, 0.15, 0.3, 0.06, 0.5])
    N = ((rng.random((C, D, K)) < prob[None, None, :]) * rng.integers(1, 4, (C, D, K))).astype(np.uint16)
    E = rng.normal(0, 1, (C, D, K)) * (N > 0)
    start = rng.integers(0, 420, C)
    for c in range(C):
        E[c, :start[c]], N[c, :start[c]] = 0, 0
    months = pd.period_range('2021-03', '2022-11', freq='M')
    t_ex, cut = scores_win(E, N, start, months, None)
    t15, cut15 = F.scores(E, N, start, months)
    fin = np.isfinite(t15)
    assert np.array_equal(cut, cut15) and np.array_equal(fin, np.isfinite(t_ex)) and np.allclose(t_ex[fin], t15[fin], rtol=1e-10, atol=1e-12)
    t_tr, _ = scores_win(E, N, start, months, 365)
    for _ in range(400):
        c, j, k = int(rng.integers(C)), int(rng.integers(len(months))), int(rng.integers(K))
        lo = max(int(start[c]), int(cut[j]) - 365)
        x = E[c, lo:cut[j], k]
        ref = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if (N[c, lo:cut[j], k] > 0).sum() >= F.MIN_DAYS else -np.inf
        assert (np.isinf(ref) and np.isinf(t_tr[c, j, k])) or abs(ref - t_tr[c, j, k]) < 1e-8, (c, j, k, ref, t_tr[c, j, k])
    both = np.isfinite(t_tr) & np.isfinite(t_ex)
    assert both.any() and np.isinf(t_tr).any() and not np.allclose(t_tr[both], t_ex[both])
    j = 9
    E2, N2 = E.copy(), N.copy()
    E2[:, cut[j]:], N2[:, cut[j]:] = rng.normal(0, 5, E2[:, cut[j]:].shape), 1
    for win, t0 in ((None, t_ex), (365, t_tr)):
        t2, _ = scores_win(E2, N2, start, months, win)
        assert np.array_equal(t0[:, :j + 1], t2[:, :j + 1]) and not np.array_equal(t0[:, j + 1:], t2[:, j + 1:])
    for t in (t_ex, t_tr):
        rk = rank_of(t)
        sel, by_rank, by_score = selections(t)
        assert np.array_equal(sel['TOP5'], F.pick_coins(t)) and np.array_equal(sel['F10'], F.pick_pairs(t, list(range(C))))
        for jj in range(len(months)):
            for k in range(K):
                v = t[:, jj, k]
                order = sorted(range(C), key=lambda c: -v[c])
                assert [int(rk[c, jj, k]) for c in order] == list(range(C))
                for name, top in RANKS.items():
                    assert set(np.where(sel[name][:, jj, k])[0].tolist()) == {c for c in order[:top] if v[c] > 0}
            v = t[:, jj, :].ravel()
            elig = [i for i in range(len(v)) if np.isfinite(v[i])]
            for name, f in FRACS.items():
                ref = {i for i in sorted(elig, key=lambda i: -v[i])[:max(1, int(round(f * len(elig))))] if v[i] > 0} if elig else set()
                assert set(np.where(sel[name][:, jj, :].ravel())[0].tolist()) == ref
        for name, cu in CUTS.items():
            assert np.array_equal(sel[name], t >= cu)
        for bs in (by_rank, by_score):
            assert np.array_equal(sum(b.astype(int) for b in bs.values()), np.ones(t.shape, int))
        assert np.array_equal(by_rank['rank 1'], sel['TOP1']) and np.array_equal(by_rank['rank 1'] | by_rank['rank 2'], sel['TOP2'])
    names = [('x', 'L', 'A'), ('x', 'S', 'A'), ('y', 'L', 'A'), ('y', 'S', 'A'), ('z', 'L', 'A'), ('z', 'S', 'A'), ('u', 'L', 'A')]
    cols = side_cols(names)
    assert cols['L'] == [0, 2, 4, 6] and cols['S'] == [1, 3, 5] and cols['LS'] == list(range(7))
    sel = selections(t_tr)[0]['TOP2']
    (se,) = F.realise(sel, months, [E], True)
    for jj in (0, 7, len(months) - 1):
        d0, d1 = (months[jj].start_time - T.START).days, (months[jj].end_time.normalize() - T.START).days + 1
        assert cut[jj] <= d0 - 28
        ref = sum(E[c, d0:d1, k] for c in range(C) for k in cols['L'] if sel[c, jj, k])
        assert np.allclose(se[d0:d1][:, cols['L']].sum(1), ref)
    oos = np.arange(D) >= (months[0].start_time - T.START).days
    ka, kb, kt = ('a', 'ex', 'x', 'L'), ('b', 'ex', 'x', 'L'), ('tiny', 'ex', 'x', 'L')
    P = {ka: (None, rng.normal(0.05, 1, D) * oos, 3.0 * oos), kb: (None, rng.normal(0.0, 1, D) * oos, 3.0 * oos), kt: (None, np.zeros(D), np.zeros(D))}
    res, crit = differences(P, [('a - b', 'strict', ka, kb), ('a - a', 'strict', ka, ka), ('tiny - b', 'strict', kt, kb)], oos, 700, rng)
    ea, eb = P[ka][1][oos].sum() / P[ka][2][oos].sum(), P[kb][1][oos].sum() / P[kb][2][oos].sum()
    assert abs(res['diff'][0] - (ea - eb)) < 1e-12 and res['diff'][1] == 0 and list(res.tested) == [True, False, False] and not res.helps[1:].any()
    assert np.isfinite(crit) and np.isfinite(res.t[0]) and np.isnan(res.t[1]) and np.isnan(res.t[2]) and 0 <= res.p_adj[0] <= 1
    assert len(F.RULES) == 81 and len(F.PS) == 36 and len(TESTED) == 6
    print('selftest ok (synthetic numbers): the score from the first day equals the round-15 score; the 365-day score equals a plain recomputation on 400 '
          'random cells; no score changes when everything from its cut-off on is replaced; ranks, top-k, top-fraction and threshold picks equal plain loops '
          '(TOP5 and F10 equal the round-15 picks); the buckets partition the pairs; realised series equal plain sums', flush=True)


def main():
    assert MODE in X.EXITS, 'usage: prereg_ta_strictpick.py 1h|4h [check|dry]'
    F.selftest()
    selftest()
    if CHECK:
        return
    rng = np.random.default_rng(SEED + (0 if MODE == '1h' else 1))
    coins, SYS, S, E, N, start = F.build(MODE)
    G = F.membership(SYS)
    n_days = (T.END - T.START).days
    dates = T.START + pd.to_timedelta(np.arange(n_days), unit='D')
    ann = T.btc_ann30().shift(1).reindex(dates)
    tot = {'S': S.sum(0), 'SE': E.sum(0), 'N': N.sum(0).astype(float)}
    first = int(np.argmax(tot['N'].sum(1) > 0))
    valid = (np.arange(n_days) >= first) & ann.notna().values
    off = (ann <= T.GATE).values
    split_day = (T.SPLIT - T.START).days
    oos = valid & (np.arange(n_days) >= (T.OOS_START - T.START).days)
    col = {s: k for k, s in enumerate(SYS)}
    cols = side_cols(SYS)
    ALL = {side: tuple(tot[key][:, ks].sum(1) for key in ('S', 'SE', 'N')) for side, ks in cols.items()}
    print(f'\n[{MODE}] coins={len(coins)}  systems={len(SYS)}  trades={int(tot["N"].sum()):,}  walk-forward days={int(oos.sum())}  off days among them='
          f'{int((oos & off).sum())}  alpha={T.ALPHA}  min trades={T.MIN_TRADES}')
    if DRY:
        print(f'########## DRY RUN: {len(coins)} coins, every signal replaced by random bars (seed {F.DRY_SEED}) - every number below is meaningless ##########')
    print('pipeline check 1 (the totals over all coins must reproduce rounds 8 / 12):')
    for r, side, n0, r0 in ([] if DRY else F.REF[MODE]):
        k = col[(r, side, 'A')]
        n1, r1 = int(tot['N'][valid, k].sum()), tot['S'][valid, k].sum() / tot['N'][valid, k].sum()
        print(f'  {r}|{side}|A  n={n1} raw={r1:+.4f}   earlier: n={n0} raw={r0:+.4f}   {"ok" if n1 == n0 and abs(r1 - r0) < 6e-5 else "MISMATCH"}')
        assert n1 == n0 and abs(r1 - r0) < 6e-5, 'baseline not reproduced'

    months = pd.period_range(T.OOS_START, T.END - pd.Timedelta(days=1), freq='M')
    P, single, buckets, held = portfolios(coins, SYS, S, E, N, G, start, months)
    print('pipeline check 2 (the round-15 picks with the round-15 score must reproduce round 15):')
    for (pick, lvl, side), (n0, e0) in ([] if DRY else REF15[MODE].items()):
        s, e, n = P[(pick, 'ex', lvl, side)]
        n1, e1 = int(n[oos].sum()), per_trade(e, n, oos)
        print(f'  {pick} {lvl} {side}  n={n1} excess={e1:+.6f}   round 15: n={n0} excess={e0:+.6f}   {"ok" if n1 == n0 and abs(e1 - e0) < 2e-6 else "MISMATCH"}')
        assert n1 == n0 and abs(e1 - e0) < 2e-6, 'round 15 not reproduced'

    tab = pooled_table(P, held, ALL, oos, split_day)
    tab.to_csv(os.path.join(T.ROOT, 'scripts', f'ta_strictpick_PK_{MODE}_portfolios.csv'), index=False)
    hyp = ('PK1', 'PK3') if MODE == '1h' else ('PK2', 'PK4')
    names = [(pick, w, lvl, side) for pick in TESTED for w in WINDOWS for lvl in LEVELS for side in SIDES]
    M = {key: np.column_stack([P[k][i] for k in names]) for i, key in enumerate(('S', 'SE', 'N'))}
    M['E'] = M['SE']
    p1 = rc(f'{hyp[0]} pooled portfolios {MODE}', 'pooled', M, names, FAM_POOLED, oos, off, split_day, rng, MODE,
            lambda x: f'{x.split("|")[0]} {x.split("|")[2]}')
    names, parts = [], [[], [], []]
    for pick in RANKS:
        for w in WINDOWS:
            for lvl, base in (('systems', SYS), ('pools', F.PS)):
                names += [(r, side, e, pick, w) for r, side, e in base]
                for i in range(3):
                    parts[i].append(single[(pick, w, lvl)][i])
    M = {key: np.hstack(parts[i]) for i, key in enumerate(('S', 'SE', 'N'))}
    M['E'] = M['SE']
    p2 = rc(f'{hyp[1]} single systems / pools on their best 1-2 coins {MODE}', 'single', M, names, F.FAM_ALL, oos, off, split_day, rng, MODE,
            lambda x: f'{x.split("|")[3]} {x.split("|")[4]} {"pools" if x.split("|")[0] in F.FAMS else "systems"}')

    bucket_table(buckets, ALL, oos, split_day).to_csv(os.path.join(T.ROOT, 'scripts', f'ta_strictpick_PK_{MODE}_buckets.csv'), index=False)
    pairs = []
    for lvl in LEVELS:
        for w in WINDOWS:
            for side in 'LS':
                pairs += [(f'{a} - {b}', 'strict', (a, w, lvl, side), (b, w, lvl, side)) for a, b in STRICT]
        for side in 'LS':
            pairs += [(f'{a} 365-day - full history', 'recent', (a, 'tr', lvl, side), (a, 'ex', lvl, side)) for a in REFS]
    res, crit = differences(P, pairs, oos, split_day, rng)
    difference_table(res, crit)
    res.to_csv(os.path.join(T.ROOT, 'scripts', f'ta_strictpick_PK_{MODE}_differences.csv'), index=False)
    best = tab[tab.pick.isin(TESTED) & (tab.n >= T.MIN_TRADES)].sort_values('raw', ascending=False).head(3)
    print(f'\nSUMMARY [{MODE}]: {hyp[0]} {"PASS" if p1 else "FAIL"}   {hyp[1]} {"PASS" if p2 else "FAIL"}   secondary D1: stricter helps in '
          f'{int(res[res.kind == "strict"].helps.sum())} of {int((res.tested & (res.kind == "strict")).sum())}, recent score helps in '
          f'{int(res[res.kind == "recent"].helps.sum())} of {int((res.tested & (res.kind == "recent")).sum())};  highest raw R per trade among the tested '
          'portfolios: ' + '   '.join(f'{r.pick}|{r.score}|{r.level}|{r.side} n={r.n} raw={r.raw:+.4f} ex={r.excess:+.4f}' for r in best.itertuples()))


if __name__ == '__main__':
    main()
