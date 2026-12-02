"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第十七輪 TG", 2026-12-02).
Round 16 found that picking (coin, rule) pairs by their past timing score
works at 1H (excess R up to +0.08 per trade, t 4.6, nothing like it with
random signals) but raw R stays negative, because the higher the score, the
worse the coin-month benchmark (entering at every bar of the same coin, side,
exit and month). The benchmark is cost (about 0.05R at 1H, 0.024R at 4H) plus
the drift of the coin, and the drift is a question of direction. This round
adds a gate that decides WHETHER to trade a side at all: a long only when the
trend is up, a short only when it is down.

  python scripts/prereg_ta_trendgate.py 1h|4h [check|dry]

Everything up to the per-coin signals is the frozen round-15 / 16 code
(prereg_ta_fewcoins.build, prereg_ta_strictpick scores and picks): 50 coins,
DEV 2020-01 .. 2025-12 (2026 and the 54 new coins are NOT read), 81 rules x
long / short x exits A, B, C = 486 systems, entry at the close of the signal
bar, cost 0.14 %, R = net return / stop distance. Trading months 2021-03 ..
2025-12; every pick for a month uses trades up to the end of the month before
last only. The SCORES are computed exactly as in round 16, from the ungated
trades (that is where the timing information was found); the gate only
decides which of the picked signals are taken.

GATES (known at the close of the signal bar, pure price, calendar windows):
  C7      sign of the coin's own 7-day return
  C30     sign of the coin's own 30-day return
  B30     sign of BTC's 30-day return (latest BTC bar closed at or before)
  C30B30  C30 and B30 agree (otherwise no trade)
  long allowed when the gate is > 0, short when < 0.

WHAT IS TRADED (33 selections): ALL = every system on every coin (no pick),
and the round-16 picks TOP5, F10, TOP1, TOP2, T2, T3, F1, F3 with score ex /
tr at the levels systems / pools (32). The coin level is dropped (round 16:
picking whole coins adds nothing).

HYPOTHESES, Bonferroni alpha = 0.05 / 2, round-8 reality check run on the
daily RAW R series (all days and funding-gate OFF days, 5-day blocks, 5,000
draws, >= 100 trades): 33 selections x 4 gates x long / short / both = 396
series per bar size.
  TG1 (1H) / TG2 (4H): pass = adjusted p < alpha and raw R per trade > 0 in
  2021-23 and in 2024-25.
SECONDARY (registered; explains, does not gate):
  G1 the gate alone: raw R per trade of entering at EVERY bar where the gate
     is open (pooled over coins and exits), by side and period, next to the
     ungated every-bar benchmark. If a passer's raw R is no better than this,
     the edge is the trend, not the 81 rules.
  G2 for every series: raw R, excess R over the GATED every-bar benchmark
     (what the rules add inside the gate), and the raw R of the same selection
     without the gate.
Nothing is re-tuned; run once per bar size. A passer is not a strategy yet:
it gets one read of 2026 in a separately registered step.

CALIBRATION done before freezing (dry runs: all 50 coins, every signal
replaced by random bars at the same rate AND every gate shifted in time by a
random 25-75 % of its length, so neither carries information; 19 per bar
size): all 38 verdicts FAIL. Highest t over runs / critical t: TG1 1.68 /
4.09-4.25, TG2 2.46 / 4.29-4.45; smallest adjusted p 0.762. Series with raw
R > 0 in both periods: mean 1.3 (max 6) at 1H, 8.4 (max 18) at 4H of about
375; the best series' raw R per trade averages +0.028 / +0.070, so a
positive raw R alone means nothing. Raw R per trade a series needs to pass:
about 0.05 (median of the group medians). A shifted gate still improves the
every-bar benchmark a little (C30, both sides: 1H -0.053 -> -0.047, 4H
-0.023 -> -0.020), because it keeps how often a coin's gate is open over the
whole sample (a coin that fell for years is mostly closed for longs whatever
the shift) - that part of the shifted gate uses later data, so the null is
slightly generous, not strict.
"""
import contextlib
import io
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_strictpick as P  # noqa: E402  (frozen round 16; through round 15 it parses the command line: mode [check|dry])

F, T, X = P.F, P.T, P.X
MODE, CHECK, DRY = F.MODE, F.CHECK, F.DRY
T.ALPHA, T.MIN_TRADES = 0.05 / 2, 100
SEED = 20261205
GATES = ['C7', 'C30', 'B30', 'C30B30']
PICKS = ['TOP5', 'F10', 'TOP1', 'TOP2', 'T2', 'T3', 'F1', 'F3']
SELS = [('ALL', '-', '-')] + [(p, w, lvl) for lvl in ('systems', 'pools') for w in P.WINDOWS for p in PICKS]
SIDES = P.SIDES


# ---------------------------------------------------------------- gates
def momentum_sign(close_t, c, days):
    """Sign of the return from the last bar closed at or before t - days to the bar closed at t (0 when unknown)."""
    tv = close_t.values
    j = np.searchsorted(tv, (close_t - pd.Timedelta(days=days)).values, side='right') - 1
    out = np.zeros(len(c))
    ok = j >= 0
    out[ok] = np.sign(c[ok] / c[j[ok]] - 1.0)
    return np.nan_to_num(out)


def gate_arrays(close_t, c, btc_t, btc_s30, rng=None):
    """gate -> (long allowed, short allowed), bool arrays aligned with the coin's bars."""
    k = np.searchsorted(btc_t.values, close_t.values, side='right') - 1
    b30 = np.where(k >= 0, btc_s30[np.maximum(k, 0)], 0.0)
    c7, c30 = momentum_sign(close_t, c, 7), momentum_sign(close_t, c, 30)
    g = {'C7': c7, 'C30': c30, 'B30': b30, 'C30B30': np.where(c30 == b30, c30, 0.0)}
    if rng is not None:                                   # dry run: the gate is moved in time and carries no information
        n = len(c)
        g = {name: np.roll(v, int(rng.integers(n // 4, 3 * n // 4))) for name, v in g.items()}
    out = {name: (np.ascontiguousarray(v > 0), np.ascontiguousarray(v < 0)) for name, v in g.items()}
    out['NONE'] = (np.ones(len(c), bool), np.ones(len(c), bool))
    return out


# ---------------------------------------------------------------- selections (round-16 code)
def all_selections(coins, SYS, S, E, N, start, months):
    """(pick, score, level) -> coins x months x systems bool; pools are expanded to their systems."""
    G = F.membership(SYS)
    pid = G.argmax(1)
    out = {('ALL', '-', '-'): np.ones((len(coins), len(months), len(SYS)), bool)}
    for lvl, (e, n) in (('systems', (E, N)), ('pools', (E @ G, N.astype(float) @ G))):
        for w, win in P.WINDOWS.items():
            t, _ = P.scores_win(e, n, start, months, win)
            sel = P.selections(t)[0]
            for pick in PICKS:
                out[(pick, w, lvl)] = sel[pick] if lvl == 'systems' else sel[pick][:, :, pid]
        print(f'  selections done: {lvl}', flush=True)
    return out


def coin_weights(sel_list, cols, K):
    """One coin: months x systems x (selections * 2) weights; column 2i (2i+1) = selection i, long (short) systems."""
    nm = sel_list[0].shape[0]
    W = np.zeros((nm, K, 2 * len(sel_list)))
    for i, s in enumerate(sel_list):
        for h, side in enumerate('LS'):
            W[:, cols[side], 2 * i + h] = s[:, cols[side]]
    return W


def realise_coin(W, months, arrs):
    """One coin: arrays (days x systems) -> days x (selections * 2) sums over the systems selected in each day's month."""
    out = [np.zeros((a.shape[0], W.shape[2])) for a in arrs]
    for j, m in enumerate(months):
        d0, d1 = (m.start_time - T.START).days, (m.end_time.normalize() - T.START).days + 1
        for o, a in zip(out, arrs):
            o[d0:d1] = a[d0:d1] @ W[j]
    return out


# ---------------------------------------------------------------- the gated build
def gated(coins, SYS, sels, months, n_days):
    """acc[(gate, selection, side)] = 4 x days (raw R, excess over the gated benchmark, excess over the ungated benchmark, trades);
    alone[(gate, side)] = every-bar benchmark under the gate: sums and counts by period."""
    exits = X.EXITS[MODE]
    sid = {s: k for k, s in enumerate(SYS)}
    cols = {side: [k for k, s in enumerate(SYS) if s[1] == side] for side in 'LS'}
    split_day, oos0 = (T.SPLIT - T.START).days, (T.OOS_START - T.START).days
    gates = ['NONE'] + GATES
    acc = {(g, s, side): np.zeros((4, n_days)) for g in gates for s in SELS for side in 'LS'}
    alone = {(g, side): np.zeros((2, 2)) for g in gates for side in 'LS'}
    btc = F.coin_signals('BTC', MODE, 0)
    btc_t = btc[2]
    btc_s30 = momentum_sign(btc_t, btc[0][3], 30)
    for ci, b in enumerate(coins):
        arr, sig, close_t = F.coin_signals(b, MODE, ci)
        rng = np.random.default_rng(5000 * (1 + F.DRY_SEED) + ci) if DRY else None
        gt = gate_arrays(close_t, arr[3], btc_t, btc_s30, rng)
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        month = ((close_t.year - T.START.year) * 12 + close_t.month - 1).values
        per = np.where(day < split_day, 0, 1)
        bar_in = (day >= oos0) & (day < n_days)
        Wc = coin_weights([sels[key][ci] for key in SELS], cols, len(SYS))
        bench = {}
        for side, s in (('L', 1), ('S', -1)):
            for ename, slm, tpm, hold in exits:
                bench[(side, ename)] = T.bench_all(s, *arr, slm, tpm, hold, T.COST, T.WARM)
        for g in gates:
            S, EG, E0, N = (np.zeros((n_days, len(SYS))) for _ in range(4))
            for side, s in (('L', 1), ('S', -1)):
                ok = gt[g][0 if side == 'L' else 1]
                for ename, slm, tpm, hold in exits:
                    be = bench[(side, ename)]
                    fin = np.isfinite(be)
                    b0 = np.bincount(month[fin], be[fin], minlength=73) / np.maximum(np.bincount(month[fin], minlength=73), 1)
                    fg = fin & ok
                    bg = np.bincount(month[fg], be[fg], minlength=73) / np.maximum(np.bincount(month[fg], minlength=73), 1)
                    m = fg & bar_in
                    alone[(g, side)] += np.stack([np.bincount(per[m], be[m], minlength=2), np.bincount(per[m], minlength=2)])
                    for r in F.RULES:
                        idx, out = T.run_system(np.ascontiguousarray(sig[(r, side)] & ok), s, *arr, slm, tpm, hold, T.COST, T.WARM)
                        if len(idx):
                            k, d = sid[(r, side, ename)], day[idx]
                            assert d.max() < n_days
                            S[:, k] = np.bincount(d, out, minlength=n_days)
                            EG[:, k] = np.bincount(d, out - bg[month[idx]], minlength=n_days)
                            E0[:, k] = np.bincount(d, out - b0[month[idx]], minlength=n_days)
                            N[:, k] = np.bincount(d, minlength=n_days)
            rs = realise_coin(Wc, months, [S, EG, E0, N])
            for i, key in enumerate(SELS):
                for h, side in enumerate('LS'):
                    acc[(g, key, side)] += np.stack([x[:, 2 * i + h] for x in rs])
        print(f'  {b}', flush=True)
    for g in gates:
        for key in SELS:
            acc[(g, key, 'LS')] = acc[(g, key, 'L')] + acc[(g, key, 'S')]
        alone[(g, 'LS')] = alone[(g, 'L')] + alone[(g, 'S')]
    return acc, alone


# ---------------------------------------------------------------- inference and tables
def rc(label, M, names, mask, off, split_day, rng, group):
    print(f'\n################ {label} ################')
    print('  (this round tests the daily RAW R series: "excess" in the lines below = raw minus the GATED every-bar benchmark, shown only; '
          'cells = raw R per trade in 2021-23 / 2024-25)')
    T.SYSTEMS, T.FAMILY, T.cells = names, {s[0]: s[0] for s in names}, F.two_cells
    buf = io.StringIO()
    with contextlib.redirect_stdout(F.Tee(sys.stdout, buf)):
        res = T.reality_check(M, mask, off, split_day, rng)
    crit = float(re.search(r'critical t for adjusted p < \S+: (\S+)', buf.getvalue()).group(1))
    res['group'] = res.system.apply(group)
    a = res[(res.slice == 'all') & res.t.notna()].copy()
    a['need'] = crit * (a.raw_R / a.t.where(a.t.abs() > 1e-9)).abs()
    print(f'  by group (all days, >= {T.MIN_TRADES} trades): series, raw R > 0, both periods > 0, median raw R / excess over the gated benchmark, '
          f'median trades, raw R per trade a series needed to reach the critical t {crit:.2f} (median / smallest), highest t')
    for g, x in a.groupby('group', sort=False):
        print(f'    {g:16s} {len(x):4d}  raw>0 {int((x.raw_R > 0).sum()):4d}  both>0 {int(x.cells_positive.sum()):4d}  median raw {x.raw_R.median():+.4f}  '
              f'excess {x.excess_R.median():+.4f}  trades {int(x.n.median()):8d}  needed {x.need.median():.3f} / {x.need.min():.3f}  max t {x.t.max():+.2f}')
    res.drop(columns='cells').assign(cell_early=res.cells.apply(lambda x: x[0]), cell_late=res.cells.apply(lambda x: x[1])).to_csv(
        os.path.join(T.ROOT, 'scripts', f'ta_trendgate_TG_{MODE}_tests.csv'), index=False)
    ok = bool(res['pass'].any())
    print(f'  -> {label}: {"PASS" if ok else "FAIL"}')
    return ok


def per_trade(x, n, m):
    return x[m].sum() / n[m].sum() if n[m].sum() else np.nan


def tables(acc, alone, oos, split_day):
    days = np.arange(len(oos))
    early, late = oos & (days < split_day), oos & (days >= split_day)
    print('\n=== SECONDARY G1: the gate alone = raw R per trade of entering at EVERY bar where the gate is open (all coins and exits pooled) ===')
    for side, lab in SIDES.items():
        line = []
        for g in ['NONE'] + GATES:
            s, n = alone[(g, side)]
            line.append(f'{g if g != "NONE" else "no gate"}: {s.sum() / n.sum():+.4f} ({s[0] / n[0]:+.4f} / {s[1] / n[1]:+.4f}, open {n.sum() / alone[("NONE", side)][1].sum() * 100:.0f}%)')
        print(f'  {lab}  ' + '   '.join(line))
    print('\n=== SECONDARY G2: every selection under every gate (raw R per trade; ex.g = raw minus the gated every-bar benchmark; '
          'no gate = the same selection without a gate) ===')
    rows = []
    for key in SELS:
        print(f'  {"|".join(key)}')
        for side, lab in SIDES.items():
            s0, _, e00, n0 = acc[('NONE', key, side)]
            parts = [f'no gate n={int(n0[oos].sum()):8d} raw={per_trade(s0, n0, oos):+.4f} ex={per_trade(e00, n0, oos):+.4f}']
            for g in GATES:
                s, eg, e0, n = acc[(g, key, side)]
                rows.append(dict(pick=key[0], score=key[1], level=key[2], gate=g, side=side, n=int(n[oos].sum()), raw=per_trade(s, n, oos),
                                 excess_gated=per_trade(eg, n, oos), excess_ungated=per_trade(e0, n, oos), raw_early=per_trade(s, n, early),
                                 raw_late=per_trade(s, n, late), raw_nogate=per_trade(s0, n0, oos), n_nogate=int(n0[oos].sum())))
                r = rows[-1]
                parts.append(f'{g} n={r["n"]:7d} raw={r["raw"]:+.4f} ({r["raw_early"]:+.4f}/{r["raw_late"]:+.4f}) ex.g={r["excess_gated"]:+.4f}')
            print(f'    {lab} ' + '  '.join(parts))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- code checks
def selftest():
    """Synthetic numbers only: the gates use no later price, the shifted gate keeps its share, per-coin realising equals round 15's realise."""
    rng = np.random.default_rng(11)
    n = 3000
    close_t = pd.DatetimeIndex(pd.Timestamp('2021-01-01') + pd.to_timedelta(np.arange(n) * 4, unit='h'))
    c = np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    btc_t = close_t[::2]
    btc_s30 = momentum_sign(btc_t, np.exp(np.cumsum(rng.normal(0, 0.01, len(btc_t)))), 30)
    g0 = gate_arrays(close_t, c, btc_t, btc_s30)
    for i0 in (400, 1500, 2600):
        c2 = c.copy()
        c2[i0 + 1:] *= np.exp(rng.normal(0, 0.2, n - i0 - 1))
        g2 = gate_arrays(close_t, c2, btc_t, btc_s30)
        for name in GATES:
            for side in (0, 1):
                assert np.array_equal(g0[name][side][:i0 + 1], g2[name][side][:i0 + 1]), (name, i0)
    for i in (500, 1700, 2900):                                       # plain recomputation of the 30-day sign
        j = max(k for k in range(i + 1) if close_t[k] <= close_t[i] - pd.Timedelta(days=30))
        assert g0['C30'][0][i] == (c[i] > c[j]) and g0['C30'][1][i] == (c[i] < c[j])
        kb = max(k for k in range(len(btc_t)) if btc_t[k] <= close_t[i])
        assert g0['B30'][0][i] == (btc_s30[kb] > 0)
        both = g0['C30'][0][i] and g0['B30'][0][i]
        assert g0['C30B30'][0][i] == both
    assert not (g0['C7'][0] & g0['C7'][1]).any() and g0['NONE'][0].all()
    gs = gate_arrays(close_t, c, btc_t, btc_s30, np.random.default_rng(3))
    assert gs['C30'][0].sum() == g0['C30'][0].sum() and not np.array_equal(gs['C30'][0], g0['C30'][0])
    C, D, K = 4, 400, 6
    months = pd.period_range('2021-03', '2021-12', freq='M')
    n_days = D
    sel = rng.random((C, len(months), K)) < 0.4
    A = rng.normal(0, 1, (C, D, K))
    ref = F.realise(sel, months, [A], True)[0]
    cols = {'L': [0, 2, 4], 'S': [1, 3, 5]}
    sel2 = rng.random((C, len(months), K)) < 0.7
    ref2 = F.realise(sel2, months, [A], True)[0]
    got = sum(realise_coin(coin_weights([sel[c], sel2[c]], cols, K), months, [A[c]])[0] for c in range(C))
    for i, r in enumerate((ref, ref2)):
        for h, side in enumerate('LS'):
            assert np.allclose(got[:, 2 * i + h], r[:, cols[side]].sum(1))
    print('selftest ok (synthetic numbers): no gate changes when later prices change; the 30-day and BTC gates equal a plain recomputation; '
          'a shifted gate keeps its share of open bars; per-coin realising equals the round-15 realise', flush=True)


def main():
    assert MODE in X.EXITS, 'usage: prereg_ta_trendgate.py 1h|4h [check|dry]'
    F.selftest()
    P.selftest()
    selftest()
    if CHECK:
        return
    rng = np.random.default_rng(SEED + (0 if MODE == '1h' else 1))
    coins, SYS, S, E, N, start = F.build(MODE)
    n_days = (T.END - T.START).days
    dates = T.START + pd.to_timedelta(np.arange(n_days), unit='D')
    ann = T.btc_ann30().shift(1).reindex(dates)
    tot = {'S': S.sum(0), 'N': N.sum(0).astype(float)}
    first = int(np.argmax(tot['N'].sum(1) > 0))
    valid = (np.arange(n_days) >= first) & ann.notna().values
    off = (ann <= T.GATE).values
    split_day = (T.SPLIT - T.START).days
    oos = valid & (np.arange(n_days) >= (T.OOS_START - T.START).days)
    col = {s: k for k, s in enumerate(SYS)}
    print(f'\n[{MODE}] coins={len(coins)}  systems={len(SYS)}  ungated trades={int(tot["N"].sum()):,}  walk-forward days={int(oos.sum())}  '
          f'off days among them={int((oos & off).sum())}  alpha={T.ALPHA}  min trades={T.MIN_TRADES}')
    if DRY:
        print(f'########## DRY RUN: {len(coins)} coins, random signals and time-shifted gates (seed {F.DRY_SEED}) - every number below is meaningless ##########')
    print('pipeline check 1 (the totals over all coins must reproduce rounds 8 / 12):')
    for r, side, n0, r0 in ([] if DRY else F.REF[MODE]):
        k = col[(r, side, 'A')]
        n1, r1 = int(tot['N'][valid, k].sum()), tot['S'][valid, k].sum() / tot['N'][valid, k].sum()
        print(f'  {r}|{side}|A  n={n1} raw={r1:+.4f}   earlier: n={n0} raw={r0:+.4f}   {"ok" if n1 == n0 and abs(r1 - r0) < 6e-5 else "MISMATCH"}')
        assert n1 == n0 and abs(r1 - r0) < 6e-5, 'baseline not reproduced'
    months = pd.period_range(T.OOS_START, T.END - pd.Timedelta(days=1), freq='M')
    sels = all_selections(coins, SYS, S, E, N, start, months)
    del S, E, N, tot
    acc, alone = gated(coins, SYS, sels, months, n_days)
    print('pipeline check 2 (without a gate, the round-15 picks must reproduce round 15):')
    for (pick, lvl, side), (n0, e0) in ([] if DRY else P.REF15[MODE].items()):
        s, _, e, n = acc[('NONE', (pick, 'ex', lvl), side)]
        n1, e1 = int(n[oos].sum()), per_trade(e, n, oos)
        print(f'  {pick} {lvl} {side}  n={n1} excess={e1:+.6f}   round 15: n={n0} excess={e0:+.6f}   {"ok" if n1 == n0 and abs(e1 - e0) < 2e-6 else "MISMATCH"}')
        assert n1 == n0 and abs(e1 - e0) < 2e-6, 'round 15 not reproduced'

    tab = tables(acc, alone, oos, split_day)
    tab.to_csv(os.path.join(T.ROOT, 'scripts', f'ta_trendgate_TG_{MODE}_series.csv'), index=False)
    hyp = 'TG1' if MODE == '1h' else 'TG2'
    names = [(key[0], key[1], key[2], g, side) for key in SELS for g in GATES for side in SIDES]
    M = {'S': np.column_stack([acc[(g, (p, w, lvl), side)][0] for p, w, lvl, g, side in names]),
         'SE': np.column_stack([acc[(g, (p, w, lvl), side)][1] for p, w, lvl, g, side in names]),
         'N': np.column_stack([acc[(g, (p, w, lvl), side)][3] for p, w, lvl, g, side in names])}
    M['E'] = M['S']                                                   # the test is on the RAW series
    ok = rc(f'{hyp} gated portfolios {MODE}', M, names, oos, off, split_day, rng, lambda x: f'{x.split("|")[3]} {x.split("|")[0]}')
    best = tab[tab.n >= T.MIN_TRADES].sort_values('raw', ascending=False).head(3)
    both = tab[(tab.n >= T.MIN_TRADES) & (tab.raw_early > 0) & (tab.raw_late > 0)]
    print(f'\nSUMMARY [{MODE}]: {hyp} {"PASS" if ok else "FAIL"}   series with raw R > 0 in both periods: {len(both)} of {int((tab.n >= T.MIN_TRADES).sum())};  '
          'highest raw R per trade: ' + '   '.join(f'{r.pick}|{r.score}|{r.level}|{r.gate}|{r.side} n={r.n} raw={r.raw:+.4f} ex.g={r.excess_gated:+.4f}'
                                               for r in best.itertuples()))


if __name__ == '__main__':
    main()
