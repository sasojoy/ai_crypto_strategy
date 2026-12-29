"""
PRE-REGISTERED TEST, round 36 BK (RESEARCH_FINDINGS.md "第三十六輪"). DEV DATES ONLY (2020-01..2025-12).
A passive bracket (limit entry, limit target) whose bars are picked by a model trained on the bracket's own
executed outcome. Usage: prereg_ta_bracket.py selftest | counts | dry <seed> | run

Why: rounds 33-35: stories picked purely by the data carry about +0.04R on the long side, the size of the
taker cost; a limit entry alone only saved its fee because the fills are adversely selected. Two things are
changed here. (1) Both the entry and the profit exit are maker orders: a winning trade costs 0.04 % instead
of 0.14 %. (2) The model no longer learns direction at the market; it learns the result of the order as it
would really be executed (fill rule, adverse selection and all), so it can pick the bars where resting orders
are paid. Still only price and volume, still chosen by the data on the past only.
Contamination: features and walk-forward layout are round 34's, whose 2022-25 results I have seen. A pass only
qualifies for a separately registered 2026 test.

4H bars, both pools, rows before 2026. Features: the 13 numbers of the frozen round-34 module.
The bracket placed at the close of bar t, side s (long shown; the short is the mirror), a = ATR(14, t):
  entry  limit at close - 0.5 a for the next 3 bars; filled in the first bar whose low is strictly below it,
         at min(limit, open). Not filled -> no trade.
  stop   entry - 2 a, from the fill bar on: low <= stop -> out at the stop (at the open if it gaps), taker.
  target entry + 1 a, limit, from the bar AFTER the fill bar: high strictly above it -> out at the target,
         maker. In a bar that reaches both, the stop counts.
  time   otherwise out at the close 6 bars after the fill bar, taker (at most 36 h from bar t).
  cost   0.02 % per maker side, 0.07 % per taker side; funding from the bar before the fill bar; 1R = 2 a.
Walk-forward, test years 2022-25: two gradient-boosted models (round 34's settings) fitted on the 50 DEV
coins' FILLED brackets of bars that close at least 2 days before the test year - one for the long bracket,
one for the short. In the test year a bracket is placed when its prediction is > 0 and above the 95th
percentile of that model's training predictions; both pools; while an order rests or a position is open the
coin places no new bracket on that side.
Series: LONG brackets, SHORT brackets. Reference: a bracket at every bar.
H_BK: round-8 reality check on the 104-coin daily raw R sum of 2022-25 (booked on the fill day, >= 300 trades
in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2022-23 and 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): fill rate, share of target / stop / time exits, realised R by fifths of the
prediction, per-year R.
Calibration (dry <seed>): the picks replaced by the same number of random bars of the same coin, side and year.
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.argv = sys.argv[:1]

import prereg_ta_storymodel as SM  # noqa: E402  (frozen round 34: load, FEATS, picks)

SH, T, X = SM.SH, SM.T, SM.X
KE, KT, KS, WAIT, HOLD = 0.5, 1.0, 2.0, 3, 6
MAKER, TAKER = 0.0002, T.COST / 2
ALPHA, SEED, MIN_TR, WARM, QSEL, GAP_DAYS = 0.05, 20261223, 300, SM.WARM, 0.95, 2
YEARS, D0, ND, FEATS = SM.YEARS, SM.D0, SM.ND, SM.FEATS
SERIES = ['LONG', 'SHORT', 'ALLBAR-L', 'ALLBAR-S']
NT = 2


@njit(cache=True)
def bracket(i, s, o, h, l, c, a, fcum):
    """(fill bar or -1, R, exit bar, exit kind 0 target / 1 stop / 2 time) of the bracket placed at bar i."""
    lim = c[i] - s * KE * a
    f = -1
    for j in range(i + 1, i + WAIT + 1):
        if (s > 0 and l[j] < lim) or (s < 0 and h[j] > lim):
            f = j
            break
    if f < 0:
        return -1, 0.0, i + WAIT, -1
    entry = min(lim, o[f]) if s > 0 else max(lim, o[f])
    sl, tp = entry - s * KS * a, entry + s * KT * a
    j_exit, px, kind, fee = f + HOLD, c[f + HOLD], 2, MAKER + TAKER
    paid = fcum[j_exit] - fcum[f - 1]
    for j in range(f, f + HOLD + 1):
        if (s > 0 and l[j] <= sl) or (s < 0 and h[j] >= sl):
            px = sl if j == f else (min(sl, o[j]) if s > 0 else max(sl, o[j]))
            j_exit, kind, paid = j, 1, fcum[j - 1] - fcum[f - 1]
            break
        if j > f and ((s > 0 and h[j] > tp) or (s < 0 and l[j] < tp)):
            px, j_exit, kind, fee, paid = tp, j, 0, 2 * MAKER, fcum[j - 1] - fcum[f - 1]
            break
    return f, (s * (px - entry) / entry - fee - s * paid) / (KS * a / entry), j_exit, kind


@njit(cache=True)
def every(s, o, h, l, c, atr, fcum, first):
    n = len(c)
    out = np.full(n, np.nan)
    for i in range(first, n - HOLD - WAIT):
        if atr[i] > 0.0:
            f, r, _, _ = bracket(i, s, o, h, l, c, atr[i], fcum)
            if f >= 0:
                out[i] = r
    return out


@njit(cache=True)
def run(sig, s, o, h, l, c, atr, fcum, first):
    n = len(c)
    idx, out, kinds = np.empty(n, np.int64), np.empty(n, np.float64), np.zeros(4, np.int64)   # kinds: target, stop, time, orders placed
    m, busy = 0, -1
    for i in range(first, n - HOLD - WAIT):
        if (not sig[i]) or i <= busy or not (atr[i] > 0.0):
            continue
        kinds[3] += 1
        f, r, busy, kind = bracket(i, s, o, h, l, c, atr[i], fcum)
        if f >= 0:
            idx[m], out[m], m = f, r, m + 1
            kinds[kind] += 1
    return idx[:m], out[:m], kinds


def load():
    D, coins = SM.load()
    by, tt = D.groupby('ci').indices, D.t.values
    yl, ys = np.full(len(D), np.nan), np.full(len(D), np.nan)
    for ci, (b, pool, a, atr, fcum, day) in enumerate(coins):
        g = by[ci]
        yl[g] = every(1, a['open'], a['high'], a['low'], a['close'], atr, fcum, WARM)[tt[g]]
        ys[g] = every(-1, a['open'], a['high'], a['low'], a['close'], atr, fcum, WARM)[tt[g]]
    D['yl'], D['ys'] = yl, ys
    return D, coins


def fit_predict(D):
    from sklearn.ensemble import HistGradientBoostingRegressor
    pl, ps = np.full(len(D), np.nan), np.full(len(D), np.nan)
    Xall, day, dev = D[FEATS].values, D.day.values, (D.pool == '50').values
    for y in YEARS:
        te = (day >= D0[y]) & (day < D0[y + 1])
        for col, out in (('yl', pl), ('ys', ps)):
            tr = dev & (day < D0[y] - GAP_DAYS) & D[col].notna().values
            mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=500, l2_regularization=1.0, random_state=0)
            mdl.fit(Xall[tr], D[col].values[tr])
            out[te] = mdl.predict(Xall[te]) - max(0.0, np.quantile(mdl.predict(Xall[tr]), QSEL))
    return pl, ps


def trade(D, coins, lo, sh):
    S = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    N = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    K = np.zeros((len(SERIES), 4), np.int64)
    test = D.day.values >= D0[YEARS[0]]
    by, tt = D.groupby('ci').indices, D.t.values
    for ci, (b, pool, a, atr, fcum, day) in enumerate(coins):
        g = by[ci]
        for col, (flag, side) in enumerate([(lo, 1), (sh, -1), (test, 1), (test, -1)]):
            sig = np.zeros(len(day), bool)
            sig[tt[g][flag[g]]] = True
            idx, out, kinds = run(sig, side, a['open'], a['high'], a['low'], a['close'], atr, fcum, WARM)
            K[col] += kinds
            if len(idx):
                S[pool][:, col] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                N[pool][:, col] += np.bincount(day[idx], minlength=ND + 1)[:ND]
    return S, N, K


def report(S, N, K, tag):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= D0[YEARS[0]]
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda p, m: S[p][m].sum(0) / np.maximum(N[p][m].sum(0), 1)  # noqa: E731
    cells = np.vstack([per('50', early), per('50', late), per('54', early), per('54', late)])
    D = (S['50'] + S['54'])[keep][:, :NT]
    ok = ((N['50'][keep].sum(0) >= MIN_TR) & (N['54'][keep].sum(0) >= MIN_TR))[:NT]
    SH.ALPHA = ALPHA
    t, p_adj, crit = SH.rc(D, ok, np.random.default_rng(SEED))
    cpos = (cells[:, :NT] > 0).all(0) & ok
    passed = (p_adj < ALPHA) & cpos
    print(f'\n=== H_BK [{tag}]: {int(keep.sum())} test days (2022-25), {NT} series ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t) if ok.any() else np.nan:.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    for k, nm in enumerate(SERIES):
        tot, ntot = (S['50'] + S['54'])[:, k], (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[days.year == y].sum()/max(ntot[days.year == y].sum(), 1):+.3f}' for y in YEARS)
        head = f't={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else 'reference           '
        fills = max(K[k, :3].sum(), 1)
        print(f'   {nm:9s} {head} n={int(ntot[keep].sum()):7d} (50:{int(N["50"][keep][:, k].sum())} 54:{int(N["54"][keep][:, k].sum())}) R/trade={tot[keep].sum()/max(ntot[keep].sum(), 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  excess ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, NT + k % 2])
              + f'  {yr}  fill {fills/max(K[k, 3], 1):.0%} target/stop/time {K[k, 0]/fills:.0%}/{K[k, 1]/fills:.0%}/{K[k, 2]/fills:.0%}' + ('  PASS' if k < NT and passed[k] else ''))
    print(f"  -> H_BK [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def describe(D, pl, ps):
    te = np.isfinite(pl)
    late = D.day.values >= (T.SPLIT - T.START).days
    print('\n  realised R of every filled bracket by fifths of the out-of-sample prediction:')
    for nm, p, r in (('LONG', pl, D.yl.values), ('SHORT', ps, D.ys.values)):
        q = np.searchsorted(np.nanquantile(p[te], [0.2, 0.4, 0.6, 0.8]), p)
        for pool in ('50', '54'):
            for lt in (False, True):
                m = te & (D.pool.values == pool) & (late == lt) & np.isfinite(r)
                print(f'   {nm:5s} {pool} {"2024-25" if lt else "2022-23"}: ' + ' '.join(f'{r[m & (q == j)].mean():+.3f}' for j in range(5)))
    print('  mean feature of the picks (all test bars in brackets):')
    for nm, x in (('LONG', pl > 0), ('SHORT', ps > 0)):
        if x.any():
            print(f'   {nm:5s} n={int(x.sum())}: ' + '  '.join(f'{f} {D[f].values[x].mean():+.2f} ({D[f].values[te].mean():+.2f})' for f in FEATS))


def selftest():
    n = 30
    def base():
        o = np.full(n, 100.0)
        return o, o + 0.5, o - 0.5, o.copy(), np.zeros(n)
    R = 4.0                                                    # 1R = 2 ATR, ATR 2
    o, h, l, c, fc = base()
    assert bracket(5, 1, o, h, l, c, 2.0, fc)[0] == -1         # limit 99.0 never traded through
    l[6] = 99.0
    assert bracket(5, 1, o, h, l, c, 2.0, fc)[0] == -1         # a touch is no fill
    l[6] = 98.9
    h[6] = 101.5                                               # target 101.0 reached in the fill bar: ignored
    f, r, je, kind = bracket(5, 1, o, h, l, c, 2.0, fc)
    assert f == 6 and kind == 2 and je == 12 and abs(r - ((100.0 - 99.0) / 99.0 - MAKER - TAKER) / (R / 99.0)) < 1e-12
    h[8] = 101.0
    assert bracket(5, 1, o, h, l, c, 2.0, fc)[3] == 2          # a touch of the target is no fill
    h[8] = 101.1
    f, r, je, kind = bracket(5, 1, o, h, l, c, 2.0, fc)
    assert kind == 0 and je == 8 and abs(r - (2.0 / 99.0 - 2 * MAKER) / (R / 99.0)) < 1e-12
    l[8] = 95.0                                                # same bar reaches the stop 95.0: the stop counts
    f, r, je, kind = bracket(5, 1, o, h, l, c, 2.0, fc)
    assert kind == 1 and abs(r - (-4.0 / 99.0 - MAKER - TAKER) / (R / 99.0)) < 1e-12
    l[8], h[8], l[6] = 99.5, 100.5, 94.0                        # stopped inside the fill bar
    assert bracket(5, 1, o, h, l, c, 2.0, fc)[2:] == (6, 1)
    o, h, l, c, fc = base()                                    # the mirror
    h[7], l[9] = 101.2, 98.8
    f, r, je, kind = bracket(5, -1, o, h, l, c, 2.0, fc)
    assert f == 7 and kind == 0 and je == 9 and abs(r - (2.0 / 101.0 - 2 * MAKER) / (R / 101.0)) < 1e-12
    fc2 = np.cumsum(np.full(n, 0.0001))
    r2 = bracket(5, -1, o, h, l, c, 2.0, fc2)[1]
    assert abs(r2 - r - 0.0002 / (R / 101.0)) < 1e-12          # a short receives the funding of bars 7 and 8
    sig = np.zeros(n, bool)
    sig[[5, 6, 8, 10]] = True
    idx, out, kinds = run(sig, -1, o, h, l, c, np.full(n, 2.0), fc, 0)
    assert list(idx) == [7] and kinds[3] == 2 and kinds[0] == 1   # bars 6 and 8 are busy; bar 10 places an order that never fills
    ev = every(-1, o, h, l, c, np.full(n, 2.0), fc, 0)
    assert abs(ev[5] - r) < 1e-12 and np.isnan(ev[10])
    assert GAP_DAYS * 6 >= WAIT + HOLD + 1 and abs(MAKER + TAKER - 0.0009) < 1e-12
    print('SELFTEST OK: fill and target need a trade through, target ignored in the fill bar, stop first, stop in the fill bar, mirror, funding, busy rule, every-bar targets')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = load()
        pl, ps = fit_predict(D)
        lo, sh = SM.picks(D, pl, ps, DRY_SEED if MODE == 'dry' else None)
        if MODE == 'counts':                                   # counts only, no outcomes of the test years
            print(f'rows {len(D)}; filled long {int(D.yl.notna().sum())}, short {int(D.ys.notna().sum())}')
            print('  picks: ' + '  '.join(f'{y}: L {int((lo & (D.day.values >= D0[y]) & (D.day.values < D0[y + 1])).sum())} S {int((sh & (D.day.values >= D0[y]) & (D.day.values < D0[y + 1])).sum())}' for y in YEARS))
        else:
            report(*trade(D, coins, lo, sh), f'dry{DRY_SEED}' if MODE == 'dry' else 'REAL')
            if MODE == 'run':
                describe(D, pl, ps)
