"""
PRE-REGISTERED TEST, round 44 DX (RESEARCH_FINDINGS.md "第四十四輪"). DEV DATES ONLY (2020-01..2025-12).
Round 41's book H7 with the position re-assessed every day by the same model, against the fixed 7-day hold.
Usage: prereg_ta_managed.py selftest | counts | calib <n> | run

Why: on 2026-12-08 the user pointed out that every model so far holds blindly - after the entry nothing that
happens is looked at until the stop or the last day. The multi-step analysis stopped at the entry.
Here the same model that chose the entry is asked again at every daily close while the trade is open.
Contamination: book H7's results on 2020-26 are known. This round does not ask whether the book earns; it asks
whether managing the exit earns MORE than holding blindly, on the same entries. 2026 is spent for this model
family, so a pass only qualifies the managed exit for paper tracking.

Entries: round 40's long-7d and short-7d picks, unchanged (walk-forward 2022-25, same models, same rule).
Fixed book: round 41's book H7 (stop 3 daily ATR, exit at the close 7 days later).
Managed book: same entries and stop; in addition, at every daily close before day 7 the model of the trade's
side gives its prediction for a fresh 7-day trade from that day's story; if it is < 0 (the model now expects
a loss) the trade is closed at that close. Days without a prediction keep the trade. Once a coin is flat it
can be entered again by a later pick (one trade per side per coin at a time, as before). Cost 0.14 % + funding.
H_DX (one hypothesis, alpha 0.05): daily series d = managed book's raw R sum - fixed book's raw R sum
(104 coins, booked on the entry day, 2022-25); round-8 reality check on d (one series).
Pass = p < 0.05 AND the managed book's total R is above the fixed book's in 2022-23 and 2024-25 in the 50 pool
AND in the 54 pool.
Secondary (no verdict): R per trade, trades, average days held, per year, long and short parts; a pass also
needs reading these - more total R from more trades at a lower R per trade is noted as such.
Calibration (calib <n>): the keep / close decisions of each test year shifted in time (round 40's shift),
so trades are cut as often but at unrelated moments. At most 5 % of such runs may pass.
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

import prereg_ta_swing as SW  # noqa: E402  (frozen round 40)
import prereg_short_both as SH  # noqa: E402  (rc)

T = SW.T
HOLD, SLM, ND, D0, YEARS = 7, SW.SLM, SW.ND, SW.D0, SW.YEARS
SIDES = (('L', 1), ('S', -1))
ALPHA, SEED = 0.05, 20270102


@njit(cache=True)
def managed(i, s, o, h, l, c, a, fcum, keep, slm, hold, cost):
    entry = c[i]
    risk = slm * a
    sl = entry - s * risk
    j_exit = i + hold
    px = c[j_exit]
    paid = fcum[j_exit] - fcum[i]
    for j in range(i + 1, i + hold + 1):
        if (s > 0 and l[j] <= sl) or (s < 0 and h[j] >= sl):
            px = min(sl, o[j]) if s > 0 else max(sl, o[j])
            j_exit, paid = j, fcum[j - 1] - fcum[i]
            break
        if j < i + hold and not keep[j]:
            px, j_exit, paid = c[j], j, fcum[j] - fcum[i]
            break
    return (s * (px - entry) / entry - cost - s * paid) / (risk / entry), j_exit


@njit(cache=True)
def run_managed(sig, s, o, h, l, c, atr, fcum, keep, slm, hold, cost, first):
    n = len(c)
    idx, out, dur, m, busy = np.empty(n, np.int64), np.empty(n, np.float64), np.empty(n, np.int64), 0, -1
    for i in range(first, n - hold):
        if (not sig[i]) or i <= busy or not (atr[i] > 0.0):
            continue
        r, j = managed(i, s, o, h, l, c, atr[i], fcum, keep, slm, hold, cost)
        idx[m], out[m], dur[m], m, busy = i, r, j - i, m + 1, j
    return idx[:m], out[:m], dur[:m]


def fit(D):
    """Per side: picks (pred above the selection bar) and keep (pred >= 0; True where there is no prediction)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    pick = np.zeros((len(D), 2), bool)
    keep = np.ones((len(D), 2), bool)
    X, day, dev = D[SW.FEATS].values, D.day.values, (D.pool == '50').values
    for y in YEARS:
        te = (day >= D0[y]) & (day < D0[y + 1])
        for k, (s, _) in enumerate(SIDES):
            col = D[f'r{s}{HOLD}'].values
            tr = dev & (day < D0[y] - SW.GAP_DAYS) & np.isfinite(col)
            mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
            mdl.fit(X[tr], col[tr])
            p = mdl.predict(X[te])
            pick[te, k] = p > max(0.0, np.quantile(mdl.predict(X[tr]), SW.QSEL))
            keep[te, k] = p >= 0.0
    return pick, keep


def trade(D, coins, pick, keep):
    """S, N, DUR per pool: (ND, 4) = fixed long, fixed short, managed long, managed short."""
    S = {p: np.zeros((ND, 4)) for p in ('50', '54')}
    N = {p: np.zeros((ND, 4)) for p in ('50', '54')}
    U = {p: np.zeros((ND, 4)) for p in ('50', '54')}
    by, tt = D.groupby('ci').indices, D.t.values
    for ci, (b, pool, a, atr, fcum, day) in enumerate(coins):
        g = by.get(ci)
        if g is None:
            continue
        for k, (_, side) in enumerate(SIDES):
            sig = np.zeros(len(day), np.bool_)
            sig[tt[g][pick[g, k]]] = True
            kp = np.ones(len(day), np.bool_)
            kp[tt[g]] = keep[g, k]
            for col, kk in ((k, np.ones(len(day), np.bool_)), (2 + k, kp)):
                idx, out, dur = run_managed(sig, side, a['open'], a['high'], a['low'], a['close'], atr, fcum, kk, SLM, HOLD, T.COST, SW.WARM)
                if len(idx):
                    S[pool][:, col] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                    N[pool][:, col] += np.bincount(day[idx], minlength=ND + 1)[:ND]
                    U[pool][:, col] += np.bincount(day[idx], dur, minlength=ND + 1)[:ND]
    return S, N, U


def report(S, N, U, quiet=False):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= D0[YEARS[0]]
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    fx = {p: S[p][:, 0] + S[p][:, 1] for p in S}
    mg = {p: S[p][:, 2] + S[p][:, 3] for p in S}
    d = ((mg['50'] + mg['54']) - (fx['50'] + fx['54']))[keep]
    cells = [(mg[p][m].sum(), fx[p][m].sum()) for p in ('50', '54') for m in (early, late)]
    SH.ALPHA = ALPHA
    t, p, crit = SH.rc(d[:, None], np.array([True]), np.random.default_rng(SEED))
    better = all(a > b for a, b in cells)
    passed = bool(p[0] < ALPHA and better)
    if quiet:
        return passed, float(t[0]), float(p[0]), better
    print(f'\n=== H_DX: managed minus fixed, {int(keep.sum())} days (2022-25) ===')
    print(f'  difference in total R: {d.sum():+.1f}   t={t[0]:+.2f} (critical {crit:.2f})  p={p[0]:.3f}')
    print('  total R managed / fixed by cell (50 early, 50 late, 54 early, 54 late): ' + '   '.join(f'{a:+.1f} / {b:+.1f}' for a, b in cells))
    tot = lambda X, c, m: (X['50'] + X['54'])[m][:, c].sum()  # noqa: E731
    for name, cols in (('FIXED   book', [0, 1]), ('MANAGED book', [2, 3]), ('fixed   long', [0]), ('managed long', [2]), ('fixed   short', [1]), ('managed short', [3])):
        n = sum(tot(N, c, keep) for c in cols)
        r = sum(tot(S, c, keep) for c in cols)
        u = sum(tot(U, c, keep) for c in cols)
        yr = '  '.join(f'{y}: {sum(tot(S, c, days.year == y) for c in cols):+.0f}R/{int(sum(tot(N, c, days.year == y) for c in cols))}' for y in YEARS)
        print(f'   {name}: n={int(n)} total {r:+.1f}R  R/trade={r / max(n, 1):+.3f}  days held {u / max(n, 1):.2f}  R per day held {r / max(u, 1):+.4f}   {yr}')
    print(f"  -> H_DX: {'PASS' if passed else 'FAIL'}")


def selftest():
    o = np.array([10.0, 10.0, 10.5, 11.0, 11.0, 11.5, 12.0, 12.0, 12.5, 13.0])
    c = np.array([10.0, 10.4, 10.8, 11.0, 11.2, 11.6, 12.0, 12.2, 12.6, 13.0])
    h, l, f = c + 0.3, c - 0.3, np.arange(10) * 0.001
    k = np.ones(10, np.bool_)
    r0, j0 = T._trade(0, 1, o, h, l, c, 1.0, f, 3.0, 0.0, 7, T.COST)
    r1, j1 = managed(0, 1, o, h, l, c, 1.0, f, k, 3.0, 7, T.COST)
    assert j0 == j1 == 7 and abs(r0 - r1) < 1e-15                              # never told to close = the frozen kernel
    k2 = k.copy()
    k2[3] = False
    r2, j2 = managed(0, 1, o, h, l, c, 1.0, f, k2, 3.0, 7, T.COST)
    assert j2 == 3 and abs(r2 - ((11.0 - 10.0) / 10.0 - T.COST - 0.003) / 0.3) < 1e-12   # closed at the close of day 3
    l2 = l.copy()
    l2[2] = 6.5
    r3, j3 = managed(0, 1, o, h, l2, c, 1.0, f, k2, 3.0, 7, T.COST)
    r4, _ = T._trade(0, 1, o, h, l2, c, 1.0, f, 3.0, 0.0, 7, T.COST)
    assert j3 == 2 and abs(r3 - r4) < 1e-15                                    # the stop comes first, as in the frozen kernel
    k3 = k.copy()
    k3[7] = False
    assert managed(0, 1, o, h, l, c, 1.0, f, k3, 3.0, 7, T.COST)[1] == 7       # the last day is the time exit anyway
    r5, j5 = managed(0, -1, o, h, l, c, 1.0, f, k2, 3.0, 7, T.COST)
    assert j5 == 3 and abs(r5 - (-(11.0 - 10.0) / 10.0 - T.COST + 0.003) / 0.3) < 1e-12
    idx, out, dur = run_managed(np.ones(30, np.bool_), 1, np.r_[o, o, o], np.r_[h, h, h], np.r_[l, l, l], np.r_[c, c, c], np.ones(30), np.zeros(30), np.r_[k2, k2, k2], 3.0, 7, T.COST, 0)
    assert list(idx[:3]) == [0, 4, 12] and list(dur[:3]) == [3, 7, 1]         # flat again after the close -> next pick
    print('SELFTEST OK: managed kernel = frozen kernel when never closed; close-on-signal at the close with funding; stop first; re-entry after the exit')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = SW.load()
        pick, keep = fit(D)
        if MODE == 'counts':
            te = D.day.values >= D0[YEARS[0]]
            print(f'test rows {int(te.sum())}; picks long {int(pick[:, 0].sum())} short {int(pick[:, 1].sum())}; share of test days with prediction >= 0: long {keep[te, 0].mean():.2f} short {keep[te, 1].mean():.2f}')
            S, N, U = trade(D, coins, pick, keep)
            for name, c in (('fixed long', 0), ('fixed short', 1), ('managed long', 2), ('managed short', 3)):
                n, u = (N['50'] + N['54'])[:, c].sum(), (U['50'] + U['54'])[:, c].sum()
                print(f'  {name}: trades {int(n)}, average days held {u / n:.2f}')
        elif MODE == 'calib':
            rng = np.random.default_rng(44000)
            res = [report(*trade(D, coins, pick, ~SW.shifted(D, ~keep, rng.uniform(0.1, 0.9))), quiet=True) for _ in range(NCAL)]
            print(f'CALIB: {sum(r[0] for r in res)} of {NCAL} pass; p < 0.05: {sum(r[2] < ALPHA for r in res)}; better in four cells: {sum(r[3] for r in res)}; t range {min(r[1] for r in res):+.2f}..{max(r[1] for r in res):+.2f}')
        else:
            report(*trade(D, coins, pick, keep))
