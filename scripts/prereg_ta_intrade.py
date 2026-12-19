"""
PRE-REGISTERED TEST, round 45 IT (RESEARCH_FINDINGS.md "第四十五輪"). DEV DATES ONLY (2020-01..2025-12).
Round 41's book H7 with an IN-TRADE model deciding every day whether to stay, against the fixed 7-day hold.
Usage: prereg_ta_intrade.py selftest | counts | calib <n> | run

Why: round 44 re-assessed open trades with the ENTRY model ("would a fresh trade from here pay?") and did not
beat the blind hold. That model never sees the trade itself. Here a separate model is trained on open trades:
it sees how the trade has gone since the entry and answers "is what is LEFT of this trade worth staying for?".
Contamination: book H7's results on 2020-26 and round 44's result are known (longs lost nothing when cut,
shorts lost most of their profit). The rule below (close when the predicted remainder is < 0) is the natural
one and was fixed before any outcome of this round was computed. 2026 is spent for this model family, so a
pass only qualifies the managed exit for paper tracking.

Entries: round 40's long-7d and short-7d picks, unchanged. Stop 3 daily ATR, last exit at the close of day 7.
State of a trade entered at the close of day i, seen at the close of day j = i + k (k = 1..6), 1R = 3 ATR(i):
  k     days held
  u     unrealised move in R at the close of day j (before cost)
  mfe   best move in R since the entry (highs for a long, lows for a short)
  mae   worst move in R since the entry (lows for a long, highs for a short); the trade is alive while > -1
  d     the last day's close-to-close move in R
  + round 40's 13 story numbers of day j (the coin's and BTC's moves and volume up to day j)
Target: remainder = R of the fixed trade (stop or day 7) - R if closed at the close of day j (same cost and
funding conventions, so the cost cancels): what staying adds.
In-trade model per side, walk-forward for test years 2022-25: the same gradient-boosted model as round 40,
fitted on the open-trade states (alive ones) of EVERY daily entry of the 50 pool whose entry day is at least
8 days before the test year. Every-day entries, not picks: there are no out-of-sample picks before 2022.
Managed book: at every close before day 7, if the predicted remainder is < 0 the trade is closed at that
close. No prediction = stay. A flat coin can be entered again by a later pick. Cost 0.14 % + funding.
H_IT (one hypothesis, alpha 0.05): daily series d = managed book's raw R sum - fixed book's raw R sum
(104 coins, booked on the entry day, 2022-25); round-8 reality check on d (one series).
Pass = p < 0.05 AND the managed book's total R is above the fixed book's in 2022-23 and 2024-25 in the 50 pool
AND in the 54 pool.
Secondary (no verdict): trades, R per trade, days held, R per day held, per year, long and short parts, share
of closes by day held.
Calibration (calib <n>): the close decisions of each test year shifted in time (round 40's shift): trades are
cut as often, at unrelated moments. At most 5 % of such runs may pass.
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
import prereg_ta_managed as DX  # noqa: E402  (frozen round 44: report)
import prereg_short_both as SH  # noqa: E402,F401

T = SW.T
HOLD, SLM, ND, D0, YEARS = 7, SW.SLM, SW.ND, SW.D0, SW.YEARS
SIDES = (('L', 1), ('S', -1))
KS = HOLD - 1
STATE = ['k', 'u', 'mfe', 'mae', 'd']


@njit(cache=True)
def managed(i, s, o, h, l, c, a, fcum, close, slm, hold, cost):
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
        if j < i + hold and close[i, j - i - 1]:
            px, j_exit, paid = c[j], j, fcum[j] - fcum[i]
            break
    return (s * (px - entry) / entry - cost - s * paid) / (risk / entry), j_exit


@njit(cache=True)
def run_managed(sig, s, o, h, l, c, atr, fcum, close, slm, hold, cost, first):
    n = len(c)
    idx, out, dur, m, busy = np.empty(n, np.int64), np.empty(n, np.float64), np.empty(n, np.int64), 0, -1
    for i in range(first, n - hold):
        if (not sig[i]) or i <= busy or not (atr[i] > 0.0):
            continue
        r, j = managed(i, s, o, h, l, c, atr[i], fcum, close, slm, hold, cost)
        idx[m], out[m], dur[m], m, busy = i, r, j - i, m + 1, j
    return idx[:m], out[:m], dur[:m]


def coin_states(a, atr, fcum, side, r7):
    """For every entry bar i and k = 1..6: state (n, 6, 5), remainder (n, 6), alive (n, 6). NaN where j is past the data."""
    c, h, l = a['close'], a['high'], a['low']
    n = len(c)
    risk = SLM * atr
    fav, adv = (h, l) if side > 0 else (l, h)
    st = np.full((n, KS, len(STATE)), np.nan)
    rem = np.full((n, KS), np.nan)
    mfe, mae = np.full(n, -np.inf), np.full(n, np.inf)
    sh = lambda x, k: np.r_[x[k:], np.full(k, np.nan)]  # noqa: E731  (x at bar i + k)
    for k in range(1, KS + 1):
        cj, cp = sh(c, k), sh(c, k - 1)
        mfe = np.fmax(mfe, side * (sh(fav, k) - c) / risk)
        mae = np.fmin(mae, side * (sh(adv, k) - c) / risk)
        ok = np.isfinite(cj) & (risk > 0)
        st[:, k - 1, 0] = k
        st[:, k - 1, 1] = side * (cj - c) / risk
        st[:, k - 1, 2] = mfe
        st[:, k - 1, 3] = mae
        st[:, k - 1, 4] = side * (cj - cp) / risk
        st[~ok, k - 1] = np.nan
        rem[:, k - 1] = r7 - (side * (cj - c) / c - T.COST - side * (sh(fcum, k) - fcum)) / (risk / c)
    return st, rem, st[:, :, 3] > -1.0


def table(D, coins, k_side):
    """Open-trade rows of one side: X (rows*6, 18), remainder, usable, and the D row of the entry (row-major: entry row, k)."""
    s, side = SIDES[k_side]
    X = np.full((len(D), KS, len(STATE) + len(SW.FEATS)), np.nan)
    rem = np.full((len(D), KS), np.nan)
    alive = np.zeros((len(D), KS), bool)
    by, tt, F, r7all = D.groupby('ci').indices, D.t.values, D[SW.FEATS].values, D[f'r{s}{HOLD}'].values
    for ci, (b, pool, a, atr, fcum, day) in enumerate(coins):
        g = by.get(ci)
        if g is None:
            continue
        n = len(day)
        story, r7 = np.full((n, len(SW.FEATS)), np.nan), np.full(n, np.nan)
        story[tt[g]], r7[tt[g]] = F[g], r7all[g]
        st, rm, al = coin_states(a, atr, fcum, side, r7)
        for k in range(1, KS + 1):
            j = tt[g] + k
            ok = j < n
            X[g[ok], k - 1, :len(STATE)] = st[tt[g][ok], k - 1]
            X[g[ok], k - 1, len(STATE):] = story[j[ok]]
        rem[g], alive[g] = rm[tt[g]], al[tt[g]]
    return X, rem, alive


def fit(D, coins):
    """pick (rows, 2) = round 40's 7-day picks; close (rows, 6, 2) = predicted remainder < 0 (False without a prediction)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    P = SW.fit_predict(D)
    pick = np.column_stack([np.nan_to_num(P[:, SW.SERIES.index((s, HOLD))], nan=-1.0) > 0 for s, _ in SIDES])
    close = np.zeros((len(D), KS, 2), bool)
    day, dev = D.day.values, (D.pool == '50').values
    for k_side in range(2):
        X, rem, alive = table(D, coins, k_side)
        full = np.isfinite(X).all(2)
        for y in YEARS:
            tr = (dev & (day < D0[y] - SW.GAP_DAYS))[:, None] & alive & full & np.isfinite(rem)
            te = ((day >= D0[y]) & (day < D0[y + 1]))[:, None] & full
            mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
            mdl.fit(X[tr], rem[tr])
            q = np.zeros(te.shape)
            q[te] = mdl.predict(X[te])
            close[:, :, k_side] |= te & (q < 0.0)
    return pick, close


def trade(D, coins, pick, close):
    """S, N, U per pool: (ND, 4) = fixed long, fixed short, managed long, managed short."""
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
            cl = np.zeros((len(day), KS), np.bool_)
            cl[tt[g]] = close[g, :, k]
            for col, cc in ((k, np.zeros((len(day), KS), np.bool_)), (2 + k, cl)):
                idx, out, dur = run_managed(sig, side, a['open'], a['high'], a['low'], a['close'], atr, fcum, cc, SLM, HOLD, T.COST, SW.WARM)
                if len(idx):
                    S[pool][:, col] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                    N[pool][:, col] += np.bincount(day[idx], minlength=ND + 1)[:ND]
                    U[pool][:, col] += np.bincount(day[idx], dur, minlength=ND + 1)[:ND]
    return S, N, U


def shifted(D, close, frac):
    out = np.zeros_like(close)
    for k in range(2):
        out[:, :, k] = SW.shifted(D, close[:, :, k], frac)
    return out


def selftest():
    o = np.array([10.0, 10.0, 10.5, 11.0, 11.0, 11.5, 12.0, 12.0, 12.5, 13.0])
    c = np.array([10.0, 10.4, 10.8, 11.0, 11.2, 11.6, 12.0, 12.2, 12.6, 13.0])
    h, l, f = c + 0.3, c - 0.3, np.arange(10) * 0.001
    z = np.zeros((10, KS), np.bool_)
    r0, j0 = T._trade(0, 1, o, h, l, c, 1.0, f, 3.0, 0.0, 7, T.COST)
    r1, j1 = managed(0, 1, o, h, l, c, 1.0, f, z, 3.0, 7, T.COST)
    assert j0 == j1 == 7 and abs(r0 - r1) < 1e-15                              # never closed = the frozen kernel
    z2 = z.copy()
    z2[0, 2] = True                                                            # entry 0, k = 3
    r2, j2 = managed(0, 1, o, h, l, c, 1.0, f, z2, 3.0, 7, T.COST)
    assert j2 == 3 and abs(r2 - ((11.0 - 10.0) / 10.0 - T.COST - 0.003) / 0.3) < 1e-12
    assert managed(1, 1, o, h, l, c, 1.0, f, z2, 3.0, 7, T.COST)[1] == 8       # the decision belongs to the entry, not to the day
    a = {'open': o, 'high': h, 'low': l, 'close': c}
    st, rem, al = coin_states(a, np.ones(10), f, 1, np.full(10, r0))
    assert np.allclose(st[0, 2], [3, 1.0 / 3, 1.3 / 3, 0.1 / 3, 0.2 / 3]) and al[0, 2] and abs(r0 - rem[0, 2] - r2) < 1e-12
    st, rem, al = coin_states(a, np.ones(10), f, -1, np.zeros(10))
    assert np.allclose(st[0, 2], [3, -1.0 / 3, -0.1 / 3, -1.3 / 3, -0.2 / 3]) and np.isnan(st[5, 5]).all() and np.isfinite(st[3, 5]).all()
    df, a, atr, fcum, close_t = SW.DB.frame('ETH', False)                       # on real data: closing at day j gives exactly r7 - remainder
    r7 = SW.every_bar(a, atr, fcum, -1, HOLD)
    st, rem, al = coin_states(a, atr, fcum, -1, r7)
    n = 0
    for i in range(700, 760):
        for k in range(1, KS + 1):
            if al[i, k - 1] and np.isfinite(r7[i]):
                zz = np.zeros((len(r7), KS), np.bool_)
                zz[i, k - 1] = True
                r, j = managed(i, -1, a['open'], a['high'], a['low'], a['close'], atr[i], fcum, zz, SLM, HOLD, T.COST)
                assert j == i + k and abs(r - (r7[i] - rem[i, k - 1])) < 1e-9
                n += 1
    assert n > 200 and SW.GAP_DAYS >= HOLD + 1
    print(f'SELFTEST OK: kernel = frozen kernel when never closed; close per entry and day held; state numbers by hand (long, short); remainder identity on {n} ETH states')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = SW.load()
        pick, close = fit(D, coins)
        if MODE == 'counts':
            te = D.day.values >= D0[YEARS[0]]
            for k, (s, _) in enumerate(SIDES):
                print(f'{s}: picks {int(pick[:, k].sum())}; share of states with a close decision by day held, all test entries: '
                      + ' '.join(f'{close[te, j, k].mean():.2f}' for j in range(KS)) + ';  picks: ' + ' '.join(f'{close[pick[:, k], j, k].mean():.2f}' for j in range(KS)))
            S, N, U = trade(D, coins, pick, close)
            for name, cc in (('fixed long', 0), ('fixed short', 1), ('managed long', 2), ('managed short', 3)):
                n, u = (N['50'] + N['54'])[:, cc].sum(), (U['50'] + U['54'])[:, cc].sum()
                print(f'  {name}: trades {int(n)}, average days held {u / n:.2f}')
        elif MODE == 'calib':
            rng = np.random.default_rng(45000)
            res = [DX.report(*trade(D, coins, pick, shifted(D, close, rng.uniform(0.1, 0.9))), quiet=True) for _ in range(NCAL)]
            print(f'CALIB: {sum(r[0] for r in res)} of {NCAL} pass; p < 0.05: {sum(r[2] < DX.ALPHA for r in res)}; better in four cells: {sum(r[3] for r in res)}; t range {min(r[1] for r in res):+.2f}..{max(r[1] for r in res):+.2f}')
        else:
            te = D.day.values >= D0[YEARS[0]]
            for k, (s, _) in enumerate(SIDES):
                print(f'{s}: share of picks with a close decision by day held: ' + ' '.join(f'{close[pick[:, k], j, k].mean():.2f}' for j in range(KS)))
            DX.report(*trade(D, coins, pick, close))
