"""
PRE-REGISTERED TEST, round 40 SW (RESEARCH_FINDINGS.md "第四十輪"). DEV DATES ONLY (2020-01..2025-12).
The data-driven story model on DAILY bars with holds of 3, 5 and 7 days.
Usage: prereg_ta_swing.py selftest | counts | calib <n> | run

Why: rounds 33-39 (4H bars, 24 h holds): stories picked purely by the data beat random longs by about +0.04R,
the size of the cost, under every description and every way of executing. On 2026-12-07 the user lifted the
48-hour limit to 3-7 days. A longer hold makes the same 0.14 % a smaller part of the move; round 24 (daily
bars, fixed rules) had breakout longs held two days positive in all four cells (+0.05..+0.09R). Here the
data-driven method of round 34 is moved to daily bars. Pure price and volume.
Contamination: the method follows rounds 33-39; I know which years favoured longs. No daily model has been
run before. A pass only qualifies for a separately registered 2026 test.

Daily bars (UTC days, frozen round-24 builder), both pools (50 DEV coins, 54 new coins), rows before 2026.
The story of day t (days up to t only). sd = standard deviation of the 60 daily log returns ending 28 days
before t, vb = mean volume of the 60 days ending 28 days before t. Steps:
  step 0 = the 20 days t-27..t-8, step 1 = the 5 days t-7..t-3, step 2 = the 2 days t-2..t-1, step 3 = day t.
  m0..m3 = log return of the step / (sd x sqrt(days));  v0..v3 = mean volume of the step / vb       (the coin)
  b0..b3 = the same moves for BTC;  bv3 = BTC's volume of day t / its vb                              (BTC)
Outcome: R of a long / short entered at the close of day t, stop 3 ATR(14 d), exit at the close H days later,
H = 3, 5, 7; cost 0.14 %, funding paid, 1R = 3 ATR (frozen kernel), computed at every day.
Walk-forward, test years 2022-25: for each H and side a gradient-boosted model (depth 3, 200 trees, rate 0.05,
leaves >= 200 rows, l2 1, fixed seed) fitted on the 50 DEV coins' days that close at least 8 days before the
test year. In the test year a day is traded when the prediction is > 0 and above the 95th percentile of that
model's training predictions; both pools; one trade per series per coin at a time.
Series: long / short x H 3, 5, 7 = 6. Reference: every day, same side and H.
H_SW: round-8 reality check on the 104-coin daily raw R sum of 2022-25 (booked on the entry day, >= 300 trades
in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2022-23 and 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): realised R by fifths of the prediction, mean features of the picks, per-year R.
Calibration (calib <n>): the real picks of each test year moved in time by one random offset (10-90 % of the
year, circular, the same for every coin and series) - keeps the clustering of the picks and the overlap of
multi-day holds, removes any link to what followed. At most 5 % of such runs may pass.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
NCAL = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sys.argv = sys.argv[:1]

import prereg_ta_daily as DB  # noqa: E402  (frozen round 24: frame, NEW, universe)
import prereg_short_both as SH  # noqa: E402  (frozen round 22: rc)

T = DB.T
STEPS = [(8, 20), (3, 5), (1, 2), (0, 1)]                # (days between the step's end and t, length)
LAG, SDN, VBN = 28, 60, 60
FEATS = ['m0', 'm1', 'm2', 'm3', 'v0', 'v1', 'v2', 'v3', 'b0', 'b1', 'b2', 'b3', 'bv3']
HOLDS, SLM = (3, 5, 7), 3.0
YEARS = (2022, 2023, 2024, 2025)
GAP_DAYS, QSEL = 8, 0.95
ALPHA, SEED, MIN_TR, WARM = 0.05, 20261227, 300, 100
ND = (T.END - T.START).days
SERIES = [(s, h) for s in ('L', 'S') for h in HOLDS]
NT = len(SERIES)
D0 = {y: (pd.Timestamp(y, 1, 1) - T.START).days for y in YEARS + (2026,)}


def moves(close, vol):
    c, v = pd.Series(np.asarray(close, float)), pd.Series(np.asarray(vol, float))
    lc = np.log(c)
    sd = lc.diff().rolling(SDN).std().shift(LAG)
    vb = v.rolling(VBN).mean().shift(LAG)
    m = [(lc.shift(e) - lc.shift(e + k)) / (sd * np.sqrt(k)) for e, k in STEPS]
    w = [v.rolling(k).mean().shift(e) / vb for e, k in STEPS]
    out = np.column_stack([x.values for x in m + w])
    out[~np.isfinite(out)] = np.nan
    out[:WARM] = np.nan
    return out


def every_bar(a, atr, fcum, side, hold):
    n = len(a['close'])
    r = np.full(n, np.nan)
    for j in range(hold + 1):
        sig = np.ascontiguousarray(np.arange(n) % (hold + 1) == j)
        idx, out = T.run_system(sig, side, a['open'], a['high'], a['low'], a['close'], atr, fcum, SLM, 0.0, hold, T.COST, WARM)
        r[idx] = out
    return r


def load():
    dfb, ab, _, _, ctb = DB.frame('BTC', False)
    bt = pd.DataFrame(moves(ab['close'], dfb['volume'].values)[:, [0, 1, 2, 3, 7]], index=ctb, columns=FEATS[8:])
    coins, frames = [], []
    for ci, (b, pool) in enumerate([(b, '50') for b in DB.universe()] + [(b, '54') for b in DB.NEW]):
        df, a, atr, fcum, close_t = DB.frame(b, pool == '54')
        F = np.column_stack([moves(a['close'], df['volume'].values), bt.reindex(close_t).values])
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        coins.append((b, pool, a, atr, fcum, day))
        d = pd.DataFrame(F, columns=FEATS)
        d['ci'], d['pool'], d['t'], d['day'] = ci, pool, np.arange(len(d)), day
        for s, side in (('L', 1), ('S', -1)):
            for h in HOLDS:
                d[f'r{s}{h}'] = every_bar(a, atr, fcum, side, h)
        frames.append(d[np.isfinite(F).all(1) & (day < ND)])
    return pd.concat(frames, ignore_index=True), coins


def fit_predict(D):
    """(rows, 6) out-of-sample predictions minus the selection bar; NaN outside the test years."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    P = np.full((len(D), NT), np.nan)
    Xall, day, dev = D[FEATS].values, D.day.values, (D.pool == '50').values
    for y in YEARS:
        te = (day >= D0[y]) & (day < D0[y + 1])
        for k, (s, h) in enumerate(SERIES):
            col = D[f'r{s}{h}'].values
            tr = dev & (day < D0[y] - GAP_DAYS) & np.isfinite(col)
            mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
            mdl.fit(Xall[tr], col[tr])
            P[te, k] = mdl.predict(Xall[te]) - max(0.0, np.quantile(mdl.predict(Xall[tr]), QSEL))
    return P


def shifted(D, x, frac):
    """Boolean picks x (rows, k) moved forward in time by frac of each test year (circular, same for all coins)."""
    day, ci = D.day.values, D.ci.values
    key = pd.Series(np.arange(len(D)), index=pd.MultiIndex.from_arrays([ci, day]))
    out = np.zeros_like(x)
    for y in YEARS:
        n = D0[y + 1] - D0[y]
        m = (day >= D0[y]) & (day < D0[y + 1])
        new = D0[y] + (day[m] - D0[y] + int(frac * n)) % n
        rows = key.reindex(pd.MultiIndex.from_arrays([ci[m], new])).values
        ok = np.isfinite(rows)
        out[rows[ok].astype(int)] = x[m][ok]
    return out


def trade(D, coins, picks):
    S = {p: np.zeros((ND, 2 * NT)) for p in ('50', '54')}
    N = {p: np.zeros((ND, 2 * NT)) for p in ('50', '54')}
    test = D.day.values >= D0[YEARS[0]]
    by, tt = D.groupby('ci').indices, D.t.values
    for ci, (b, pool, a, atr, fcum, day) in enumerate(coins):
        g = by.get(ci)
        if g is None:
            continue
        for k, (s, h) in enumerate(SERIES):
            for col, flag in ((k, picks[:, k]), (NT + k, test)):
                sig = np.zeros(len(day), bool)
                sig[tt[g][flag[g]]] = True
                idx, out = T.run_system(sig, 1 if s == 'L' else -1, a['open'], a['high'], a['low'], a['close'], atr, fcum, SLM, 0.0, h, T.COST, WARM)
                if len(idx):
                    S[pool][:, col] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                    N[pool][:, col] += np.bincount(day[idx], minlength=ND + 1)[:ND]
    return S, N


def report(S, N, tag, quiet=False):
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
    if quiet:
        return bool(passed.any()), int((p_adj < ALPHA).sum()), int(cpos.sum()), float(np.nanmax(t)) if ok.any() else np.nan, crit
    print(f'\n=== H_SW [{tag}]: {int(keep.sum())} test days (2022-25), {NT} series ({int(ok.sum())} with enough trades) ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t) if ok.any() else np.nan:.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    for k in range(2 * NT):
        s, h = SERIES[k % NT]
        tot, ntot = (S['50'] + S['54'])[:, k], (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[days.year == y].sum()/max(ntot[days.year == y].sum(), 1):+.3f}({int(ntot[days.year == y].sum())})' for y in YEARS)
        head = f'PICK {s} H{h} t={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else f'ALL  {s} H{h} reference           '
        print(f'   {head} n={int(ntot[keep].sum()):6d} (50:{int(N["50"][keep][:, k].sum())} 54:{int(N["54"][keep][:, k].sum())}) R/trade={tot[keep].sum()/max(ntot[keep].sum(), 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  excess ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, NT + k % NT])
              + f'  {yr}' + ('  PASS' if k < NT and passed[k] else ''))
    print(f"  -> H_SW [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def describe(D, P):
    te = np.isfinite(P[:, 0])
    late = D.day.values >= (T.SPLIT - T.START).days
    print('\n  realised R of every day by fifths of the out-of-sample prediction (50 early / 50 late / 54 early / 54 late):')
    for k, (s, h) in enumerate(SERIES):
        r = D[f'r{s}{h}'].values
        q = np.searchsorted(np.nanquantile(P[te, k], [0.2, 0.4, 0.6, 0.8]), P[:, k])
        print(f'   {s} H{h}: ' + ' | '.join(' '.join(f'{r[te & (D.pool.values == pool) & (late == lt) & np.isfinite(r) & (q == j)].mean():+.3f}' for j in range(5)) for pool in ('50', '54') for lt in (False, True)))
    print('  mean feature of the picks (all test days in brackets):')
    for k, (s, h) in enumerate(SERIES):
        x = P[:, k] > 0
        if x.any():
            print(f'   {s} H{h} n={int(x.sum())}: ' + '  '.join(f'{f} {D[f].values[x].mean():+.2f} ({D[f].values[te].mean():+.2f})' for f in FEATS))


def selftest():
    df, a, atr, fcum, close_t = DB.frame('ETH', False)
    c, v = a['close'], df['volume'].values
    full, t = moves(c, v), len(c) - 50
    assert np.allclose(moves(c[:t + 1], v[:t + 1]), full[:t + 1], equal_nan=True)                       # no look-ahead
    lc = np.log(c)
    sd = np.diff(lc)[t - LAG - SDN:t - LAG].std(ddof=1)
    vb = v[t - LAG - VBN + 1:t - LAG + 1].mean()
    want = [(lc[t - 8] - lc[t - 28]) / (sd * np.sqrt(20)), (lc[t - 3] - lc[t - 8]) / (sd * np.sqrt(5)), (lc[t - 1] - lc[t - 3]) / (sd * np.sqrt(2)), (lc[t] - lc[t - 1]) / sd,
            v[t - 27:t - 7].mean() / vb, v[t - 7:t - 2].mean() / vb, v[t - 2:t].mean() / vb, v[t] / vb]
    assert np.allclose(full[t], want, rtol=1e-9), (full[t], want)
    r = every_bar(a, atr, fcum, 1, 5)
    sig = np.zeros(len(c), bool)
    sig[700] = True
    idx, out = T.run_system(sig, 1, a['open'], a['high'], a['low'], a['close'], atr, fcum, SLM, 0.0, 5, T.COST, WARM)
    assert abs(out[0] - r[700]) < 1e-12
    D = pd.DataFrame({'ci': [0, 0, 0, 1], 'day': [D0[2022], D0[2022] + 1, D0[2023] - 1, D0[2022] + 4]})
    out = shifted(D, np.array([[True], [False], [True], [True]]), 1 / 365)
    assert list(out[:, 0]) == [True, True, False, False]                                               # row 0 -> row 1; the year's last day wraps to row 0; coin 1 has no row to land on
    assert D0[2022] == 731 and GAP_DAYS >= max(HOLDS) + 1 and int((close_t[0] - T.START) / pd.Timedelta(days=1)) >= 1
    print('SELFTEST OK: the 8 own numbers by hand and without look-ahead (ETH daily), every-day targets, the time shift, train/test gap')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = load()
        P = fit_predict(D)
        picks = np.nan_to_num(P, nan=-1.0) > 0
        if MODE == 'counts':                                   # counts only, no outcomes of the test years
            print(f'rows {len(D)}; training rows for 2022: {int(((D.pool == "50") & (D.day < D0[2022] - GAP_DAYS)).sum())}')
            for y in YEARS:
                m = (D.day.values >= D0[y]) & (D.day.values < D0[y + 1])
                print(f'  {y}: ' + '  '.join(f'{s}H{h} {int(picks[m, k].sum())} on {len(np.unique(D.day.values[m & picks[:, k]]))}d' for k, (s, h) in enumerate(SERIES)) + f'  (test rows {int(m.sum())})')
        elif MODE == 'calib':
            rng = np.random.default_rng(40000)
            res = []
            for i in range(NCAL):
                res.append(report(*trade(D, coins, shifted(D, picks, rng.uniform(0.1, 0.9))), '', quiet=True))
            print(f'CALIB: {sum(r[0] for r in res)} of {NCAL} pass; runs with an adjusted p < 0.05: {sum(r[1] > 0 for r in res)}; runs with a four-cell series: {sum(r[2] > 0 for r in res)}; max t range {min(r[3] for r in res):+.2f}..{max(r[3] for r in res):+.2f}; crit {min(r[4] for r in res):.2f}..{max(r[4] for r in res):.2f}')
        else:
            report(*trade(D, coins, picks), 'REAL')
            describe(D, P)
