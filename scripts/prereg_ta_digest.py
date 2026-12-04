"""
PRE-REGISTERED TEST, round 31 DG (RESEARCH_FINDINGS.md "第三十一輪"). DEV DATES ONLY (2020-01..2025-12).
What the digestion after a shock says about the next 24 h: measured, learned on 2020-23, tested on unseen dates.
Usage: prereg_ta_digest.py selftest | counts | dry <seed> | run

Why: round 30 chained three textbook conditions that I picked (low held / 38.2 % / close beyond the range) and
still entered on a breakout close. The user's point is to ANALYSE how the move develops. Here nothing about
step 2 is assumed: every bar of the digestion is described by 12 numbers, a model learns on the 50 DEV coins in
2020-23 which descriptions were followed by a reversal or by a continuation, and it is tested on 2024-25 (dates
it never saw) and on the 54 new coins. Entries are inside the digestion, not on a breakout.
Contamination: the features were chosen knowing rounds 28-30 (e.g. that BTC moving along matters); the model
itself never sees 2024-25. A pass only qualifies for a separately registered 2026 test.

4H bars (frozen builders), both pools, rows before 2026.
STEP 1 shock at t0 (round 28's z): DROP = z crosses below -2, PUMP = z crosses above +2. Prices of a PUMP are
mirrored so that every shock reads as a drop. P0 = close 6 bars before t0, C0 = close(t0), move = P0 - C0,
L0 = lowest low of the 6 bars ending at t0.
STEP 2 candidates: every bar t = t0+2 .. t0+12 (until the next shock of either kind), described by
  absz      |z| of the shock                       since     bars since the shock
  retr      (close - C0) / move                    maxretr   (highest high since t0 - C0) / move
  newext    (lowest low since t0 - L0) / move      pos       place of the close inside the range since t0 (0..1)
  vol       mean volume since t0 / mean volume of the 6 shock bars
  tr        mean true range since t0 / mean true range of the 6 shock bars
  lastbar   (close - previous close) / ATR         trend     (P0 - EMA200 at that bar) / ATR, mirrored
  btc_same  BTC's z at t0, mirrored (negative = BTC made the same move)
  btc_after BTC's log return since t0 / BTC's volatility, mirrored (positive = BTC is reversing)
  kind      0 DROP, 1 PUMP
STEP 3 decision: two gradient-boosted models (depth 3, 200 trees, rate 0.05, leaves >= 200 rows, fixed seed)
predict the R of the reversal trade and of the continuation trade entered at the close of t (stop 3 ATR, exit
after 6 bars, cost 0.14 %, funding paid, 1R = 3 ATR; frozen kernel). Trained on the 50 DEV coins, candidates
that close before 2023-12-30. Trade REV if its prediction is > +0.05R and the larger of the two, CONT likewise
(with a bar of 0 the model picked 77 % of all candidates - seen as counts only, before any outcome).
Series: REV, CONT (each holds longs and shorts). Reference: every candidate traded as REV / as CONT.
H_DG: round-8 reality check on the daily raw R sum of 2024-25 (104 coins; >= 200 trades), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2024-25 in the 50 pool AND in the 54 pool AND in 2020-23 in
the 54 pool (coins the model never saw). The 50 pool in 2020-23 is in-sample: printed, not judged.
Secondary (no verdict): mean reversal R by fifths of each feature, training against test; excess over the
reference; per-year R.
Calibration (dry <seed>): the model's picks replaced by the same number of random candidates of the same coin
and kind - choosing bar and direction at random after a shock.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.argv = sys.argv[:1]

import prereg_ta_shock as SK  # noqa: E402  (frozen round 28: zscore; imports the frozen builders)

SH, T, X = SK.SH, SK.T, SK.X
K, LB, DMIN, WMAX, HOLD, SLM = 2, 6, 2, 12, 6, 3.0
FEATS = ['absz', 'since', 'retr', 'maxretr', 'newext', 'pos', 'vol', 'tr', 'lastbar', 'trend', 'btc_same', 'btc_after', 'kind']
ALPHA, SEED, MIN_TR, WARM, MARGIN = 0.05, 20261218, 200, SK.WARM, 0.05
TRAIN_END = T.SPLIT - pd.Timedelta(days=2)
ND = SH.ND
SERIES = ['REV', 'CONT', 'ALL-REV', 'ALL-CONT']
NT = 2


def every_bar(a, atr, fcum, side):
    n = len(a['close'])
    r = np.full(n, np.nan)
    for j in range(HOLD + 1):
        sig = np.ascontiguousarray(np.arange(n) % (HOLD + 1) == j)
        idx, out = T.run_system(sig, side, a['open'], a['high'], a['low'], a['close'], atr, fcum, SLM, 0.0, HOLD, T.COST, WARM)
        r[idx] = out
    return r


def candidates(close, high, low, vol, atr, zbtc, lbtc, sdbtc):
    """One row per candidate bar: [t, t0, kind] + the 12 features. Uses nothing after bar t."""
    c, h, l = np.asarray(close, float), np.asarray(high, float), np.asarray(low, float)
    n = len(c)
    cs = pd.Series(c)
    z = SK.zscore(cs).values
    zp = np.r_[np.nan, z[:-1]]
    ema = cs.ewm(span=200, adjust=False).mean().values
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    kind = np.where((z <= -K) & (zp > -K), 0, np.where((z >= K) & (zp < K), 1, -1))
    starts = np.where(kind >= 0)[0]
    rows = []
    for i, t0 in enumerate(starts):
        if t0 < max(LB, WARM):
            continue
        s = 1.0 if kind[t0] == 0 else -1.0
        H, L, C = (h, l, c) if s > 0 else (-l, -h, -c)
        p0, c0, l0 = C[t0 - LB], C[t0], L[t0 - LB + 1:t0 + 1].min()
        move = p0 - c0
        if not move > 0:
            continue
        v0, tr0 = vol[t0 - LB + 1:t0 + 1].mean(), tr[t0 - LB + 1:t0 + 1].mean()
        end = min(t0 + WMAX, n - 1, starts[i + 1] - 1 if i + 1 < len(starts) else n)
        for t in range(t0 + DMIN, end + 1):
            hi2, lo2 = H[t0 + 1:t + 1].max(), L[t0 + 1:t + 1].min()
            rows.append((t, t0, kind[t0], abs(z[t0]), t - t0, (C[t] - c0) / move, (hi2 - c0) / move, (lo2 - l0) / move,
                         (C[t] - lo2) / (hi2 - lo2) if hi2 > lo2 else 0.5,
                         vol[t0 + 1:t + 1].mean() / v0 if v0 > 0 else np.nan, tr[t0 + 1:t + 1].mean() / tr0 if tr0 > 0 else np.nan,
                         (C[t] - C[t - 1]) / atr[t] if atr[t] > 0 else np.nan,
                         s * (c[t0 - LB] - ema[t0 - LB]) / atr[t0 - LB] if atr[t0 - LB] > 0 else np.nan,
                         s * zbtc[t0], s * (lbtc[t] - lbtc[t0]) / sdbtc[t0], kind[t0]))
    return np.array(rows, float).reshape(-1, 3 + len(FEATS))


def btc_frame():
    df, _, _, _, close_t = X.coin_frame('BTC', '4h')
    lc = np.log(df['close'])
    return pd.DataFrame({'z': SK.zscore(df['close']).values, 'lc': lc.values, 'sd': lc.diff().rolling(180).std().values}, index=close_t)


def load():
    """All candidates of all coins with targets, plus per-coin arrays for the kernel."""
    bt = btc_frame()
    frames, coins = [], []
    todo = [(b, '50') for b in SH.universe()] + [(b, '54') for b in SH.NEW]
    for ci, (b, pool) in enumerate(todo):
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == '50' else SH.frame_new(b)
        bb = bt.reindex(close_t)
        R = candidates(a['close'], a['high'], a['low'], df['volume'].values.astype(float), atr, bb['z'].values, bb['lc'].values, bb['sd'].values)
        coins.append((b, pool, a, atr, fcum, close_t))
        if not len(R):
            continue
        t = R[:, 0].astype(int)
        rl, rs = every_bar(a, atr, fcum, 1), every_bar(a, atr, fcum, -1)
        d = pd.DataFrame(R[:, 3:], columns=FEATS)
        d['ci'], d['pool'], d['t'], d['time'] = ci, pool, t, close_t[t]
        drop = R[:, 2] == 0
        d['yrev'], d['ycont'] = np.where(drop, rl[t], rs[t]), np.where(drop, rs[t], rl[t])
        frames.append(d)
    return pd.concat(frames, ignore_index=True), coins


def fit_predict(D):
    from sklearn.ensemble import HistGradientBoostingRegressor
    tr = (D.pool == '50') & (D.time < TRAIN_END)
    pred = {}
    for y in ('yrev', 'ycont'):
        m = tr & D[y].notna()
        mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
        mdl.fit(D.loc[m, FEATS].values, D.loc[m, y].values)
        pred[y] = mdl.predict(D[FEATS].values)
    return pred['yrev'], pred['ycont'], tr


def picks(D, prev, pcont, dry_seed=None):
    rev, cont = (prev > MARGIN) & (prev >= pcont), (pcont > MARGIN) & (pcont > prev)
    if dry_seed is not None:
        rng = np.random.default_rng(31000 + dry_seed)
        out = []
        for x in (rev, cont):
            y = np.zeros(len(D), bool)
            for _, g in pd.DataFrame({'x': x, 'ci': D.ci.values, 'kind': D.kind.values}).groupby(['ci', 'kind']):
                k = int(g.x.sum())
                if k:
                    y[rng.choice(g.index.values, k, replace=False)] = True
            out.append(y)
        rev, cont = out
    return rev, cont


def trade(D, coins, rev, cont):
    S = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    N = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    allc = np.ones(len(D), bool)
    by = {ci: g for ci, g in D.groupby('ci').groups.items()}
    kind, tt = D.kind.values, D.t.values
    for ci, (b, pool, a, atr, fcum, close_t) in enumerate(coins):
        if ci not in by:
            continue
        g = np.asarray(by[ci])
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        for col, (flag, is_rev) in enumerate([(rev, True), (cont, False), (allc, True), (allc, False)]):
            for k in (0, 1):
                side = 1 if (k == 0) == is_rev else -1          # DROP: reversal = long; PUMP: reversal = short
                sig = np.zeros(len(day), bool)
                sig[tt[g][flag[g] & (kind[g] == k)]] = True
                idx, out = T.run_system(sig, side, a['open'], a['high'], a['low'], a['close'], atr, fcum, SLM, 0.0, HOLD, T.COST, WARM)
                if len(idx):
                    S[pool][:, col] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                    N[pool][:, col] += np.bincount(day[idx], minlength=ND + 1)[:ND]
    return S, N


def report(S, N, tag):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= WARM // 6
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda p, m: S[p][m].sum(0) / np.maximum(N[p][m].sum(0), 1)  # noqa: E731
    cells = np.vstack([per('50', early), per('50', late), per('54', early), per('54', late)])
    cnt = np.vstack([N[p][m].sum(0) for p in ('50', '54') for m in (early, late)])
    D = (S['50'] + S['54'])[late][:, :NT]
    ok = (cnt[1] + cnt[3])[:NT] >= MIN_TR
    SH.ALPHA = ALPHA
    t, p_adj, crit = SH.rc(D, ok, np.random.default_rng(SEED))
    cpos = (cells[1:, :NT] > 0).all(0) & ok
    passed = (p_adj < ALPHA) & cpos
    print(f'\n=== H_DG [{tag}]: {int(late.sum())} test days (2024-25), {NT} series ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t) if ok.any() else np.nan:.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   three unseen cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    for k, name in enumerate(SERIES):
        tot, ntot = (S['50'] + S['54'])[:, k], (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[keep & (days.year == y)].sum()/max(ntot[keep & (days.year == y)].sum(), 1):+.3f}' for y in range(2020, 2026))
        head = f't={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else 'reference           '
        print(f'   {name:9s} {head}  trades 50 in-sample {int(cnt[0, k])} / 50 late {int(cnt[1, k])} / 54 early {int(cnt[2, k])} / 54 late {int(cnt[3, k])}   R/trade '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '   excess over reference ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, NT + k % 2])
              + f'   {yr}' + ('  PASS' if k < NT and passed[k] else ''))
    print(f"  -> H_DG [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def describe(D, tr):
    te = (D.time >= T.SPLIT).values
    print('\n  mean reversal R by fifths of each feature (cut on training rows): training | test 2024-25, DROP then PUMP')
    for f in FEATS[:-1]:
        cuts = np.nanquantile(D.loc[tr, f], [0.2, 0.4, 0.6, 0.8])
        q = np.searchsorted(cuts, D[f].values)
        line = f'   {f:9s} cuts ' + ' '.join(f'{x:+.2f}' for x in cuts)
        for k in (0, 1):
            for m in (tr.values, te):
                line += ' | ' + ' '.join(f'{D.yrev[m & (D.kind.values == k) & (q == j)].mean():+.3f}' for j in range(5))
        print(line)


def selftest():
    base = 100 + 0.05 * (-1.0) ** np.arange(300)               # quiet zig-zag: 6-bar returns are 0, no shock before bar 300
    c = np.r_[base, base[-1] - 1.0, base[-1] - 1.0 + np.array([0.2, 0.4, 0.1, 0.3])]
    h, l, v = c + 0.1, c - 0.1, np.r_[np.ones(300), 6.0, 1.0, 2.0, 3.0, 2.0]
    atr, zb = np.full(len(c), 0.5), np.zeros(len(c))
    R = candidates(c, h, l, v, atr, zb - 1.0, np.arange(len(c)) * 0.01, np.full(len(c), 0.02))
    r = dict(zip(FEATS, R[R[:, 0] == 302][0][3:]))            # bar t0+2: closes at +0.4 after +0.2
    move = c[294] - c[300]
    assert R[0, 1] == 300 and R[0, 2] == 0 and r['since'] == 2 and abs(r['retr'] - 0.4 / move) < 1e-9 and abs(r['maxretr'] - 0.5 / move) < 1e-9
    assert abs(r['newext'] - 0.2 / move) < 1e-9 and abs(r['pos'] - (0.4 - 0.1) / (0.5 - 0.1)) < 1e-9          # low since t0 = +0.2-0.1, L0 = -0.1
    assert abs(r['vol'] - 1.5 / ((5 + 6.0) / 6)) < 1e-9 and abs(r['lastbar'] - 0.2 / 0.5) < 1e-9 and r['btc_same'] == -1.0 and abs(r['btc_after'] - 0.02 / 0.02) < 1e-9
    Rm = candidates(200 - c, 200 - l, 200 - h, v, atr, 1.0 - zb, -np.arange(len(c)) * 0.01, np.full(len(c), 0.02))   # mirror = PUMP, same features
    assert Rm[0, 2] == 1 and np.allclose(Rm[:, 4:-1], R[:, 4:-1], atol=1e-6) and np.allclose(Rm[:, 3], R[:, 3], rtol=0.02)   # |z| is in logs: equal to 2 %
    df, a, atr, fcum, close_t = X.coin_frame('ETH', '4h')
    bt = btc_frame().reindex(close_t)
    args = lambda n: (a['close'][:n], a['high'][:n], a['low'][:n], df['volume'].values[:n].astype(float), atr[:n], bt['z'].values[:n], bt['lc'].values[:n], bt['sd'].values[:n])  # noqa: E731
    full, cut = candidates(*args(len(df))), len(df) - 300
    part = candidates(*args(cut + 1))
    assert np.allclose(part, full[full[:, 0] <= cut], equal_nan=True)                                          # no look-ahead
    rl = every_bar(a, atr, fcum, -1)
    sig = np.zeros(len(df), bool)
    sig[5000] = True
    idx, out = T.run_system(sig, -1, a['open'], a['high'], a['low'], a['close'], atr, fcum, SLM, 0.0, HOLD, T.COST, WARM)
    assert abs(out[0] - rl[5000]) < 1e-12
    assert TRAIN_END + pd.Timedelta(hours=4 * HOLD) <= T.SPLIT
    print(f'SELFTEST OK: features by hand and mirrored, no look-ahead, every-bar targets, train/test gap; ETH candidates {len(full)}')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = load()
        prev, pcont, tr = fit_predict(D)
        rev, cont = picks(D, prev, pcont, DRY_SEED if MODE == 'dry' else None)
        if MODE == 'counts':                                   # counts only, no outcomes: is there enough to test?
            te = (D.time >= T.SPLIT).values
            print(f'candidates {len(D)} (training {int(tr.sum())}, test 2024-25 {int(te.sum())});  picks REV {int(rev.sum())} (test {int((rev & te).sum())})  CONT {int(cont.sum())} (test {int((cont & te).sum())})')
        else:
            report(*trade(D, coins, rev, cont), f'dry{DRY_SEED}' if MODE == 'dry' else 'REAL')
            if MODE == 'run':
                describe(D, tr)
