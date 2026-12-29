"""
PRE-REGISTERED TEST, round 37 RG (RESEARCH_FINDINGS.md "第三十七輪"). DEV DATES ONLY (2020-01..2025-12).
Round 34's story model with the state of the market added (30 / 90-day moves, volatility level, drawdown,
breadth), so that the data also decides WHEN to trade. Usage: prereg_ta_regime.py selftest | counts | calib <n> | run

Why: rounds 33-36 found the same +0.03..+0.04R of information in 4H price / volume stories under four ways of
executing, and in every round the long side earned in 2023 (+0.05..+0.10R) and lost in 2022 (-0.08..-0.11R).
The models looked back 3 days at most and could not see what kind of market they were in. Here 9 slow numbers
are added. Pure price and volume; market entry as in round 34.
Danger, stated in advance: there are only a handful of independent market states in the training years, so a
model can learn a coincidence, and picks that cluster in time make the 5-day block bootstrap too lenient
(round 29). The calibration therefore keeps the clustering: see below.
Contamination: features and layout follow rounds 34-36, whose 2022-25 results I have seen (including which
years won). A pass only qualifies for a separately registered 2026 test.

4H bars, both pools, rows before 2026. Features of bar t (bars up to t only):
  the 13 numbers of the frozen round-34 module, plus for the coin and for BTC (sd = round 34's sd):
  r30, r90 = log return over 180 / 540 bars / (sd x sqrt(bars));  vr = sd of the last 180 one-bar returns /
  sd of the last 540;  dd = (log close - highest log close of 540 bars) / (sd x sqrt(540));
  br30 = share of all coins with data (both pools) whose 180-bar return is positive.
Outcome, models, walk-forward (test years 2022-25, fitted on the 50 DEV coins' bars closing >= 2 days before
the year), selection (prediction > 0 and above the 95th percentile of the training predictions), trading
(market entry at the close, stop 3 ATR, exit after 6 bars, cost 0.14 %, one trade per side per coin): all as
in round 34.
Series: LONG picks, SHORT picks. Reference: every bar long / short.
H_RG: round-8 reality check on the 104-coin daily raw R sum of 2022-25 (>= 300 trades in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2022-23 and 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): picks per year, realised R by fifths of the prediction, per-year R.
Calibration (calib <n>): the real picks of each test year moved in time by one random offset (10-90 % of the
year, circular, the same for every coin): the picks keep their clustering in time and across coins but lose
any link to what followed. The share of such runs that pass must not exceed 5 %.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
NCAL = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sys.argv = sys.argv[:1]

import prereg_ta_storymodel as SM  # noqa: E402  (frozen round 34: moves, btc_frame, trade)

DG, SH, T, X = SM.DG, SM.SH, SM.T, SM.X
L30, L90 = 180, 540
SLOW = ['r30', 'r90', 'vr', 'dd']
FEATS = SM.FEATS + SLOW + ['b_' + f for f in SLOW] + ['br30']
YEARS, D0, ND, GAP_DAYS, QSEL = SM.YEARS, SM.D0, SM.ND, SM.GAP_DAYS, SM.QSEL
ALPHA, SEED, MIN_TR, WARM = 0.05, 20261224, 300, 600
SERIES, NT = SM.SERIES, 2
BAR = pd.Timedelta(hours=4)


def slow(close):
    """(n, 4): r30, r90, vr, dd of every bar."""
    lc = np.log(pd.Series(np.asarray(close, float)))
    d = lc.diff()
    sd = d.rolling(SM.SDN).std().shift(SM.LAG)
    out = np.column_stack([((lc - lc.shift(L30)) / (sd * np.sqrt(L30))).values, ((lc - lc.shift(L90)) / (sd * np.sqrt(L90))).values,
                           (d.rolling(L30).std() / d.rolling(L90).std()).values, ((lc - lc.rolling(L90).max()) / (sd * np.sqrt(L90))).values])
    out[~np.isfinite(out)] = np.nan
    return out


def load():
    raw = []
    for b, pool in [(b, '50') for b in SH.universe()] + [(b, '54') for b in SH.NEW]:
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == '50' else SH.frame_new(b)
        raw.append((b, pool, df, a, atr, fcum, close_t))
    up = pd.concat([pd.Series(np.sign(np.log(a['close'][L30:] / a['close'][:-L30])), index=ct[L30:]) for _, _, _, a, _, _, ct in raw], axis=1)
    br = (up > 0).sum(1) / up.notna().sum(1)
    bt = SM.btc_frame()
    _, ab, _, _, ctb = X.coin_frame('BTC', '4h')
    bs = pd.DataFrame(slow(ab['close']), index=ctb)
    coins, frames = [], []
    for ci, (b, pool, df, a, atr, fcum, close_t) in enumerate(raw):
        F = np.column_stack([SM.moves(a['close'], df['volume'].values), bt.reindex(close_t).values, slow(a['close']), bs.reindex(close_t).values, br.reindex(close_t).values])
        F[:WARM] = np.nan
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        coins.append((b, pool, a, atr, fcum, day))
        d = pd.DataFrame(F, columns=FEATS)
        d['ci'], d['pool'], d['t'], d['day'] = ci, pool, np.arange(len(d)), day
        d['gb'] = ((close_t - T.START) / BAR).astype(int).values
        d['rl'], d['rs'] = DG.every_bar(a, atr, fcum, 1), DG.every_bar(a, atr, fcum, -1)
        frames.append(d[np.isfinite(F).all(1) & (day < ND)])
    return pd.concat(frames, ignore_index=True), coins


def fit_predict(D):
    from sklearn.ensemble import HistGradientBoostingRegressor
    pl, ps = np.full(len(D), np.nan), np.full(len(D), np.nan)
    Xall, day, dev = D[FEATS].values, D.day.values, (D.pool == '50').values
    for y in YEARS:
        te = (day >= D0[y]) & (day < D0[y + 1])
        for col, out in (('rl', pl), ('rs', ps)):
            tr = dev & (day < D0[y] - GAP_DAYS) & D[col].notna().values
            mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=500, l2_regularization=1.0, random_state=0)
            mdl.fit(Xall[tr], D[col].values[tr])
            out[te] = mdl.predict(Xall[te]) - max(0.0, np.quantile(mdl.predict(Xall[tr]), QSEL))
    return pl, ps


def shifted(D, x, frac):
    """The picks x moved forward in time by frac of each test year (circular inside the year, same for all coins)."""
    gb, ci, day = D.gb.values, D.ci.values, D.day.values
    key = pd.Series(np.arange(len(D)), index=pd.MultiIndex.from_arrays([ci, gb]))
    out = np.zeros(len(D), bool)
    for y in YEARS:
        g0, n = D0[y] * 6, (D0[y + 1] - D0[y]) * 6
        m = x & (day >= D0[y]) & (day < D0[y + 1])
        new = g0 + (gb[m] - g0 + int(frac * n)) % n
        rows = key.reindex(pd.MultiIndex.from_arrays([ci[m], new])).values
        out[rows[np.isfinite(rows)].astype(int)] = True
    return out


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
    print(f'\n=== H_RG [{tag}]: {int(keep.sum())} test days (2022-25), {NT} series ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t) if ok.any() else np.nan:.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    for k, nm in enumerate(SERIES):
        tot, ntot = (S['50'] + S['54'])[:, k], (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[days.year == y].sum()/max(ntot[days.year == y].sum(), 1):+.3f}({int(ntot[days.year == y].sum())})' for y in YEARS)
        head = f't={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else 'reference           '
        print(f'   {nm:9s} {head} n={int(ntot[keep].sum()):7d} (50:{int(N["50"][keep][:, k].sum())} 54:{int(N["54"][keep][:, k].sum())}) R/trade={tot[keep].sum()/max(ntot[keep].sum(), 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  excess ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, NT + k % 2])
              + f'  {yr}' + ('  PASS' if k < NT and passed[k] else ''))
    print(f"  -> H_RG [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def describe(D, pl, ps):
    te = np.isfinite(pl)
    late = D.day.values >= (T.SPLIT - T.START).days
    print('\n  realised R of every bar by fifths of the out-of-sample prediction:')
    for nm, p, r in (('LONG', pl, D.rl.values), ('SHORT', ps, D.rs.values)):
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
    df, a, atr, fcum, close_t = X.coin_frame('ETH', '4h')
    c = a['close']
    full, t = slow(c), len(c) - 300
    assert np.allclose(slow(c[:t + 1]), full[:t + 1], equal_nan=True)                                   # no look-ahead
    lc = np.log(c)
    d = np.diff(lc, prepend=np.nan)
    sd = d[t - SM.LAG - SM.SDN + 1:t - SM.LAG + 1].std(ddof=1)
    want = [(lc[t] - lc[t - 180]) / (sd * np.sqrt(180)), (lc[t] - lc[t - 540]) / (sd * np.sqrt(540)),
            d[t - 179:t + 1].std(ddof=1) / d[t - 539:t + 1].std(ddof=1), (lc[t] - lc[t - 539:t + 1].max()) / (sd * np.sqrt(540))]
    assert np.allclose(full[t], want, rtol=1e-9), (full[t], want)
    D = pd.DataFrame({'ci': [0, 0, 0, 1, 1], 'gb': [D0[2022] * 6 + 0, D0[2022] * 6 + 1, D0[2023] * 6 - 1, D0[2022] * 6 + 5, D0[2022] * 6 + 6]})
    D['day'] = D.gb // 6
    n = 365 * 6
    out = shifted(D, np.array([True, False, True, True, False]), 1 / n)                                 # one bar forward
    assert list(out) == [True, True, False, False, True]                                                # row 0 -> 1, the year's last bar wraps to row 0, row 3 -> 4
    assert len(FEATS) == 22 and WARM >= L90 + 1 + 28
    print('SELFTEST OK: slow features by hand and without look-ahead on ETH, the time shift of the picks (wraps inside the year)')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = load()
        pl, ps = fit_predict(D)
        lo, sh = pl > 0, ps > 0
        if MODE == 'counts':                                   # counts only, no outcomes of the test years
            print(f'rows {len(D)}')
            for y in YEARS:
                m = (D.day.values >= D0[y]) & (D.day.values < D0[y + 1])
                dl, ds = np.unique(D.day.values[m & lo]), np.unique(D.day.values[m & sh])
                print(f'  {y}: L {int((lo & m).sum())} picks on {len(dl)} days   S {int((sh & m).sum())} picks on {len(ds)} days   (test rows {int(m.sum())})')
        elif MODE == 'calib':
            rng = np.random.default_rng(37000)
            res = []
            for i in range(NCAL):
                f = rng.uniform(0.1, 0.9)
                S, N = SM.trade(D, coins, shifted(D, lo, f), shifted(D, sh, f))
                res.append(report(S, N, '', quiet=True))
                print(f'  shift {f:.2f}: pass {res[-1][0]}  adj p<0.05 {res[-1][1]}  four cells {res[-1][2]}  max t {res[-1][3]:+.2f}  crit {res[-1][4]:.2f}', flush=True)
            print(f'CALIB: {sum(r[0] for r in res)} of {NCAL} pass; runs with an adjusted p < 0.05: {sum(r[1] > 0 for r in res)}; max t range {min(r[3] for r in res):+.2f}..{max(r[3] for r in res):+.2f}')
        else:
            report(*SM.trade(D, coins, lo, sh), 'REAL')
            describe(D, pl, ps)
