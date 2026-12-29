"""
PRE-REGISTERED TEST, round 38 IB (RESEARCH_FINDINGS.md "第三十八輪"). DEV DATES ONLY (2020-01..2025-12).
Round 34's story model plus what happened INSIDE the last two 4H bars (their four 1H bars each).
Usage: prereg_ta_intrabar.py selftest | counts | calib <n> | run

Why: rounds 33-37 used only the close and the total volume of 4H bars and found +0.03..+0.04R of information
on the long side, the size of the cost. The path inside the bar (where the high and low were made, whether the
volume came early or late, how the bar closed) is the one source of price / volume data not used so far.
Contamination: layout follows rounds 34-37, whose 2022-25 results I have seen. A pass only qualifies for a
separately registered 2026 test.

4H bars, both pools, rows before 2026; the 1H source bars are the ones the frozen builders aggregate.
Features of bar t: the 13 numbers of the frozen round-34 module, plus for bar t and for bar t-1 (8 each):
  hi_pos, lo_pos  hour (0..3) of the bar's highest high / lowest low (first occurrence)
  vfront          volume of the first two hours / the bar's volume
  vmax            largest hourly volume / the bar's volume
  clv             (close - low) / (high - low)
  eff             |close - open| / sum of the four |hourly close-to-close moves| (the first from the open)
  last            (close - open of the last hour) / (high - low)
  rng             (high - low) / ATR(14) of the bar
  (a bar with high = low, or with no volume, gets the neutral values 0.5 / 0 for the ratios.)
Outcome, models, walk-forward (test years 2022-25, fitted on the 50 DEV coins' bars closing >= 2 days before
the year), selection (prediction > 0 and above the 95th percentile of the training predictions), trading
(market entry at the close, stop 3 ATR, exit after 6 bars, cost 0.14 %, one trade per side per coin): all as
in round 34.
Series: LONG picks, SHORT picks. Reference: every bar long / short.
H_IB: round-8 reality check on the 104-coin daily raw R sum of 2022-25 (>= 300 trades in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2022-23 and 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): realised R by fifths of the prediction, mean features of the picks, per-year R.
Calibration (calib <n>): round 37's - the real picks of each test year moved in time by one random offset.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
NCAL = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sys.argv = sys.argv[:1]

import prereg_ta_regime as RG  # noqa: E402  (frozen round 37: shifted; imports round 34)

SM, DG, SH, T, X = RG.SM, RG.DG, RG.SH, RG.T, RG.X
INTRA = ['hi_pos', 'lo_pos', 'vfront', 'vmax', 'clv', 'eff', 'last', 'rng']
FEATS = SM.FEATS + INTRA + ['p_' + f for f in INTRA]
YEARS, D0, ND, GAP_DAYS, QSEL = SM.YEARS, SM.D0, SM.ND, SM.GAP_DAYS, SM.QSEL
ALPHA, SEED, MIN_TR, WARM = 0.05, 20261225, 300, SM.WARM
SERIES, NT = SM.SERIES, 2
H4 = pd.Timedelta(hours=4)


def hourly(b, pool):
    """The 1H source of the frozen 4H builders (same window, de-duplication and gap fill)."""
    if pool == '50':
        src = T.load(b)
    else:
        src = pd.read_csv(os.path.join(T.CACHE, 'universe2', f'{b}_USDT_1h.csv'))
        src['timestamp'] = pd.to_datetime(src['timestamp'], format='mixed').dt.floor('s')
    src = src[(src.timestamp >= T.START) & (src.timestamp < T.END)].drop_duplicates('timestamp').set_index('timestamp').sort_index()
    grid = pd.date_range(src.index[0], src.index[-1], freq=pd.Timedelta(hours=1))
    if len(grid) != len(src):
        src = src.reindex(grid)
        gap = src['close'].isna()
        src['close'] = src['close'].ffill()
        for k in ('open', 'high', 'low'):
            src[k] = src[k].where(~gap, src['close'])
        src['volume'] = src['volume'].fillna(0.0)
    return src[['open', 'high', 'low', 'close', 'volume']].astype(float)


def intrabar(o, h, l, c, v):
    """(n, 7) from (n, 4) hourly arrays: hi_pos, lo_pos, vfront, vmax, clv, eff, last."""
    H, L, V = h.max(1), l.min(1), v.sum(1)
    rg = H - L
    path = np.abs(c[:, 0] - o[:, 0]) + np.abs(np.diff(c, axis=1)).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = np.column_stack([h.argmax(1), l.argmin(1), np.where(V > 0, v[:, :2].sum(1) / V, 0.5), np.where(V > 0, v.max(1) / V, 0.25),
                               np.where(rg > 0, (c[:, 3] - L) / rg, 0.5), np.where(path > 0, np.abs(c[:, 3] - o[:, 0]) / path, 0.0),
                               np.where(rg > 0, (c[:, 3] - o[:, 3]) / rg, 0.0)])
    return out.astype(float)


def intra_frame(b, pool):
    """DataFrame indexed by the 4H bar's close time with the 7 intrabar numbers and the bar's high, low, close."""
    s = hourly(b, pool)
    k = s.index.floor(H4)
    full = pd.Series(1, index=k).groupby(level=0).sum() == 4
    s = s[full.reindex(k).values]
    A = {x: s[x].values.reshape(-1, 4) for x in s.columns}
    d = pd.DataFrame(intrabar(A['open'], A['high'], A['low'], A['close'], A['volume']), index=s.index[::4] + H4, columns=INTRA[:7])
    d['H'], d['L'], d['C'] = A['high'].max(1), A['low'].min(1), A['close'][:, 3]
    return d


def load():
    bt = SM.btc_frame()
    coins, frames = [], []
    for ci, (b, pool) in enumerate([(b, '50') for b in SH.universe()] + [(b, '54') for b in SH.NEW]):
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == '50' else SH.frame_new(b)
        ib = intra_frame(b, pool).reindex(close_t)
        assert np.allclose(ib['H'].values, a['high']) and np.allclose(ib['L'].values, a['low']) and np.allclose(ib['C'].values, a['close']), b
        I = np.column_stack([ib[INTRA[:7]].values, (a['high'] - a['low']) / atr])
        P = np.vstack([np.full((1, 8), np.nan), I[:-1]])
        F = np.column_stack([SM.moves(a['close'], df['volume'].values), bt.reindex(close_t).values, I, P])
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        coins.append((b, pool, a, atr, fcum, day))
        d = pd.DataFrame(F, columns=FEATS)
        d['ci'], d['pool'], d['t'], d['day'] = ci, pool, np.arange(len(d)), day
        d['gb'] = ((close_t - T.START) / H4).astype(int).values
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
    print(f'\n=== H_IB [{tag}]: {int(keep.sum())} test days (2022-25), {NT} series ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t) if ok.any() else np.nan:.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    for k, nm in enumerate(SERIES):
        tot, ntot = (S['50'] + S['54'])[:, k], (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[days.year == y].sum()/max(ntot[days.year == y].sum(), 1):+.3f}({int(ntot[days.year == y].sum())})' for y in YEARS)
        head = f't={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else 'reference           '
        print(f'   {nm:9s} {head} n={int(ntot[keep].sum()):7d} (50:{int(N["50"][keep][:, k].sum())} 54:{int(N["54"][keep][:, k].sum())}) R/trade={tot[keep].sum()/max(ntot[keep].sum(), 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  excess ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, NT + k % 2])
              + f'  {yr}' + ('  PASS' if k < NT and passed[k] else ''))
    print(f"  -> H_IB [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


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
    o = np.array([[100.0, 101.0, 103.0, 102.0]])
    h = np.array([[101.5, 104.0, 103.5, 102.5]])
    l = np.array([[99.0, 100.5, 101.5, 100.0]])
    c = np.array([[101.0, 103.0, 102.0, 100.5]])
    v = np.array([[1.0, 5.0, 2.0, 2.0]])
    r = intrabar(o, h, l, c, v)[0]
    want = [1, 0, 0.6, 0.5, (100.5 - 99.0) / 5.0, 0.5 / (1.0 + 2.0 + 1.0 + 1.5), (100.5 - 102.0) / 5.0]
    assert np.allclose(r, want), (r, want)
    flat = intrabar(np.full((1, 4), 5.0), np.full((1, 4), 5.0), np.full((1, 4), 5.0), np.full((1, 4), 5.0), np.zeros((1, 4)))[0]
    assert np.allclose(flat, [0, 0, 0.5, 0.25, 0.5, 0.0, 0.0])
    for b, pool in (('ETH', '50'), (SH.NEW[0], '54')):
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == '50' else SH.frame_new(b)
        ib = intra_frame(b, pool).reindex(close_t)
        assert ib.notna().all().all() and np.allclose(ib['H'].values, a['high']) and np.allclose(ib['L'].values, a['low']) and np.allclose(ib['C'].values, a['close'])
        s = hourly(b, pool)
        t = len(close_t) - 77
        hh = s.loc[close_t[t] - H4:close_t[t] - pd.Timedelta(hours=1)]
        assert len(hh) == 4 and ib['hi_pos'].values[t] == hh['high'].values.argmax() and abs(ib['vfront'].values[t] - hh['volume'].values[:2].sum() / hh['volume'].values.sum()) < 1e-12
    assert len(FEATS) == 29
    print('SELFTEST OK: intrabar numbers by hand (and a flat bar), the hourly source re-aggregates to the frozen 4H bars (ETH and a new coin), hour alignment')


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
                print(f'  {y}: L {int((lo & m).sum())} picks on {len(np.unique(D.day.values[m & lo]))} days   S {int((sh & m).sum())} picks on {len(np.unique(D.day.values[m & sh]))} days')
        elif MODE == 'calib':
            rng = np.random.default_rng(38000)
            res = []
            for i in range(NCAL):
                f = rng.uniform(0.1, 0.9)
                S, N = SM.trade(D, coins, RG.shifted(D, lo, f), RG.shifted(D, sh, f))
                res.append(report(S, N, '', quiet=True))
            print(f'CALIB: {sum(r[0] for r in res)} of {NCAL} pass; runs with an adjusted p < 0.05: {sum(r[1] > 0 for r in res)}; max t range {min(r[3] for r in res):+.2f}..{max(r[3] for r in res):+.2f}; crit {min(r[4] for r in res):.2f}..{max(r[4] for r in res):.2f}')
        else:
            report(*SM.trade(D, coins, lo, sh), 'REAL')
            describe(D, pl, ps)
