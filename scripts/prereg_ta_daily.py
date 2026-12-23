"""
PRE-REGISTERED TEST, round 24 DB (RESEARCH_FINDINGS.md "第二十四輪"). DEV DATES ONLY (2020-01..2025-12).
The 81-rule technical library on DAILY bars with 1- and 2-day holds. Usage: prereg_ta_daily.py selftest | dry <seed> | run

Why: the same library was tested on 15 m, 1 H and 4 H bars (rounds 8, 10, 12); raw R per trade rose with the bar
size (-0.107, -0.052, -0.025) because cost is a smaller part of a bigger bar. Daily bars were never tested with
short holds (the 2026-10-01 daily trend system held for weeks). User, 2026-12-03: pure technical analysis only;
a strategy may work on a few coins only.

Bars: UTC days built from the 1 H files (only days with 24 hourly bars), rows before 2026 only.
Rules: the frozen 36 library rules + 45 pattern / candle / confluence rules (code unchanged, fed daily bars;
orb and pdh are intraday by construction and give no signal here) + ALLBAR (enter every bar), long and short.
Exits: D1 = stop 2 ATR(14 d), no target, exit at the next daily close; D2 = same stop, exit at the second close
(holds <= 48 h). Entry at the signal bar's close, cost 0.14 %, funding paid, one trade per system per coin at a
time, 1R = 2 ATR (frozen kernel T.run_system). Warm-up 200 daily bars per coin.
Series: 82 rules x long/short x 2 exits = 328.
Coin groups: OLD5 = BTC ETH XRP BCH LTC (the five largest non-stablecoin coins on 2020-01-01 that have a
Binance perpetual: fixed without hindsight); P50 = the 50 DEV coins; P54 = the 54 new coins.
H_DB1 (OLD5): round-8 reality check on the daily raw R sum over the five coins (circular 5-day blocks, 5,000
  draws, series with >= 100 trades); pass = adjusted p < 0.025 AND raw R per trade > 0 in 2020-23 and in 2024-25.
H_DB2 (all 104 coins): same check on the 104-coin daily raw R sum (>= 300 trades in each pool); pass = adjusted
  p < 0.025 AND raw R per trade > 0 in both periods in P50 AND in P54.
Bonferroni alpha 0.05 / 2.
Secondary (no verdict): ALLBAR per group, today's five largest (BTC ETH BNB SOL XRP) on the top series,
per-year raw R of the top series.
Calibration (dry <seed>): every rule's signals replaced by random bars at the same rate per coin.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.argv = sys.argv[:1]

import prereg_ta_library as T  # noqa: E402
import prereg_ta_granularity as Z  # noqa: E402
import prereg_ta_patterns as X  # noqa: E402
from fetch_holdout_2026 import coins as universe  # noqa: E402

DAY = pd.Timedelta(days=1)
PAT = X.GEO_RULES + X.CANDLE + X.CONF
RULES = T.RULES + PAT + ['ALLBAR']
EXITS = [('D1', 2.0, 0.0, 1), ('D2', 2.0, 0.0, 2)]
SERIES = [(r, side, e[0]) for r in RULES for side in 'LS' for e in EXITS]
KIDX = {s: k for k, s in enumerate(SERIES)}
WARM, ALPHA, SEED, N_RC = 200, 0.05 / 2, 20261211, 5000
OLD5, NOW5 = ['BTC', 'ETH', 'XRP', 'BCH', 'LTC'], ['BTC', 'ETH', 'BNB', 'SOL', 'XRP']
NEW = sorted(f.split('_USDT_')[0] for f in os.listdir(os.path.join(T.CACHE, 'universe2')) if f.endswith('_1h.csv'))
ND = (T.END - T.START).days
GROUPS = ['OLD5', 'NOW5', 'P50', 'P54']


def source(b, new):
    if new:
        s = pd.read_csv(os.path.join(T.CACHE, 'universe2', f'{b}_USDT_1h.csv'))
        s['timestamp'] = pd.to_datetime(s['timestamp'], format='mixed').dt.floor('s')
    else:
        s = T.load(b)
    return s[(s.timestamp >= T.START) & (s.timestamp < T.END)].drop_duplicates('timestamp').set_index('timestamp').sort_index()


def funding_cum(b, new, close_t):
    if not new:
        return Z.funding_cum(b, close_t)
    f = pd.read_csv(os.path.join(T.CACHE, 'universe2', f'{b}_USDT_funding.csv'))
    f['timestamp'] = pd.to_datetime(f['timestamp'], format='mixed').dt.floor('s')
    f = f.drop_duplicates('timestamp').set_index('timestamp')['funding_rate'].sort_index()
    f = f[f.index < T.END]
    cs = np.concatenate([[0.0], np.cumsum(f.values)])
    return cs[np.searchsorted(f.index.values.astype('datetime64[ns]'), close_t, side='right')]


def frame(b, new):
    """Daily frame (UTC days with 24 hourly bars), built like Z.bars; gaps in the 1 H file are flat-filled first."""
    src = source(b, new)
    grid = pd.date_range(src.index[0], src.index[-1], freq=pd.Timedelta(hours=1))
    if len(grid) != len(src):
        src = src.reindex(grid)
        gap = src['close'].isna()
        src['close'] = src['close'].ffill()
        for k in ('open', 'high', 'low'):
            src[k] = src[k].where(~gap, src['close'])
        src['volume'] = src['volume'].fillna(0.0)
    df = src.resample(DAY).agg(Z.OHLC)
    df = df[src['close'].resample(DAY).count() == 24].rename_axis('timestamp').reset_index()
    assert (np.diff(df.timestamp.values) == np.timedelta64(DAY)).all(), f'{b}: days not contiguous'
    a = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
    atr = np.ascontiguousarray(T.compute_atr(df).values, dtype=np.float64)
    close_t = pd.DatetimeIndex(df.timestamp.values.astype('datetime64[ns]')) + DAY
    return df, a, atr, funding_cum(b, new, close_t.values), close_t


def signals(df, a, atr, rng=None):
    """rule -> {'L': bool array, 'S': bool array}."""
    lib = T.signals(df)
    pat, _ = X.entry_signals(df, a['open'], a['high'], a['low'], a['close'], atr)
    sig = {r: {'L': np.asarray(lib[r][0], bool), 'S': np.asarray(lib[r][1], bool)} for r in T.RULES}
    for r in PAT:
        sig[r] = {s: np.asarray(pat[r][s][0], bool) for s in 'LS'}
    if rng is not None:
        sig = {r: {s: rng.random(len(df)) < v[s].mean() for s in 'LS'} for r, v in sig.items()}
    sig['ALLBAR'] = {s: np.ones(len(df), bool) for s in 'LS'}
    return {r: {s: np.ascontiguousarray(v[s]) for s in 'LS'} for r, v in sig.items()}


def build(dry_seed=None):
    K = len(SERIES)
    S = {g: np.zeros((ND, K)) for g in GROUPS}
    N = {g: np.zeros((ND, K)) for g in GROUPS}
    todo = [(b, False) for b in universe()] + [(b, True) for b in NEW]
    for ci, (b, new) in enumerate(todo):
        df, a, atr, fcum, close_t = frame(b, new)
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        rng = np.random.default_rng(1000 * (1 + dry_seed) + ci) if dry_seed is not None else None
        sig = signals(df, a, atr, rng)
        day = ((close_t - T.START) / DAY).astype(int).values
        gs = ['P54'] if new else ['P50'] + [g for g, m in (('OLD5', OLD5), ('NOW5', NOW5)) if b in m]
        for ename, slm, tpm, hold in EXITS:
            for side, s in (('L', 1), ('S', -1)):
                for r in RULES:
                    idx, out = T.run_system(sig[r][side], s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, WARM)
                    if not len(idx):
                        continue
                    k = KIDX[(r, side, ename)]
                    rs, ns = np.bincount(day[idx], out, minlength=ND + 1)[:ND], np.bincount(day[idx], minlength=ND + 1)[:ND]
                    for g in gs:
                        S[g][:, k] += rs
                        N[g][:, k] += ns
    return S, N


def rc(D, ok, rng):
    n = len(D)
    W = T.block_weights(n, N_RC, rng)
    mu, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(n)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(ok & (se > 0), mu / se, np.nan)
        tb = np.where((ok & (se > 0))[None, :], ((W @ D) / W.sum(1)[:, None] - mu[None, :]) / se[None, :], -np.inf)
    mx = tb.max(1)
    return t, np.array([(mx >= x).mean() if np.isfinite(x) else np.nan for x in t]), np.quantile(mx, 1 - ALPHA)


def report(S, N, tag):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= WARM
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda g, m: S[g][m].sum(0) / np.maximum(N[g][m].sum(0), 1)  # noqa: E731
    res = {}
    for name, D, ok, cells, n in (
            ('H_DB1 OLD5', S['OLD5'][keep], N['OLD5'][keep].sum(0) >= 100,
             np.vstack([per('OLD5', early), per('OLD5', late)]), N['OLD5'][keep].sum(0)),
            ('H_DB2 104 coins', (S['P50'] + S['P54'])[keep], (N['P50'][keep].sum(0) >= 300) & (N['P54'][keep].sum(0) >= 300),
             np.vstack([per('P50', early), per('P50', late), per('P54', early), per('P54', late)]),
             (N['P50'] + N['P54'])[keep].sum(0))):
        t, p_adj, crit = rc(D, ok, np.random.default_rng(SEED))
        cpos = (cells > 0).all(0) & ok
        passed = (p_adj < ALPHA) & cpos
        print(f'\n=== {name} [{tag}]: {len(D)} days, {int(ok.sum())} of {len(SERIES)} series with enough trades ===')
        print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   '
              f'all cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
        for k in np.argsort(-np.nan_to_num(t, nan=-99))[:12]:
            print(f'   {"|".join(SERIES[k]):18s} t={t[k]:+.2f} p_adj={p_adj[k]:.3f} n={int(n[k]):6d} R/trade={D[:, k].sum()/max(n[k], 1):+.3f}  cells '
                  + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + ('  PASS' if passed[k] else ''))
        print(f"  -> {name} [{tag}]: {'PASS' if passed.any() else 'FAIL'}")
        res[name] = dict(t=t, p_adj=p_adj, cells=cells, passed=passed, n=n)
    return res, days, keep


def secondary(S, N, res, days, keep):
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda g, m, k: S[g][m, k].sum() / max(N[g][m, k].sum(), 1)  # noqa: E731
    print('\n=== Secondary (no verdict): ALLBAR raw R per trade, 2020-23 / 2024-25 ===')
    for side in 'LS':
        for e in ('D1', 'D2'):
            k = KIDX[('ALLBAR', side, e)]
            print(f'  {side} {e}  ' + '   '.join(f'{g}: {per(g, early, k):+.3f}/{per(g, late, k):+.3f}' for g in GROUPS))
    for name, gs in (('H_DB1 OLD5', ['OLD5', 'NOW5']), ('H_DB2 104 coins', ['P50', 'P54'])):
        print(f'  top 5 of {name}: per-year raw R per trade, and other groups')
        for k in np.argsort(-np.nan_to_num(res[name]['t'], nan=-99))[:5]:
            Sg, Ng = sum(S[g][:, k] for g in gs[:1 if name.startswith('H_DB1') else 2]), sum(N[g][:, k] for g in gs[:1 if name.startswith('H_DB1') else 2])
            yr = ' '.join(f'{y}:{Sg[keep & (days.year == y)].sum()/max(Ng[keep & (days.year == y)].sum(), 1):+.3f}' for y in range(2020, 2026))
            oth = '  '.join(f'{g}: {per(g, early, k):+.3f}/{per(g, late, k):+.3f} (n {int(N[g][keep, k].sum())})' for g in GROUPS)
            print(f'   {"|".join(SERIES[k]):18s} {yr}   {oth}')


def selftest():
    print('SELFTEST')
    df, a, atr, fcum, close_t = frame('BTC', False)
    src = source('BTC', False)
    d = pd.Timestamp('2023-05-17')
    x = src[(src.index >= d) & (src.index < d + DAY)]
    i = int(np.where(df.timestamp.values == np.datetime64(d))[0][0])
    assert len(x) == 24 and a['open'][i] == x['open'].iloc[0] and a['close'][i] == x['close'].iloc[-1]
    assert a['high'][i] == x['high'].max() and a['low'][i] == x['low'].min() and close_t[i] == d + DAY
    print('  daily bar of BTC 2023-05-17 equals its 24 hourly bars: OK')
    o, h, l, c = a['open'], a['high'], a['low'], a['close']
    sig = np.zeros(len(c), bool)
    sig[i] = True
    for s in (1, -1):
        for _, slm, tpm, hold in EXITS:
            idx, out = T.run_system(sig, s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, WARM)
            stop = c[i] - s * slm * atr[i]
            hit = [j for j in range(i + 1, i + hold + 1) if (l[j] <= stop if s > 0 else h[j] >= stop)]
            assert not hit, 'pick another day for the hand check'
            ref = (s * (c[i + hold] / c[i] - 1) - T.COST - s * (fcum[i + hold] - fcum[i])) / (slm * atr[i] / c[i])
            assert idx[0] == i and abs(out[0] - ref) < 1e-12
    print('  1- and 2-day trades match the hand formula (long and short): OK')
    full = signals(df, a, atr)
    assert set(full) == set(RULES)
    for t in (700, 1200, 1900):
        part = signals(df.iloc[:t + 1].reset_index(drop=True), {k: v[:t + 1] for k, v in a.items()}, atr[:t + 1])
        for r in RULES:
            for s in 'LS':
                assert full[r][s][t] == part[r][s][t], (r, s, t)
    print('  no rule changes its signal at bar t when later bars are removed (3 dates, all rules): OK')
    assert all(b in universe() for b in OLD5 + NOW5)
    df2, a2, atr2, fcum2, ct2 = frame(NEW[0], True)
    assert ct2[-1] <= T.END and np.isfinite(fcum2).all()
    rate = {r: full[r]['L'].mean() for r in RULES}
    print(f'  rules with no long signal on BTC daily: {[r for r, v in rate.items() if v == 0]}')
    print('SELFTEST OK')


def main():
    if MODE == 'selftest':
        selftest()
        return
    seed = DRY_SEED if MODE == 'dry' else None
    S, N = build(seed)
    res, days, keep = report(S, N, f'dry{seed}' if MODE == 'dry' else 'REAL')
    if MODE == 'dry':
        return
    secondary(S, N, res, days, keep)
    out = pd.DataFrame({'series': ['|'.join(s) for s in SERIES]})
    for name, tag in (('H_DB1 OLD5', 'db1'), ('H_DB2 104 coins', 'db2')):
        out[f'{tag}_t'], out[f'{tag}_p_adj'], out[f'{tag}_n'], out[f'{tag}_pass'] = res[name]['t'], res[name]['p_adj'], res[name]['n'], res[name]['passed']
    out.to_csv(os.path.join(T.ROOT, 'scripts', 'ta_daily_DB_tests.csv'), index=False)
    print('\nVERDICT: ' + '   '.join(f"{n}: {'PASS' if res[n]['passed'].any() else 'FAIL'}" for n in res))


if __name__ == '__main__':
    main()
