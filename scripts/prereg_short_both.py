"""
PRE-REGISTERED TEST, round 22 SH (RESEARCH_FINDINGS.md "第二十二輪"). DEV DATES ONLY (2020-01..2025-12).
Short-side 4H systems re-tested on raw R across BOTH coin pools.

Why: round 21 showed the 50 DEV coins were picked as the top volume on 2026-09-30 (selected for later success).
Shorting coins that later became big looks worse than reality, so every short-side result so far was biased
down. This round re-tests the short side of the frozen 81-rule library at 4H on raw R, on the 50 DEV coins and
on the 54 new coins (universe2, rows before 2026 only), and a pass must hold on both.

Series: 81 rules + ALLBAR (short every bar the gate allows) x exits A/B/C (4H: 2/4/12, 2/2/6, 3/0/3 bars;
holds <= 48 h) x gates NONE / B30 / C30B30 (round-17 definitions) = 738 short series.
Entry at the signal bar's close, cost 0.14 %, funding paid, one trade per system per coin at a time, 1R each
(frozen kernel T.run_system, warm-up T.WARM bars).
Test H_SH: round-8 reality check on the daily RAW R sum of the 104 coins (trades booked on the entry day;
circular 5-day blocks, 5,000 draws, max t over series with >= 300 trades in each pool), alpha 0.05. Pass =
adjusted p < 0.05 AND raw R per trade > 0 in 2020-23 and 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): ALLBAR per gate and pool (the gate alone), long side ALLBAR for reference, per-year
raw R of the best series, trade counts.
Calibration (dry <seed>): every rule's signals replaced by random bars at the same rate, and every gate
circularly shifted by 25-75 % of its length (round-17 method).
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
import prereg_ta_trendgate as TG  # noqa: E402
from fetch_holdout_2026 import coins as universe  # noqa: E402

RULES = T.RULES + X.GEO_RULES + X.CANDLE + X.CONF + ['ALLBAR']
EXITS = Z.SPEC['4h'][1]
GATES = ['NONE', 'B30', 'C30B30']
SERIES = [(r, e[0], g) for r in RULES for e in EXITS for g in GATES]
ALPHA, SEED, MIN_TR = 0.05, 20261208, 300
NEW = sorted(f.split('_USDT_')[0] for f in os.listdir(os.path.join(T.CACHE, 'universe2')) if f.endswith('_1h.csv'))
ND = (T.END - T.START).days


def frame_new(b):
    """4H frame for a universe2 coin, built exactly like Z.bars / X.coin_frame (rows before 2026 only)."""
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
    df = src.resample(Z.SPEC['4h'][0]).agg(Z.OHLC)
    df = df[src['close'].resample(Z.SPEC['4h'][0]).count() == 4].rename_axis('timestamp').reset_index()
    a = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
    atr = np.ascontiguousarray(T.compute_atr(df).values, dtype=np.float64)
    close_t = pd.DatetimeIndex(df.timestamp.values.astype('datetime64[ns]')) + Z.SPEC['4h'][0]
    f = pd.read_csv(os.path.join(T.CACHE, 'universe2', f'{b}_USDT_funding.csv'))
    f['timestamp'] = pd.to_datetime(f['timestamp'], format='mixed').dt.floor('s')
    f = f.drop_duplicates('timestamp').set_index('timestamp')['funding_rate'].sort_index()
    f = f[f.index < T.END]
    cs = np.concatenate([[0.0], np.cumsum(f.values)])
    fcum = cs[np.searchsorted(f.index.values.astype('datetime64[ns]'), close_t.values, side='right')]
    return df, a, atr, fcum, close_t


def signals(df, a, atr, c, rng=None):
    o, h, l = a['open'], a['high'], a['low']
    lib = T.signals(df)
    pat, _ = X.entry_signals(df, o, h, l, c, atr)
    sig = {}
    for r in T.RULES:
        sig[r] = np.ascontiguousarray(np.asarray(lib[r][1], dtype=np.bool_))
    for r in X.GEO_RULES + X.CANDLE + X.CONF:
        sig[r] = np.ascontiguousarray(np.asarray(pat[r]['S'][0], dtype=np.bool_))
    if rng is not None:
        sig = {k: rng.random(len(c)) < max(v.mean(), 0.003) for k, v in sig.items()}
    sig['ALLBAR'] = np.ones(len(c), bool)
    return sig


def btc_gate_inputs():
    _, a, _, _, close_t = X.coin_frame('BTC', '4h')
    return close_t, TG.momentum_sign(close_t, a['close'], 30)


def build(pool, dry_seed=None):
    names = universe() if pool == '50' else NEW
    btc_t, btc_s30 = btc_gate_inputs()
    K = len(SERIES)
    S, N = np.zeros((ND, K)), np.zeros((ND, K))
    YS, YN = np.zeros((ND, 3, 3)), np.zeros((ND, 3, 3))     # long-side ALLBAR reference: exit x gate
    for ci, b in enumerate(names):
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == '50' else frame_new(b)
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        rng = np.random.default_rng(1000 * (1 + dry_seed) + ci + (0 if pool == '50' else 500)) if dry_seed is not None else None
        sig = signals(df, a, atr, c, rng)
        gates = TG.gate_arrays(close_t, c, btc_t, btc_s30, rng)
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        for ei, (ename, slm, tpm, hold) in enumerate(EXITS):
            for gi, g in enumerate(GATES):
                ok_s = gates[g][1]
                for r in RULES:
                    idx, out = T.run_system(sig[r] & ok_s, -1, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
                    if len(idx):
                        k = KIDX[(r, ename, g)]
                        S[:, k] += np.bincount(day[idx], out, minlength=ND)[:ND]
                        N[:, k] += np.bincount(day[idx], minlength=ND)[:ND]
                idx, out = T.run_system(gates[g][0].copy(), 1, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
                if len(idx):
                    YS[:, ei, gi] += np.bincount(day[idx], out, minlength=ND)[:ND]
                    YN[:, ei, gi] += np.bincount(day[idx], minlength=ND)[:ND]
        print(f'  {pool} {b}', flush=True)
    return S, N, YS, YN


KIDX = {s: k for k, s in enumerate(SERIES)}


def rc(D, ok, rng):
    n = len(D)
    W = T.block_weights(n, T.N_RC, rng)
    mu, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(n)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(ok & (se > 0), mu / se, np.nan)
        mb = (W @ D) / W.sum(1)[:, None]
        tb = np.where((ok & (se > 0))[None, :], (mb - mu[None, :]) / se[None, :], -np.inf)
    mx = tb.max(1)
    p_adj = np.array([(mx >= x).mean() if np.isfinite(x) else np.nan for x in t])
    return t, p_adj, np.quantile(mx, 1 - ALPHA)


def report(R, tag):
    (S5, N5, Y5, YN5), (S4, N4, Y4, YN4) = R['50'], R['54']
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= T.FIRST_DAY
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    D = (S5 + S4)[keep]
    ok = (N5[keep].sum(0) >= MIN_TR) & (N4[keep].sum(0) >= MIN_TR)
    t, p_adj, crit = rc(D, ok, np.random.default_rng(SEED))
    per = lambda S, N, m: S[m].sum(0) / np.maximum(N[m].sum(0), 1)  # noqa: E731
    cells = np.vstack([per(S5, N5, early), per(S5, N5, late), per(S4, N4, early), per(S4, N4, late)])
    cpos = (cells > 0).all(0) & ok
    passed = (p_adj < ALPHA) & cpos
    print(f'\n=== H_SH [{tag}]: {len(D)} days, {len(SERIES)} short series, {ok.sum()} with >= {MIN_TR} trades in each pool ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {(p_adj < ALPHA).sum()}   '
          f'four cells > 0: {cpos.sum()}   PASS: {passed.sum()}')
    order = np.argsort(-np.nan_to_num(t, nan=-99))[:15]
    ntot = (N5 + N4)[keep].sum(0)
    for k in order:
        r, e, g = SERIES[k]
        print(f'   {r:10s} {e} {g:6s} t={t[k]:+.2f} p_adj={p_adj[k]:.3f} n={int(ntot[k]):7d} R/trade={D[:, k].sum()/max(ntot[k],1):+.3f}  '
              f'cells 50: {cells[0, k]:+.3f}/{cells[1, k]:+.3f}  54: {cells[2, k]:+.3f}/{cells[3, k]:+.3f}' + ('  PASS' if passed[k] else ''))
    print(f'  series with four cells > 0 (any t): {cpos.sum()}')
    print(f"  -> H_SH [{tag}]: {'PASS' if passed.any() else 'FAIL'}")
    return dict(t=t, p_adj=p_adj, cells=cells, passed=passed, ok=ok, ntot=ntot, days=days, keep=keep)


def secondary(R, out):
    (S5, N5, Y5, YN5), (S4, N4, Y4, YN4) = R['50'], R['54']
    days, keep = out['days'], out['keep']
    print('\n=== Secondary (no verdict): ALLBAR (every bar the gate allows), raw R per trade 2020-23 / 2024-25 ===')
    for e in 'ABC':
        for g in GATES:
            k = KIDX[('ALLBAR', e, g)]
            print(f'  SHORT {e} {g:6s} 50: {out["cells"][0, k]:+.3f}/{out["cells"][1, k]:+.3f}   54: {out["cells"][2, k]:+.3f}/{out["cells"][3, k]:+.3f}')
    for ei, e in enumerate('ABC'):
        for gi, g in enumerate(GATES):
            c = []
            for Y, YN in ((Y5, YN5), (Y4, YN4)):
                for m in (keep & (days < T.SPLIT), keep & (days >= T.SPLIT)):
                    c.append(Y[m, ei, gi].sum() / max(YN[m, ei, gi].sum(), 1))
            print(f'  LONG  {e} {g:6s} 50: {c[0]:+.3f}/{c[1]:+.3f}   54: {c[2]:+.3f}/{c[3]:+.3f}')
    best = np.argsort(-np.nan_to_num(out['t'], nan=-99))[:5]
    print('  per-year raw R per trade (104 coins) of the top 5 by t:')
    for k in best:
        S, N = S5[:, k] + S4[:, k], N5[:, k] + N4[:, k]
        print(f'   {"|".join(SERIES[k]):24s} ' + ' '.join(
            f'{y}:{S[keep & (days.year == y)].sum()/max(N[keep & (days.year == y)].sum(),1):+.3f}' for y in range(2020, 2026)))


def selftest():
    print('SELFTEST')
    # universe2 4H frame built like Z.bars on a coin of the 50 would be: check the builder on BTC's 1H file
    df_ref, a_ref, atr_ref, _, ct_ref = X.coin_frame('BTC', '4h')
    src = T.load('BTC')
    src = src[(src.timestamp >= T.START) & (src.timestamp < T.END)]
    tmp = src.set_index('timestamp').resample(Z.SPEC['4h'][0]).agg(Z.OHLC)
    tmp = tmp[src.set_index('timestamp')['close'].resample(Z.SPEC['4h'][0]).count() == 4]
    assert np.allclose(tmp['close'].values, a_ref['close'])
    print('  4H resampling matches the frozen builder on BTC: OK')
    df, a, atr, fcum, close_t = frame_new(NEW[0])
    assert close_t[-1] <= T.END and np.isfinite(fcum).all()
    sig = signals(df, a, atr, a['close'])
    assert set(sig) == set(RULES)
    print(f'  new-coin frame {NEW[0]}: {len(df)} bars, ends {close_t[-1]}, {len(sig)} signal series: OK')
    print('SELFTEST OK')


def main():
    if MODE == 'selftest':
        selftest()
        return
    seed = DRY_SEED if MODE == 'dry' else None
    R = {p: build(p, seed) for p in ('50', '54')}
    out = report(R, f'dry{seed}' if MODE == 'dry' else 'REAL')
    if MODE == 'dry':
        return
    secondary(R, out)
    pd.DataFrame({'series': ['|'.join(s) for s in SERIES], 't': out['t'], 'p_adj': out['p_adj'], 'n': out['ntot'],
                  'c50_early': out['cells'][0], 'c50_late': out['cells'][1], 'c54_early': out['cells'][2],
                  'c54_late': out['cells'][3], 'pass': out['passed']}).to_csv(os.path.join(T.ROOT, 'scripts', 'short_both_SH_tests.csv'), index=False)
    print(f"\nH_SH VERDICT: {'PASS' if out['passed'].any() else 'FAIL'}")


if __name__ == '__main__':
    main()
