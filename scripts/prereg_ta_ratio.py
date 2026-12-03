"""
PRE-REGISTERED TEST, round 26 RB (RESEARCH_FINDINGS.md "第二十六輪"). DEV DATES ONLY (2020-01..2025-12).
The 81-rule technical library on COIN / BTC ratio bars, traded as a pair (coin against BTC).
Usage: prereg_ta_ratio.py 4h|1d selftest | dry <seed> | run

Why: rounds 16-17 showed that the loss of the library is mostly direction (alts fell after 2021), not entry
timing. Here the rules read the chart of coin / BTC and every trade is a pair: long signal = long the coin and
short BTC with the same notional, short signal = the reverse. Market direction is hedged; pure price.

Ratio bars: hourly ratio open = coin open / BTC open, close = coin close / BTC close, hourly high / low = max /
min of those two (the true intra-hour extreme of a ratio is unknown); 4H bars (4 hours) or UTC days (24 hours)
aggregated from the hourly ratio; volume = the coin's volume. Rows before 2026 only.
Rules: frozen 36 library rules + 45 pattern / candle / confluence rules, code unchanged, + ALLBAR; long, short.
Exits: TIME ONLY, no stop and no target (a stop on bars built from hourly closes would be filled at an
unobtainable price): 4h -> 6 or 12 bars (24 / 48 h); 1d -> 1 or 2 bars. One trade per system per coin at a time.
R = (side x ratio return - 0.28 % - side x (coin funding - BTC funding)) / (2 ATR / close). Cost 0.28 % = two
legs in and out at 0.07 % a side. Warm-up: 720 bars at 4h (frozen T.WARM), 200 at 1d.
Series: 82 rules x long/short x 2 holds = 328 per bar size. Pools: P49 = the 50 DEV coins without BTC, P54.
H_RB1 (4h) / H_RB2 (1d): round-8 reality check on the daily raw R sum of all 103 coins (trades booked on the
entry day, circular 5-day blocks, 5,000 draws, >= 300 trades in each pool), alpha 0.05 / 2. Pass = adjusted
p < 0.025 AND raw R per trade > 0 in 2020-23 and 2024-25 in P49 AND in P54.
Secondary (no verdict): ALLBAR per pool; per-year raw R of the top series.
Calibration (dry <seed>): every rule's signals replaced by random bars at the same rate per coin.
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BAR = sys.argv[1] if len(sys.argv) > 1 else ''
MODE = sys.argv[2] if len(sys.argv) > 2 else 'run'
DRY_SEED = int(sys.argv[3]) if len(sys.argv) > 3 else None
sys.argv = sys.argv[:1]

import prereg_ta_library as T  # noqa: E402
import prereg_ta_granularity as Z  # noqa: E402
import prereg_ta_patterns as X  # noqa: E402
import prereg_ta_daily as DB  # noqa: E402  (round 24: source(), funding_cum(), rc())

SPEC = {'4h': (pd.Timedelta(hours=4), 4, [('H6', 6), ('H12', 12)], T.WARM), '1d': (pd.Timedelta(days=1), 24, [('H1', 1), ('H2', 2)], 200)}
assert BAR in SPEC, 'usage: prereg_ta_ratio.py 4h|1d selftest | dry <seed> | run'
STEP, PER, HOLDS, WARM = SPEC[BAR]
PAT = X.GEO_RULES + X.CANDLE + X.CONF
RULES = T.RULES + PAT + ['ALLBAR']
SERIES = [(r, side, e[0]) for r in RULES for side in 'LS' for e in HOLDS]
KIDX = {s: k for k, s in enumerate(SERIES)}
COST, ALPHA, SEED, MIN_TR = 2 * T.COST, 0.05 / 2, 20261213, 300
ND = (T.END - T.START).days
P49 = [b for b in DB.universe() if b != 'BTC']


def hourly_ratio(b, new, btc):
    c = DB.source(b, new)
    j = c.join(btc, how='inner', rsuffix='_b')
    out = pd.DataFrame({'open': j['open'] / j['open_b'], 'close': j['close'] / j['close_b'], 'volume': j['volume']}, index=j.index)
    out['high'], out['low'] = out[['open', 'close']].max(axis=1), out[['open', 'close']].min(axis=1)
    return out


def frame(b, new, btc, btc_f):
    """Ratio bars and the funding difference accumulated to each bar close."""
    src = hourly_ratio(b, new, btc)
    grid = pd.date_range(src.index[0], src.index[-1], freq=pd.Timedelta(hours=1))
    if len(grid) != len(src):
        src = src.reindex(grid)
        gap = src['close'].isna()
        src['close'] = src['close'].ffill()
        for k in ('open', 'high', 'low'):
            src[k] = src[k].where(~gap, src['close'])
        src['volume'] = src['volume'].fillna(0.0)
    df = src.resample(STEP).agg(Z.OHLC)
    df = df[src['close'].resample(STEP).count() == PER].rename_axis('timestamp').reset_index()
    df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
    assert (np.diff(df.timestamp.values) == np.timedelta64(STEP)).all(), f'{b}: bars not contiguous'
    a = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
    atr = np.ascontiguousarray(T.compute_atr(df).values, dtype=np.float64)
    close_t = pd.DatetimeIndex(df.timestamp.values.astype('datetime64[ns]')) + STEP
    fcum = DB.funding_cum(b, new, close_t.values) - btc_f(close_t.values)
    return df, a, atr, fcum, close_t


@njit(cache=True)
def run_time(sig, s, c, atr, fcum, hold, cost, first):
    """Time exit only: entry at the close of the signal bar, exit at the close `hold` bars later; R on 2 ATR."""
    n = len(c)
    idx, out, m, busy = np.empty(n, np.int64), np.empty(n, np.float64), 0, -1
    for i in range(first, n - hold):
        if (not sig[i]) or i <= busy or not (atr[i] > 0.0):
            continue
        j = i + hold
        out[m] = (s * (c[j] / c[i] - 1.0) - cost - s * (fcum[j] - fcum[i])) / (2.0 * atr[i] / c[i])
        idx[m], m, busy = i, m + 1, j
    return idx[:m], out[:m]


def build(dry_seed=None):
    btc = DB.source('BTC', False)[['open', 'close']]
    btc_f = lambda ts: Z.funding_cum('BTC', ts)  # noqa: E731
    K = len(SERIES)
    S = {g: np.zeros((ND, K)) for g in ('P49', 'P54')}
    N = {g: np.zeros((ND, K)) for g in ('P49', 'P54')}
    todo = [(b, False) for b in P49] + [(b, True) for b in DB.NEW]
    for ci, (b, new) in enumerate(todo):
        df, a, atr, fcum, close_t = frame(b, new, btc, btc_f)
        rng = np.random.default_rng(1000 * (1 + dry_seed) + ci) if dry_seed is not None else None
        sig = DB.signals(df, a, atr, rng)
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        g = 'P54' if new else 'P49'
        for ename, hold in HOLDS:
            for side, s in (('L', 1), ('S', -1)):
                for r in RULES:
                    idx, out = run_time(sig[r][side], s, a['close'], atr, fcum, hold, COST, WARM)
                    if len(idx):
                        k = KIDX[(r, side, ename)]
                        S[g][:, k] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                        N[g][:, k] += np.bincount(day[idx], minlength=ND + 1)[:ND]
        if dry_seed is None:
            print(f'  {b}', flush=True)
    return S, N


def report(S, N, tag):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= (200 if BAR == '1d' else 120)
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda g, m: S[g][m].sum(0) / np.maximum(N[g][m].sum(0), 1)  # noqa: E731
    D = (S['P49'] + S['P54'])[keep]
    n = (N['P49'] + N['P54'])[keep].sum(0)
    ok = (N['P49'][keep].sum(0) >= MIN_TR) & (N['P54'][keep].sum(0) >= MIN_TR)
    DB.ALPHA = ALPHA
    t, p_adj, crit = DB.rc(D, ok, np.random.default_rng(SEED))
    cells = np.vstack([per('P49', early), per('P49', late), per('P54', early), per('P54', late)])
    cpos = (cells > 0).all(0) & ok
    passed = (p_adj < ALPHA) & cpos
    print(f'\n=== H_RB {BAR} [{tag}]: {len(D)} days, {int(ok.sum())} of {len(SERIES)} series with enough trades ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   '
          f'four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    for k in np.argsort(-np.nan_to_num(t, nan=-99))[:12]:
        yr = ' '.join(f'{y}:{D[days[keep].year == y, k].sum()/max((N["P49"] + N["P54"])[keep][days[keep].year == y, k].sum(), 1):+.3f}' for y in range(2020, 2026))
        print(f'   {"|".join(SERIES[k]):18s} t={t[k]:+.2f} p_adj={p_adj[k]:.3f} n={int(n[k]):7d} R/trade={D[:, k].sum()/max(n[k], 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + f'  {yr}' + ('  PASS' if passed[k] else ''))
    print('  ALLBAR raw R per trade (P49 2020-23 / 2024-25, P54 2020-23 / 2024-25):')
    for side in 'LS':
        for e, _ in HOLDS:
            print(f'   {side} {e}: ' + ' / '.join(f'{x:+.3f}' for x in cells[:, KIDX[("ALLBAR", side, e)]]))
    print(f"  -> H_RB {BAR} [{tag}]: {'PASS' if passed.any() else 'FAIL'}")
    return pd.DataFrame({'series': ['|'.join(s) for s in SERIES], 't': t, 'p_adj': p_adj, 'n': n, 'c49_early': cells[0],
                         'c49_late': cells[1], 'c54_early': cells[2], 'c54_late': cells[3], 'pass': passed})


def selftest():
    print('SELFTEST')
    btc = DB.source('BTC', False)[['open', 'close']]
    btc_f = lambda ts: Z.funding_cum('BTC', ts)  # noqa: E731
    df, a, atr, fcum, close_t = frame('ETH', False, btc, btc_f)
    eth = DB.source('ETH', False)
    i = len(df) // 2
    t0 = pd.Timestamp(df.timestamp.values[i])
    hrs = pd.date_range(t0, periods=PER, freq='h')
    ro, rc_ = (eth.loc[hrs, 'open'] / btc.loc[hrs, 'open']).values, (eth.loc[hrs, 'close'] / btc.loc[hrs, 'close']).values
    assert abs(a['open'][i] - ro[0]) < 1e-15 and abs(a['close'][i] - rc_[-1]) < 1e-15
    assert abs(a['high'][i] - max(ro.max(), rc_.max())) < 1e-15 and abs(a['low'][i] - min(ro.min(), rc_.min())) < 1e-15
    print(f'  ETH/BTC {BAR} bar at {t0} equals the hourly ratios: OK')
    sig = np.zeros(len(df), bool)
    sig[i] = True
    f_e, f_b = Z.funding_cum('ETH', close_t.values), Z.funding_cum('BTC', close_t.values)
    for s in (1, -1):
        for _, hold in HOLDS:
            idx, out = run_time(sig, s, a['close'], atr, fcum, hold, COST, WARM)
            j = i + hold
            ref = (s * (a['close'][j] / a['close'][i] - 1) - 0.0028 - s * ((f_e[j] - f_e[i]) - (f_b[j] - f_b[i]))) / (2 * atr[i] / a['close'][i])
            assert idx[0] == i and abs(out[0] - ref) < 1e-12
    print('  pair trade equals the hand formula (cost 0.28 %, funding difference; long and short): OK')
    full = DB.signals(df, a, atr)
    for t in (len(df) // 3, len(df) // 2, len(df) - 50):
        part = DB.signals(df.iloc[:t + 1].reset_index(drop=True), {k: v[:t + 1] for k, v in a.items()}, atr[:t + 1])
        for r in RULES:
            for s in 'LS':
                assert full[r][s][t] == part[r][s][t], (r, s, t)
    print('  no rule changes its signal at bar t when later bars are removed: OK')
    assert len(P49) == 49 and abs(COST - 0.0028) < 1e-12
    print('SELFTEST OK')


def main():
    if MODE == 'selftest':
        selftest()
        return
    seed = DRY_SEED if MODE == 'dry' else None
    S, N = build(seed)
    out = report(S, N, f'dry{seed}' if MODE == 'dry' else 'REAL')
    if MODE == 'run':
        out.to_csv(os.path.join(T.ROOT, 'scripts', f'ta_ratio_RB_{BAR}_tests.csv'), index=False)


if __name__ == '__main__':
    main()
