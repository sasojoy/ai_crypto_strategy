"""
PRE-REGISTERED TEST, round 28 SK (RESEARCH_FINDINGS.md "第二十八輪"). DEV DATES ONLY (2020-01..2025-12).
Fade of an extreme 24-hour move of a single coin, held 24 / 48 h. Usage: prereg_ta_shock.py selftest | dry <seed> | run

Why: every earlier reversal rule was either a one-bar event (S1: one 1H candle >= 4 ATR, worse than random) or a
level of an oscillator (rsi30, Bollinger, stretch). The size of the move over a fixed 24 h window, scaled by the
coin's own volatility, has not been used as the trigger; a large move makes the 0.14 % cost a small share of the
trade. Related evidence, stated before the run: 4H divergence longs earned +0.085R in dev from a handful of
market-wide rebounds and failed in 2026; round 9 (1H) found no value in separating coin-specific moves.

4H bars (frozen builders), both pools (50 DEV coins, 54 new coins, rows before 2026).
z = log(close / close 6 bars ago) / (sd * sqrt(6)), sd = standard deviation of the 180 one-bar log returns that
end 6 bars ago (so the window being measured is not in its own yardstick).
Signal DROP k: z crosses below -k (z <= -k, previous bar > -k) -> long.   k = 3, 4
Signal PUMP k: z crosses above +k                                -> short.
Variant IDIO: BTC's own z at the same close is > -1.5 (for DROP) / < +1.5 (for PUMP); BTC itself never qualifies.
Exit: stop 3 ATR(14, 4H), no target, exit at the close after 6 or 12 bars (24 / 48 h). Entry at the signal bar's
close, cost 0.14 %, funding paid, one trade per series per coin at a time, 1R = 3 ATR (frozen kernel).
Series: side {DROP long, PUMP short} x k {3, 4} x {ANY, IDIO} x hold {6, 12} = 16. Reference: ALLBAR per side.
H_SK: round-8 reality check on the 104-coin daily raw R sum (>= 300 trades in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2020-23 and 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): excess over ALLBAR (same side, exit, pool, period), per-year raw R, share of the total R
earned on the best 5 days.
Calibration (dry <seed>): each signal replaced by random bars at the same rate per coin.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.argv = sys.argv[:1]

import prereg_short_both as SH  # noqa: E402  (frozen round 22: frame_new, NEW, rc)

T, X = SH.T, SH.X
EXITS = [('H6', 3.0, 0.0, 6), ('H12', 3.0, 0.0, 12)]
SIGS = [(side, k, v) for side in ('DROP', 'PUMP') for k in (3, 4) for v in ('ANY', 'IDIO')]
SERIES = [(f'{side}{k}', v, e[0]) for side, k, v in SIGS for e in EXITS] + [(f'ALLBAR-{s}', '-', e[0]) for s in 'LS' for e in EXITS]
NT = 16                                                  # the tested series; the last four are the reference
ALPHA, SEED, MIN_TR, WARM, LB, SDN, BTC_Z = 0.05, 20261215, 300, 220, 6, 180, 1.5
ND = SH.ND


def zscore(close):
    lc = np.log(close)
    sd = lc.diff().rolling(SDN).std().shift(LB)
    return (lc - lc.shift(LB)) / (sd * np.sqrt(LB))


def signals(df, zbtc, rng=None):
    """zbtc: BTC's z aligned to df's rows (NaN where BTC has no bar)."""
    z = zscore(df['close'])
    zp = z.shift(1)
    out = {}
    for k in (3, 4):
        drop, pump = ((z <= -k) & (zp > -k)).values, ((z >= k) & (zp < k)).values
        out[('DROP', k, 'ANY')], out[('DROP', k, 'IDIO')] = drop, drop & (zbtc > -BTC_Z)
        out[('PUMP', k, 'ANY')], out[('PUMP', k, 'IDIO')] = pump, pump & (zbtc < BTC_Z)
    if rng is not None:
        out = {k: rng.random(len(df)) < x[WARM:].mean() for k, x in out.items()}
    return {k: np.ascontiguousarray(x) for k, x in out.items()}


def btc_z():
    df, _, _, _, close_t = X.coin_frame('BTC', '4h')
    return pd.Series(zscore(df['close']).values, index=close_t)


def build(dry_seed=None):
    S = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    N = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    zb = btc_z()
    todo = [(b, '50') for b in SH.universe()] + [(b, '54') for b in SH.NEW]
    for ci, (b, pool) in enumerate(todo):
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == '50' else SH.frame_new(b)
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        zbtc = np.full(len(df), np.nan) if b == 'BTC' else zb.reindex(close_t).values
        sig = signals(df, zbtc, np.random.default_rng(1000 * (1 + dry_seed) + ci) if dry_seed is not None else None)
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        k = 0
        for key in SIGS + ['ALL-L', 'ALL-S']:
            side = 1 if (key == 'ALL-L' or key[0] == 'DROP') else -1
            for _, slm, tpm, hold in EXITS:
                s = np.ones(len(c), bool) if isinstance(key, str) else sig[key]
                idx, out = T.run_system(s, side, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, WARM)
                if len(idx):
                    S[pool][:, k] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                    N[pool][:, k] += np.bincount(day[idx], minlength=ND + 1)[:ND]
                k += 1
    return S, N


def report(S, N, tag):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= WARM // 6
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda p, m: S[p][m].sum(0) / np.maximum(N[p][m].sum(0), 1)  # noqa: E731
    cells = np.vstack([per('50', early), per('50', late), per('54', early), per('54', late)])
    D = (S['50'] + S['54'])[keep][:, :NT]
    n = (N['50'] + N['54'])[keep].sum(0)
    ok = ((N['50'][keep].sum(0) >= MIN_TR) & (N['54'][keep].sum(0) >= MIN_TR))[:NT]
    SH.ALPHA = ALPHA
    t, p_adj, crit = SH.rc(D, ok, np.random.default_rng(SEED))
    cpos = (cells[:, :NT] > 0).all(0) & ok
    passed = (p_adj < ALPHA) & cpos
    print(f'\n=== H_SK [{tag}]: {len(D)} days, {NT} series ({int(ok.sum())} with enough trades) ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    for k in range(len(SERIES)):
        ref = NT + (2 if (k >= NT // 2 and k < NT) or k >= NT + 2 else 0) + k % 2
        tot = (S['50'] + S['54'])[:, k]
        ntot = (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[keep & (days.year == y)].sum()/max(ntot[keep & (days.year == y)].sum(), 1):+.3f}' for y in range(2020, 2026))
        head = f't={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else 'reference           '
        best5 = np.sort(tot[keep])[-5:].sum()
        print(f'   {"|".join(SERIES[k]):18s} {head} n={int(n[k]):7d} (50:{int(N["50"][keep][:, k].sum())} 54:{int(N["54"][keep][:, k].sum())}) R/trade={tot[keep].sum()/max(n[k], 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  excess ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, ref])
              + f'  {yr}  total {tot[keep].sum():+.0f}R best5days {best5:+.0f}R' + ('  PASS' if k < NT and passed[k] else ''))
    print(f"  -> H_SK [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def selftest():
    df, a, atr, fcum, close_t = X.coin_frame('ETH', '4h')
    zb = btc_z().reindex(close_t).values
    sig = signals(df, zb)
    c = a['close']
    lr = np.diff(np.log(c), prepend=np.nan)
    zh = lambda i: np.log(c[i] / c[i - LB]) / (lr[i - LB - SDN + 1:i - LB + 1].std(ddof=1) * np.sqrt(LB))  # noqa: E731
    for k in (3, 4):
        for i in np.where(sig[('DROP', k, 'ANY')])[0][[1, -1]]:
            assert zh(i) <= -k < zh(i - 1), (i, zh(i), zh(i - 1))
        for i in np.where(sig[('PUMP', k, 'ANY')])[0][[1, -1]]:
            assert zh(i) >= k > zh(i - 1), (i, zh(i), zh(i - 1))
        for i in np.where(sig[('DROP', k, 'IDIO')])[0][:3]:
            assert sig[('DROP', k, 'ANY')][i] and zb[i] > -BTC_Z
        for i in np.where(sig[('PUMP', k, 'IDIO')])[0][:3]:
            assert sig[('PUMP', k, 'ANY')][i] and zb[i] < BTC_Z
    t = len(df) - 300
    part = signals(df.iloc[:t + 1], zb[:t + 1])
    assert all(part[k][t] == sig[k][t] for k in sig)
    refs = [NT + (2 if (k >= NT // 2 and k < NT) or k >= NT + 2 else 0) + k % 2 for k in range(len(SERIES))]
    assert all(SERIES[r][0] == ('ALLBAR-L' if SERIES[k][0].startswith(('DROP', 'ALLBAR-L')) else 'ALLBAR-S') and SERIES[r][2] == SERIES[k][2] for k, r in enumerate(refs))
    print(f'SELFTEST OK: z by hand, IDIO condition, no look-ahead, reference mapping; ETH signals {[int(x.sum()) for x in sig.values()]}')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        seed = DRY_SEED if MODE == 'dry' else None
        report(*build(seed), f'dry{seed}' if MODE == 'dry' else 'REAL')
