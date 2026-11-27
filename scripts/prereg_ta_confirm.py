"""
PRE-REGISTERED ONE-SHOT CONFIRMATION (RESEARCH_FINDINGS.md "第十三輪 XC", 2026-11-27).
Round 12 (prereg_ta_patterns.py) had no passer. Its two closest groups of
observations are written here as two fixed hypotheses and read ONCE on
the data that round 12 did not touch.

  python scripts/prereg_ta_confirm.py check    dev only (no unseen result)
  python scripts/prereg_ta_confirm.py dry      dev only; the whole report on relabelled DEV trades (code test)
  python scripts/prereg_ta_confirm.py          the one run

SYSTEMS (pattern code, kernels, costs and benchmark are the frozen round-12
ones; entry at the close of the bar that completes the pattern, stop first
inside a bar, 0.14 % + funding, one position per coin, 1 R per trade):
  XC1  4H  trendline break LONG, zigzag theta = 4 (tl_brk4), stop 2 ATR,
           target 4 ATR, at most 12 bars
  XC2  1H  SHORT when any of the nine theta = 4 breakdown patterns completes
           on the short side (dbl tpl hs msb tri_a tri_s wedge tl_brk rect;
           the two bounce patterns are not part of it), stop 2 ATR, target
           4 ATR, at most 48 bars
  (The same composite on 4H was dropped BEFORE anything unseen was read:
  in dev its daily excess t is 1.83 and this gate would have had about 9 %
  power. It is not computed on the unseen samples.)
EXCESS R = R of the trade minus the mean R of entering at every bar of the
same coin, side, exit and calendar month.

SAMPLES (by entry time T0 = signal-bar close)
  dev      50 coins, T0 < 2026-01-01, the registered round-12 path. The
           systems were picked on this sample: not a test.
  new      54 coins never used for patterns (prereg_ta_hedged / fetch_round11
           list), T0 < 2026-01-01. SAME DATES as dev: luck that made dev look
           good is shared, so its plain mean is not a clean test.
  2026     all 104 coins, T0 >= 2026-01-01, data end 2026-11-26 00:00 UTC.
           Dates that dev never saw.

GATE per hypothesis, Bonferroni alpha = 0.05 / 2, two independent parts:
  A  2026: daily sum of excess R over the 104 coins, 5-day circular block
     bootstrap, one-sided p_A for mean > 0.
  B  new coins net of dev: 5-day blocks 2020-2025; n_k and d_k = sum of
     excess R of the new / dev trades entered in block k, each divided by
     the number of its coins that could trade in the block. Regression
     n_k = a + b0 d_k + b1 d_(k-1) + b2 d_(k+1); one-sided p_B for a > 0
     from resampling blocks. What dev already explains is taken out.
  p = 1 - Phi((z_A + z_B) / sqrt 2), z = Phi^-1(1 - p_part).

READING
  sign conditions, raw R per trade > 0:   2026 (104 coins), new 2020-23, new 2024-25
  sign conditions, excess R per trade > 0: 2026 for the 50 coins, 2026 for the 54 coins, new 2020-25
  CONFIRMED    p < alpha and all six sign conditions
  TIMING ONLY  p < alpha, the three excess conditions hold, a raw condition fails
  CONSISTENT   not the above; all six sign conditions hold and the 2026
               excess R per trade is at least half of the dev value
  NOT HELD     otherwise
Printing order is fixed: pipeline checks, dev, the power of the gate
computed from dev, trade COUNTS of the unseen samples, the 2026 market
backdrop (every-bar entries, no system), and only then the unseen results.
Run once; nothing is re-tuned whatever the outcome.
"""
import os
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd

ARG = sys.argv[1] if len(sys.argv) > 1 else ''
CHECK = ARG in ('check', 'dry')                           # dev only: pipeline checks, dev tables, power of the gate
DRY = ARG == 'dry'                                        # then the report code on relabelled DEV trades, no unseen data
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_library as T  # noqa: E402
import prereg_ta_granularity as Z  # noqa: E402
import prereg_ta_patterns as X  # noqa: E402
import prereg_ta_hedged as V  # noqa: E402

ALPHA, SEED, THETA = 0.05 / 2, 20261201, 4.0
BREAK = [X.DBL, X.TPL, X.HS, X.MSB, X.TRI_A, X.TRI_S, X.WEDGE, X.TL_BRK, X.RECT]
HYP = {'XC1': ('4h', 1), 'XC2': ('1h', -1)}
LABEL = {'XC1': '4H trendline break long (tl_brk4|L|A)', 'XC2': '1H theta-4 breakdown composite short, exit A'}
EXIT_A = {'1h': T.EXITS[0][1:], '4h': Z.SPEC['4h'][1][0][1:]}          # stop ATR, target ATR, bars
STEP = {'1h': V.H1, '4h': V.H4}
DEV_END, DATA_END = T.END, V.DATA_END
A_END = DATA_END - pd.Timedelta(days=1)                                # entries need 48 h: the last one closes 2026-11-24 00:00
NM, BLK = 84, 5
K = (DEV_END - T.START).days // BLK                                    # 438 complete 5-day blocks in 2020-2025
DAY, ND = pd.Timedelta(days=1), NormalDist()
# round-12 results that the dev path must reproduce: pattern, side, n, raw R, excess R (ta_patterns_X_*.csv, slice "all")
REF = {'4h': [(X.TL_BRK, 1, 2616, 0.101, 0.160), (X.TL_BRK, -1, 2293, 0.130, 0.097), (X.TRI_S, -1, 1032, 0.204, 0.147), (X.MSB, -1, 521, 0.143, 0.065)],
       '1h': [(X.TL_BRK, -1, 9360, 0.066, 0.096), (X.DBL, -1, 2215, 0.097, 0.100), (X.RECT, -1, 991, 0.150, 0.108), (X.TRI_S, -1, 3668, 0.089, 0.085)]}


# ---------------------------------------------------------------- data / kernels
def frame_full(src, f, mode):
    """Bars to DATA_END built from the stitched 1H frame (prereg_ta_hedged.hourly), as round 11 did."""
    if mode == '4h':
        df = src.resample(V.H4).agg(Z.OHLC)
        df = df[src['close'].resample(V.H4).count() == 4]
    else:
        df = src[['open', 'high', 'low', 'close', 'volume']]
    df = df.rename_axis('timestamp').reset_index()
    assert (np.diff(df.timestamp.values) == np.timedelta64(STEP[mode])).all(), 'bars not contiguous'
    a = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
    atr = np.ascontiguousarray(T.compute_atr(df).values, dtype=np.float64)
    close_t = pd.DatetimeIndex(df.timestamp.values.astype('datetime64[ns]')) + STEP[mode]
    return a, atr, V.fund_cum_at(f, close_t.values), close_t


def signal(a, atr, s, pattern=None):
    """Entry signal of a hypothesis (pattern None) or of one round-12 pattern (pipeline check)."""
    o, h, l, c = a['open'], a['high'], a['low'], a['close']
    g = X.geo_long(o, h, l, c, atr, THETA)[0] if s > 0 else X.geo_long(-o, -l, -h, -c, atr, THETA)[0]
    if pattern is not None:
        return np.ascontiguousarray(g[pattern])
    return np.ascontiguousarray(g[X.TL_BRK]) if s > 0 else np.logical_or.reduce(g[BREAK])


def simulate(a, atr, fcum, close_t, sig, s, mode):
    o, h, l, c = a['open'], a['high'], a['low'], a['close']
    slm, tpm, hold = EXIT_A[mode]
    idx, r = T.run_system(sig, s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
    bench = T.bench_all(s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
    ok = np.isfinite(bench)
    month = ((close_t.year - T.START.year) * 12 + close_t.month - 1).values
    bm = np.bincount(month[ok], bench[ok], minlength=NM) / np.maximum(np.bincount(month[ok], minlength=NM), 1)
    return idx, r, r - bm[month[idx]], bench, ok


def block_of(t):
    return ((pd.DatetimeIndex(t) - T.START) / pd.Timedelta(days=BLK)).astype(int)


def active_blocks(close_t, ok):
    """Blocks of 2020-2025 in which this coin had at least one bar where a trade could be entered."""
    t = close_t[ok]
    k = np.asarray(block_of(t[t < DEV_END]))
    out = np.zeros(K)
    out[np.unique(k[k < K])] = 1.0
    return out


def block_sum(d, col):
    k = np.asarray(block_of(d.time.values))
    m = k < K
    return np.bincount(k[m], d[col].values[m], minlength=K)


def collect():
    old, basket = T.universe(), set(T.ORIGINAL + T.MAJORS)
    new = [] if CHECK else sorted(f.split('_USDT_')[0] for f in os.listdir(os.path.join(T.CACHE, 'universe2')) if f.endswith('_1h.csv'))
    assert not set(old) & set(new)
    dev, uns, filled = [], [], 0
    act = {n: {'dev': np.zeros(K), 'new': np.zeros(K), 'coin': {}} for n in HYP}
    ref = {(m, p, s): [0, 0.0, 0.0] for m in REF for p, s, *_ in REF[m]}
    back = {}                                                # (mode, side, group) -> [sum, n] of every-bar entries in 2026
    for b in old + new:
        isnew = b in new
        grp = 'new' if isnew else ('15' if b in basket else '35')
        src, fl = V.hourly(b, isnew)
        filled += fl
        f = V.funding_series(b, isnew)
        for mode in ('4h', '1h'):
            names = [n for n in HYP if HYP[n][0] == mode]
            hold = EXIT_A[mode][2]
            reg = {}
            if not isnew:                                    # registered round-12 dev path
                _, a, atr, fcum, close_t = X.coin_frame(b, mode)
                n_dev = len(atr)
                for n in names:
                    s = HYP[n][1]
                    idx, r, ex, _, ok = simulate(a, atr, fcum, close_t, signal(a, atr, s), s, mode)
                    reg[n] = (idx, r)
                    dev.append(pd.DataFrame({'hyp': n, 'coin': b, 'grp': grp, 'time': close_t[idx], 'r': r, 'ex': ex}))
                    act[n]['coin'][b] = active_blocks(close_t, ok)
                    act[n]['dev'] += act[n]['coin'][b]
                for p, s, *_ in REF[mode]:
                    idx, r, ex, _, _ = simulate(a, atr, fcum, close_t, signal(a, atr, s, p), s, mode)
                    acc = ref[(mode, p, s)]
                    acc[0], acc[1], acc[2] = acc[0] + len(idx), acc[1] + r.sum(), acc[2] + ex.sum()
            a, atr, fcum, close_t = frame_full(src, f, mode)
            for n in names:
                s = HYP[n][1]
                idx, r, ex, _, ok = simulate(a, atr, fcum, close_t, signal(a, atr, s), s, mode)
                if isnew:
                    keep = np.ones(len(idx), bool)
                    act[n]['new'] += active_blocks(close_t, ok)
                else:                                        # the stitched path must replay the registered dev trades exactly
                    m = idx < n_dev - hold
                    assert np.array_equal(idx[m], reg[n][0]), f'{b} {n}: stitched path enters different trades than the registered one'
                    # a trade entered at the very last dev bar that allows one exits at 2026-01-01 00:00; the dev funding file
                    # is cut before that settlement, the stitched one has it - that single R may differ, every other must not
                    inner = reg[n][0] < n_dev - hold - 1
                    assert np.allclose(r[m][inner], reg[n][1][inner], atol=1e-9), f'{b} {n}: stitched path differs from the registered one'
                    keep = np.asarray(close_t[idx] >= DEV_END)
                if not CHECK:
                    uns.append(pd.DataFrame({'hyp': n, 'coin': b, 'grp': grp, 'time': close_t[idx][keep], 'r': r[keep], 'ex': ex[keep]}))
            if not CHECK:
                o, h, l, c = a['open'], a['high'], a['low'], a['close']
                slm, tpm, _ = EXIT_A[mode]
                m26 = np.asarray(close_t >= DEV_END)
                for s in (1, -1):
                    bench = T.bench_all(s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
                    mm = m26 & np.isfinite(bench)
                    acc = back.setdefault((mode, s, 'new' if isnew else 'old'), [0.0, 0])
                    acc[0], acc[1] = acc[0] + bench[mm].sum(), acc[1] + int(mm.sum())
        print(f'  {b}', flush=True)
    dev = pd.concat(dev, ignore_index=True)
    uns = pd.concat(uns, ignore_index=True) if uns else None
    return dev, uns, act, ref, back, filled, old, new


# ---------------------------------------------------------------- inference
def tstat(x):
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def describe(tag, d):
    if not len(d):
        print(f'    {tag:30s} n=0')
        return
    lo, hi = d.time.min().floor('D'), d.time.max().floor('D') + DAY
    x, _ = V.daily(d, 'r', lo, hi)
    top = d.groupby(d.time.dt.floor('D'))['r'].sum().sort_values(ascending=False)
    print(f'    {tag:30s} n={len(d):6d}  raw={d.r.mean():+.4f} R  excess={d.ex.mean():+.4f} R  win={(d.r > 0).mean() * 100:.1f}%  total={d.r.sum():+.1f} R  '
          f'daily Sharpe={T.sharpe(x):+.2f}  best 5 days {top.head(5).sum():+.1f} R  worst 5 {top.tail(5).sum():+.1f} R')


def by_year(d):
    return '  '.join(f'{y}: {g.r.mean():+.3f} / {g.ex.mean():+.3f} (n={len(g)})' for y, g in d.groupby(d.time.dt.year))


def part_a(y26, rng):
    x, _ = V.daily(y26, 'ex', DEV_END, A_END)
    W = T.block_weights(len(x), T.N_BOOT, rng)
    return x, float((((W @ x) / W.sum(1)) <= 0).mean())


def part_b(d_sum, d_act, n_sum, n_act, rng):
    okb = (d_act > 0) & (n_act > 0)
    d = np.where(okb, d_sum / np.maximum(d_act, 1), np.nan)
    n = np.where(okb, n_sum / np.maximum(n_act, 1), np.nan)
    k = np.arange(1, K - 1)
    k = k[okb[k - 1] & okb[k] & okb[k + 1]]
    Xm, y = np.column_stack([np.ones(len(k)), d[k], d[k - 1], d[k + 1]]), n[k]
    beta = np.linalg.lstsq(Xm, y, rcond=None)[0]
    res = y - Xm @ beta
    m, a_star = len(k), np.empty(T.N_BOOT)
    for lo in range(0, T.N_BOOT, 500):
        W = rng.multinomial(m, np.full(m, 1.0 / m), size=500).astype(float)
        A = np.einsum('dm,mi,mj->dij', W, Xm, Xm)
        rhs = np.einsum('dm,mi,m->di', W, Xm, y)
        a_star[lo:lo + 500] = np.linalg.solve(A, rhs[:, :, None])[:, 0, 0]
    return {'a': beta[0], 'b': beta[1:], 'r2': 1 - res.var() / y.var(), 'p': float((a_star <= 0).mean()), 'blocks': m,
            'mean_new': y.mean(), 'mean_dev': d[k].mean(), 'corr': float(np.corrcoef(d[k], y)[0, 1])}


def z_of(p):
    return ND.inv_cdf(1 - min(max(p, 0.5 / T.N_BOOT), 1 - 0.5 / T.N_BOOT))


def verdict(p, raw_ok, ex_ok, ex26, ex_dev):
    if p < ALPHA and all(raw_ok) and all(ex_ok):
        return 'CONFIRMED'
    if p < ALPHA and all(ex_ok):
        return 'TIMING ONLY (gate passed, a raw-R condition failed)'
    if all(raw_ok) and all(ex_ok) and ex26 >= 0.5 * ex_dev:
        return 'CONSISTENT (not confirmed)'
    return 'NOT HELD'


def power(name, d, act):
    """Dev-only approximation of the gate: block t of dev, split-half correlation of the two halves of the 50 coins."""
    coins = sorted(act['coin'])
    x = block_sum(d, 'ex')
    on = act['dev'] > 0
    t = tstat(x[on])
    half = []
    for cs in (coins[0::2], coins[1::2]):
        s = block_sum(d[d.coin.isin(cs)], 'ex')
        n = sum(act['coin'][c] for c in cs)
        half.append(np.where(n > 0, s / np.maximum(n, 1), np.nan))
    both = np.isfinite(half[0]) & np.isfinite(half[1])
    rho_h = float(np.corrcoef(half[0][both], half[1][both])[0, 1])
    rho = max(2 * rho_h / (1 + rho_h), 0.0)                 # two groups of ~50 coins instead of 25
    k26 = (A_END - DEV_END).days / BLK
    m_a, m_b = t * np.sqrt(k26 / on.sum()), t * np.sqrt((1 - rho) / (1 + rho))
    z_al = ND.inv_cdf(1 - ALPHA)
    print(f'   {name}: dev block t={t:+.2f} over {int(on.sum())} blocks; split-half correlation of 25-coin halves {rho_h:+.2f} -> assumed {rho:.2f} between dev and the new coins; '
          f'expected z if the dev effect is true: part A {m_a:.2f}, part B {m_b:.2f}')
    for e, lab in ((0.0, 'no timing value'), (0.5, 'half of the dev effect'), (1.0, 'dev effect true')):
        gate = 1 - ND.cdf(z_al - e * (m_a + m_b) / np.sqrt(2))
        print(f'      {lab:24s} gate passes {gate * 100:5.1f}%   2026 excess >= half of dev {ND.cdf((e - 0.5) * m_a) * 100:5.1f}%')


def main():
    rng = np.random.default_rng(SEED)
    dev, uns, act, ref, back, filled, old, new = collect()
    print(f'\ncoins: {len(old)} universe + {len(new)} new   flat-filled 1H bars={filled}   data end {DATA_END}')
    print('pipeline check: the stitched path replayed every registered dev trade of the two systems on the 50 coins (asserted)')
    for mode in REF:
        for p, s, n0, r0, e0 in REF[mode]:
            n1, sr, se = ref[(mode, p, s)]
            okk = n1 == n0 and abs(sr / n1 - r0) < 6e-4 and abs(se / n1 - e0) < 6e-4
            print(f'  {mode} {X.GEO[p]}4|{"L" if s > 0 else "S"}|A  n={n1} raw={sr / n1:+.4f} excess={se / n1:+.4f}   round 12: n={n0} raw={r0:+.3f} excess={e0:+.3f}   {"ok" if okk else "MISMATCH"}')
            assert okk, 'dev path does not reproduce round 12'

    print('\n=== dev (50 coins, 2020-2025; the systems were picked on this sample - not a test) ===')
    devs = {}
    for name in HYP:
        d = devs[name] = dev[dev.hyp == name]
        print(f'  {name}  {LABEL[name]}')
        describe('dev', d)
        x, _ = V.daily(d, 'ex', d.time.min().floor('D'), DEV_END)
        cells = '/'.join(f'{d[(d.grp == g) & ((d.time < T.SPLIT) == early)].r.mean():+.2f}' for early in (True, False) for g in ('15', '35'))
        print(f'      daily excess t={tstat(x):+.2f}   raw cells (2020-23 15/35, 2024-25 15/35) {cells}   by year raw / excess: {by_year(d)}')

    print('\n=== power of the gate, from dev only (normal approximation; the sign conditions can only lower the first column) ===')
    for name in HYP:
        power(name, devs[name], act[name])
    if CHECK and not DRY:
        return
    if DRY:                                                  # code test: the 35 non-basket coins play "new", 2025 moved one year plays "2026"
        print('\n########## DRY RUN ON RELABELLED DEV TRADES - every number below is meaningless, no unseen data was read ##########')
        late = dev[dev.time >= pd.Timestamp('2025-01-01')]
        late = late.assign(time=late.time + pd.Timedelta(days=365), grp=np.where(late.grp == '35', 'new', '15'))
        uns = pd.concat([late, dev[dev.grp == '35'].assign(grp='new')], ignore_index=True)
        c35 = [c for c in old if c not in set(T.ORIGINAL + T.MAJORS)]
        for n in HYP:
            act[n]['new'] = sum(act[n]['coin'][c] for c in c35)
        back = {(m, s, g): [0.0, 1] for m in ('4h', '1h') for s in (1, -1) for g in ('old', 'new')}

    y26 = {n: uns[(uns.hyp == n) & (uns.time >= DEV_END)] for n in HYP}
    newc = {n: uns[(uns.hyp == n) & (uns.grp == 'new') & (uns.time < DEV_END)] for n in HYP}
    print('\n=== UNSEEN samples: counts only ===')
    for name in HYP:
        a, b = newc[name], y26[name]
        print(f'  {name}: new coins 2020-23 {int((a.time < T.SPLIT).sum())}, 2024-25 {int((a.time >= T.SPLIT).sum())};  2026: 50 coins {int((b.grp != "new").sum())}, 54 coins {int((b.grp == "new").sum())}, '
              f'days {(A_END - DEV_END).days}')
    print('\n=== 2026 market backdrop: mean R of entering at EVERY bar with exit A (no system; it shows how hard "raw R > 0" was for each side) ===')
    for mode in ('4h', '1h'):
        print(f'  {mode}: ' + '   '.join(f'{"long " if s > 0 else "short"} {g} coins {back[(mode, s, g)][0] / back[(mode, s, g)][1]:+.3f} R'
                                         for s in (1, -1) for g in ('old', 'new')))

    print('\n=== UNSEEN results ===')
    out = {}
    for name in HYP:
        d, a, b = devs[name], newc[name], y26[name]
        print(f'  {name}  {LABEL[name]}')
        describe('new coins 2020-2025', a)
        print(f'      by year raw / excess: {by_year(a)}')
        describe('2026, all 104 coins', b)
        q = '  '.join(f'Q{k}: {g.r.mean():+.3f} / {g.ex.mean():+.3f} (n={len(g)})' for k, g in b.groupby(b.time.dt.quarter))
        b50, b54 = b[b.grp != 'new'], b[b.grp == 'new']
        print(f'      by quarter raw / excess: {q}   50 coins {b50.r.mean():+.4f} / {b50.ex.mean():+.4f} (n={len(b50)})   54 coins {b54.r.mean():+.4f} / {b54.ex.mean():+.4f} (n={len(b54)})')
        x, p_a = part_a(b, rng)
        pb = part_b(block_sum(d, 'ex'), act[name]['dev'], block_sum(a, 'ex'), act[name]['new'], rng)
        z_a, z_b = z_of(p_a), z_of(pb['p'])
        p = 1 - ND.cdf((z_a + z_b) / np.sqrt(2))
        print(f'      part A (2026): daily excess mean={x.mean():+.4f} R  Sharpe={T.sharpe(x):+.2f}  p_A={p_a:.4f}  z={z_a:+.2f}')
        print(f'      part B (new coins net of dev, {pb["blocks"]} blocks, per coin and block): new {pb["mean_new"]:+.5f}  dev {pb["mean_dev"]:+.5f}  corr={pb["corr"]:+.2f}  '
              f'betas {pb["b"][0]:+.2f} / {pb["b"][1]:+.2f} / {pb["b"][2]:+.2f}  R2={pb["r2"]:.2f}  intercept={pb["a"]:+.5f}  p_B={pb["p"]:.4f}  z={z_b:+.2f}')
        raw_ok = [bool(v > 0) for v in (b.r.mean(), a[a.time < T.SPLIT].r.mean(), a[a.time >= T.SPLIT].r.mean())]
        ex_ok = [bool(v > 0) for v in (b50.ex.mean(), b54.ex.mean(), a.ex.mean())]
        out[name] = verdict(p, raw_ok, ex_ok, b.ex.mean(), d.ex.mean())
        print(f'      combined p={p:.4f} (alpha {ALPHA:.4f})   raw > 0 [2026, new 2020-23, new 2024-25]: {raw_ok}   excess > 0 [2026 50 coins, 2026 54 coins, new 2020-25]: {ex_ok}   '
              f'2026 excess {b.ex.mean():+.4f} vs half of dev {0.5 * d.ex.mean():+.4f}')
        print(f'      -> {name}: {out[name]}')
    if DRY:
        return
    pd.concat([dev.assign(sample='dev'), uns.assign(sample='unseen')]).to_csv(os.path.join(T.ROOT, 'scripts', 'ta_confirm_XC_trades.csv'), index=False)
    print('\nSUMMARY: ' + '   '.join(f'{n}: {v}' for n, v in out.items()))


if __name__ == '__main__':
    main()
