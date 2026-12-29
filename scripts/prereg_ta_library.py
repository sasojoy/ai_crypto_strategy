"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第八輪：純技術分析 W", 2026-11-25).
The user asked for pure technical analysis with holds of at most 48 hours.
A fixed library of classic price/volume rules is tested as complete
systems, with the multiplicity handled explicitly. DEV 2020-01 .. 2025-12,
2026 is not read. 50 coins, 1H bars.

FILL ASSUMPTION: every indicator uses data up to and including the close
of the signal bar; entry is at that close. Stop and target fill at their
price (stop checked first inside a bar; a bar that opens beyond the stop
fills at the open); time exits at a bar close. Cost 0.14 % round trip
plus actual funding over the hold. One position per system per coin.

LIBRARY: 36 entry rules (18 momentum M, 14 reversion R, 4 trend-pullback
P; definitions in signals()) x 2 sides (long-only, short-only) x 3 exits
  A  SL 2 ATR, TP 4 ATR, 48 bars     B  SL 2 ATR, TP 2 ATR, 24 bars
  C  SL 3 ATR, no target, 12 bars
= 216 systems. Unit R = net return / stop distance. ATR = 14-bar mean TR.

Daily series per system: sum of R of the trades entered that UTC day; a
day with more than 10 entries is scaled to 10 R of risk in total.
EXCESS R = R minus the mean R of entering at EVERY bar of the same coin,
side, exit and calendar month (removes drift / beta; measures timing).
Regime: OFF day = BTC funding 30-day mean annualised <= 10 % the day before.

Hypotheses, Bonferroni alpha = 0.05 / 5 = 0.01 each:
  H_W1  some single system has timing skill: reality check on the daily
        EXCESS series of all (system, slice) pairs, slice = all days or
        OFF days, pairs with < 300 trades excluded. Statistic = t of the
        daily mean; null distribution of the maximum from a joint circular
        block bootstrap (5-day blocks, 5,000 draws). A system passes when
        its adjusted p < 0.01 AND its raw net R per trade is > 0 in all
        four cells (2020-23 / 2024-25 x 15 basket / 35 unseen) of that slice.
  H_W2a/b/c  adaptive selection: at each month start rank the systems by
        the t of their raw daily series over the previous L = 3 / 6 / 12
        months (entries up to 3 days before the month; systems with trades
        on >= 20 days), hold the top decile with t > 0 equally for the
        month. OOS 2021-03 .. 2025-12. Pass = mean daily R > 0, block
        bootstrap p < 0.01, mean > 0 in 2021-23 and 2024-25, and mean above
        the 95th percentile of 2,000 random same-size selections.
  H_W3  reversion when funding is low: the equal-weight composite of all
        84 R-family systems on OFF days. Pass = mean daily R > 0, block
        bootstrap p < 0.01, > 0 in 2020-23 and 2024-25, > 0 for the 15
        basket coins and for the 35 unseen coins.

Printed, never gating: family x side x regime table, top pairs, selected
families per year, skill persistence. Nothing is re-tuned; run once.
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dev_volume_confirm import compute_atr, compute_rsi, ROUND_TRIP_FRICTION  # noqa: E402
from dev_coin_personality import ORIGINAL, MAJORS, load  # noqa: E402
from fetch_holdout_2026 import coins as universe  # noqa: E402
from prereg_d1_regime import btc_ann30  # noqa: E402

CACHE = os.path.join(ROOT, 'data', 'backtest_cache')
START, END, SPLIT = pd.Timestamp('2020-01-01'), pd.Timestamp('2026-01-01'), pd.Timestamp('2024-01-01')
WARM = 720
EXITS = [('A', 2.0, 4.0, 48), ('B', 2.0, 2.0, 24), ('C', 3.0, 0.0, 12)]
COST, DAY_CAP, GATE = ROUND_TRIP_FRICTION, 10.0, 0.10
ALPHA, BLOCK, N_RC, N_BOOT, N_RANDOM, SEED = 0.05 / 5, 5, 5000, 10000, 2000, 20261125
MIN_TRADES, MIN_DAYS, LOOKBACKS = 300, 20, (3, 6, 12)
OOS_START = pd.Timestamp('2021-03-01')
FIRST_DAY = 31                                   # 2020-02-01, after the 720-bar warm-up of the oldest coins

M_RULES = ['don24', 'don72', 'don168', 'ema9x21', 'ema20x50', 'ema50x200', 'macd', 'macd0', 'rsi70', 'mom24z',
           'volbrk', 'bigbar', 'adx', 'supertrend', 'kumo', 'orb', 'pdh', 'inside']
R_RULES = ['bb2', 'bb3', 'rsi2', 'rsi30', 'rsi30up', 'sweep24', 'sweep72', 'stretch', 'stoch', 'hammer', 'engulf',
           'diverg', 'down4', 'vwap']
P_RULES = ['p_rsi2', 'p_ema20', 'p_bb2', 'p_stoch']
RULES = M_RULES + R_RULES + P_RULES
FAMILY = {**{r: 'M' for r in M_RULES}, **{r: 'R' for r in R_RULES}, **{r: 'P' for r in P_RULES}}
SYSTEMS = [(r, side, e[0]) for r in RULES for side in ('L', 'S') for e in EXITS]


# ---------------------------------------------------------------- kernels
@njit(cache=True)
def _trade(i, s, o, h, l, c, a, fcum, slm, tpm, hold, cost):
    entry = c[i]
    risk = slm * a
    sl = entry - s * risk
    tp = entry + s * tpm * a
    j_exit = i + hold
    px = c[j_exit]
    paid = fcum[j_exit] - fcum[i]
    for j in range(i + 1, i + hold + 1):
        if s > 0:
            if l[j] <= sl:
                px, j_exit, paid = min(sl, o[j]), j, fcum[j - 1] - fcum[i]
                break
            if tpm > 0.0 and h[j] >= tp:
                px, j_exit, paid = tp, j, fcum[j - 1] - fcum[i]
                break
        else:
            if h[j] >= sl:
                px, j_exit, paid = max(sl, o[j]), j, fcum[j - 1] - fcum[i]
                break
            if tpm > 0.0 and l[j] <= tp:
                px, j_exit, paid = tp, j, fcum[j - 1] - fcum[i]
                break
    return (s * (px - entry) / entry - cost - s * paid) / (risk / entry), j_exit


@njit(cache=True)
def run_system(sig, s, o, h, l, c, atr, fcum, slm, tpm, hold, cost, first):
    n = len(c)
    idx, out, m, busy = np.empty(n, np.int64), np.empty(n, np.float64), 0, -1
    for i in range(first, n - hold):
        if (not sig[i]) or i <= busy:
            continue
        a = atr[i]
        if not (a > 0.0):
            continue
        r, j = _trade(i, s, o, h, l, c, a, fcum, slm, tpm, hold, cost)
        idx[m], out[m], m, busy = i, r, m + 1, j
    return idx[:m], out[:m]


@njit(cache=True)
def bench_all(s, o, h, l, c, atr, fcum, slm, tpm, hold, cost, first):
    n = len(c)
    out = np.full(n, np.nan)
    for i in range(first, n - hold):
        a = atr[i]
        if a > 0.0:
            out[i] = _trade(i, s, o, h, l, c, a, fcum, slm, tpm, hold, cost)[0]
    return out


@njit(cache=True)
def supertrend_dir(h, l, c, atr, mult):
    n = len(c)
    d, fu, fl = np.zeros(n, np.int8), np.full(n, np.nan), np.full(n, np.nan)
    started = False
    for i in range(n):
        if not (atr[i] > 0.0):
            continue
        mid = (h[i] + l[i]) / 2
        ub, lb = mid + mult * atr[i], mid - mult * atr[i]
        if not started:
            fu[i], fl[i], d[i], started = ub, lb, 1, True
            continue
        fu[i] = ub if (ub < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb if (lb > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if d[i - 1] == 1:
            d[i] = -1 if c[i] < fl[i] else 1
        else:
            d[i] = 1 if c[i] > fu[i] else -1
    return d


@njit(cache=True)
def divergence(o, h, l, c, rsi):
    n = len(c)
    L, S = np.zeros(n, np.bool_), np.zeros(n, np.bool_)
    for t in range(30, n):
        jl, jh = t - 30, t - 30
        for j in range(t - 30, t - 4):                      # bars t-30 .. t-5
            if l[j] < l[jl]:
                jl = j
            if h[j] > h[jh]:
                jh = j
        L[t] = l[t] < l[jl] and rsi[t] > rsi[jl] and rsi[jl] < 30.0 and c[t] > o[t]
        S[t] = h[t] > h[jh] and rsi[t] < rsi[jh] and rsi[jh] > 70.0 and c[t] < o[t]
    return L, S


# ---------------------------------------------------------------- signals
def xup(x, y):
    yp = y.shift(1) if isinstance(y, pd.Series) else y
    return (x > y) & (x.shift(1) <= yp)


def xdn(x, y):
    yp = y.shift(1) if isinstance(y, pd.Series) else y
    return (x < y) & (x.shift(1) >= yp)


def first_of_day(cond, day):
    return cond & (cond.groupby(day).cumsum() == 1)


def signals(df):
    """rule -> (long entries, short entries), boolean arrays aligned with df; all causal at the bar close."""
    o, h, l, c, v = df['open'], df['high'], df['low'], df['close'], df['volume']
    atr = compute_atr(df)
    rsi14, rsi2 = compute_rsi(c, 14), compute_rsi(c, 2)
    ema = {n: c.ewm(span=n, adjust=False).mean() for n in (9, 12, 20, 21, 26, 50, 200)}
    S = {}

    # ---- momentum
    don = {}
    for n in (24, 72, 168):
        hh, ll = h.rolling(n).max().shift(1), l.rolling(n).min().shift(1)
        don[n] = (hh, ll)
        S[f'don{n}'] = (xup(c, hh), xdn(c, ll))
    for f, s in ((9, 21), (20, 50), (50, 200)):
        S[f'ema{f}x{s}'] = (xup(ema[f], ema[s]), xdn(ema[f], ema[s]))
    macd = ema[12] - ema[26]
    sig = macd.ewm(span=9, adjust=False).mean()
    S['macd'] = (xup(macd, sig), xdn(macd, sig))
    S['macd0'] = (xup(macd, 0.0), xdn(macd, 0.0))
    S['rsi70'] = (xup(rsi14, 70.0), xdn(rsi14, 30.0))
    r24 = np.log(c / c.shift(24))
    z24 = r24 / r24.rolling(720, min_periods=360).std().shift(1)
    S['mom24z'] = (xup(z24, 2.0), xdn(z24, -2.0))
    loud = v > 2 * v.rolling(24).mean().shift(1)
    S['volbrk'] = (S['don24'][0] & loud, S['don24'][1] & loud)
    body, a1 = c - o, atr.shift(1)
    S['bigbar'] = (body >= 2 * a1, -body >= 2 * a1)
    up, dn = h.diff(), -l.diff()
    pdm, mdm = up.where((up > dn) & (up > 0), 0.0), dn.where((dn > up) & (dn > 0), 0.0)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    wilder = lambda x: x.ewm(alpha=1 / 14, adjust=False).mean()  # noqa: E731
    atw = wilder(tr)
    pdi, mdi = 100 * wilder(pdm) / atw, 100 * wilder(mdm) / atw
    adx = wilder((100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0.0))
    S['adx'] = ((adx > 25) & xup(pdi, mdi), (adx > 25) & xup(mdi, pdi))
    st = pd.Series(supertrend_dir(h.values, l.values, c.values, tr.rolling(10).mean().values, 3.0), index=df.index)
    S['supertrend'] = ((st == 1) & (st.shift(1) == -1), (st == -1) & (st.shift(1) == 1))
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a, span_b = ((tenkan + kijun) / 2).shift(26), ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    top, bot = np.maximum(span_a, span_b), np.minimum(span_a, span_b)
    S['kumo'] = (xup(c, top), xdn(c, bot))
    day, hr = df['timestamp'].dt.floor('D'), df['timestamp'].dt.hour
    open4 = hr < 4
    rh, rl = h.where(open4).groupby(day).transform('max'), l.where(open4).groupby(day).transform('min')
    win = (hr >= 4) & (hr < 20) & (open4.groupby(day).transform('sum') == 4)
    S['orb'] = (first_of_day(win & (c > rh), day), first_of_day(win & (c < rl), day))
    dh, dl, nb = h.groupby(day).max(), l.groupby(day).min(), h.groupby(day).size()
    prev = day - pd.Timedelta(days=1)
    full = prev.map(nb) == 24
    S['pdh'] = (first_of_day(full & (c > prev.map(dh)), day), first_of_day(full & (c < prev.map(dl)), day))
    ins = (h.shift(1) <= h.shift(2)) & (l.shift(1) >= l.shift(2))
    S['inside'] = (ins & (c > h.shift(2)), ins & (c < l.shift(2)))

    # ---- reversion
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    for k in (2, 3):
        S[f'bb{k}'] = (xdn(c, mid - k * sd), xup(c, mid + k * sd))
    S['rsi2'] = (xdn(rsi2, 10.0), xup(rsi2, 90.0))
    S['rsi30'] = (xdn(rsi14, 30.0), xup(rsi14, 70.0))
    S['rsi30up'] = (xup(rsi14, 30.0), xdn(rsi14, 70.0))
    for n in (24, 72):
        hh, ll = don[n]
        S[f'sweep{n}'] = ((l < ll) & (c > ll), (h > hh) & (c < hh))
    dist = (c - ema[50]) / atr
    S['stretch'] = (xdn(dist, -3.0), xup(dist, 3.0))
    ll14, hh14 = l.rolling(14).min(), h.rolling(14).max()
    kk = (100 * (c - ll14) / (hh14 - ll14).replace(0, np.nan)).rolling(3).mean()
    dd = kk.rolling(3).mean()
    S['stoch'] = (xup(kk, dd) & (dd < 20), xdn(kk, dd) & (dd > 80))
    rng, ab = h - l, (c - o).abs()
    lw, uw = np.minimum(o, c) - l, h - np.maximum(o, c)
    S['hammer'] = ((l <= l.rolling(24).min()) & (lw >= 2 * ab) & ((c - l) >= rng * 2 / 3) & (rng > 0),
                   (h >= h.rolling(24).max()) & (uw >= 2 * ab) & ((h - c) >= rng * 2 / 3) & (rng > 0))
    S['engulf'] = ((c.shift(1) < o.shift(1)) & (c > o) & (c >= o.shift(1)) & (o <= c.shift(1))
                   & (np.minimum(l, l.shift(1)) <= l.rolling(24).min()),
                   (c.shift(1) > o.shift(1)) & (c < o) & (c <= o.shift(1)) & (o >= c.shift(1))
                   & (np.maximum(h, h.shift(1)) >= h.rolling(24).max()))
    dv = divergence(o.values, h.values, l.values, c.values, rsi14.values)
    S['diverg'] = (pd.Series(dv[0], index=df.index), pd.Series(dv[1], index=df.index))
    d = c.diff()
    S['down4'] = ((d < 0) & (d.shift(1) < 0) & (d.shift(2) < 0) & (d.shift(3) < 0) & (d.shift(4) >= 0),
                  (d > 0) & (d.shift(1) > 0) & (d.shift(2) > 0) & (d.shift(3) > 0) & (d.shift(4) <= 0))
    typ = (h + l + c) / 3
    dev = c - (typ * v).rolling(24).sum() / v.rolling(24).sum()
    zv = dev / dev.rolling(168).std()
    S['vwap'] = (xdn(zv, -2.0), xup(zv, 2.0))

    # ---- pullback inside a trend
    up_t, dn_t = (ema[50] > ema[200]) & (c > ema[200]), (ema[50] < ema[200]) & (c < ema[200])
    S['p_rsi2'] = (up_t & S['rsi2'][0], dn_t & S['rsi2'][1])
    S['p_ema20'] = (up_t & xup(c, ema[20]), dn_t & xdn(c, ema[20]))
    S['p_bb2'] = (up_t & S['bb2'][0], dn_t & S['bb2'][1])
    S['p_stoch'] = (up_t & S['stoch'][0], dn_t & S['stoch'][1])
    assert list(S) == RULES or set(S) == set(RULES)
    return {k: (np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)) for k, (a, b) in S.items()}


# ---------------------------------------------------------------- data
def funding_cum(b, ts):
    """Cumulative funding settled up to and including each bar's close time (dev files only)."""
    fdir = 'funding_basket' if b in ORIGINAL + MAJORS else 'funding_universe'
    f = pd.read_csv(os.path.join(CACHE, fdir, f'{b}_USDT_funding.csv'))
    f['timestamp'] = pd.to_datetime(f['timestamp'], format='mixed').dt.floor('s')
    f = f.drop_duplicates('timestamp').set_index('timestamp')['funding_rate'].sort_index()
    f = f[f.index < END]
    t = f.index.values.astype('datetime64[ns]')
    cs = np.concatenate([[0.0], np.cumsum(f.values)])
    return cs[np.searchsorted(t, ts + np.timedelta64(1, 'h'), side='right')]


def frame(b):
    df = load(b)
    df = df[(df.timestamp >= START) & (df.timestamp < END)].sort_values('timestamp').reset_index(drop=True)
    ts = df.timestamp.values.astype('datetime64[ns]')
    assert (np.diff(ts) == np.timedelta64(1, 'h')).all(), f'{b}: gap in the 1H series'
    arr = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
    return df, ts, arr, np.ascontiguousarray(compute_atr(df).values, dtype=np.float64), funding_cum(b, ts)


def ref_trade(i, s, o, h, l, c, a, fcum, slm, tpm, hold, cost):
    """Plain-Python twin of _trade, used only by selftest()."""
    entry, risk = c[i], slm * a
    sl, tp = entry - s * risk, entry + s * tpm * a
    px, paid = c[i + hold], fcum[i + hold] - fcum[i]
    for j in range(i + 1, i + hold + 1):
        stop = (l[j] <= sl) if s > 0 else (h[j] >= sl)
        targ = tpm > 0 and ((h[j] >= tp) if s > 0 else (l[j] <= tp))
        if stop or targ:
            px = (min(sl, o[j]) if s > 0 else max(sl, o[j])) if stop else tp
            paid = fcum[j - 1] - fcum[i]
            break
    return (s * (px - entry) / entry - cost - s * paid) / (risk / entry)


def selftest():
    """Code checks only (kernel vs reference, no look-ahead); prints no strategy result."""
    rng = np.random.default_rng(1)
    df, ts, a, atr, fcum = frame('ETH')
    o, h, l, c = a['open'], a['high'], a['low'], a['close']
    for _, slm, tpm, hold in EXITS:
        for i in rng.integers(WARM, len(c) - hold, 300):
            for s in (1, -1):
                x = _trade(int(i), s, o, h, l, c, atr[i], fcum, slm, tpm, hold, COST)[0]
                y = ref_trade(int(i), s, o, h, l, c, atr[i], fcum, slm, tpm, hold, COST)
                assert abs(x - y) < 1e-9, (i, s, x, y)
    full = signals(df)
    for t in rng.integers(5000, len(df) - 1, 12):
        part = signals(df.iloc[:int(t) + 1])
        for r in RULES:
            for k in (0, 1):
                assert part[r][k][t] == full[r][k][t], f'look-ahead in {r} at bar {t}'
    print('selftest ok: kernel matches the reference; signals unchanged when the future is removed', flush=True)


# ---------------------------------------------------------------- build
def build():
    """Daily matrices (days x systems) from all coins."""
    coins = universe()
    basket = set(ORIGINAL + MAJORS)
    n_days, K = (END - START).days, len(SYSTEMS)
    parts = [[] for _ in range(K)]
    sys_id = {s: k for k, s in enumerate(SYSTEMS)}
    for b in coins:
        df, ts, a, atr, fcum = frame(b)
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        sg = signals(df)
        close_t = pd.DatetimeIndex(ts) + pd.Timedelta(hours=1)
        day = ((close_t - START) / pd.Timedelta(days=1)).astype(int).values
        month = ((close_t.year - START.year) * 12 + close_t.month - 1).values
        grp = 0 if b in basket else 1
        for ename, slm, tpm, hold in EXITS:
            for side, s in (('L', 1), ('S', -1)):
                bench = bench_all(s, o, h, l, c, atr, fcum, slm, tpm, hold, COST, WARM)
                ok = np.isfinite(bench)
                bm = np.bincount(month[ok], bench[ok], minlength=73) / np.maximum(np.bincount(month[ok], minlength=73), 1)
                for r in RULES:
                    idx, out = run_system(sg[r][0 if s > 0 else 1], s, o, h, l, c, atr, fcum, slm, tpm, hold, COST, WARM)
                    if len(idx):
                        parts[sys_id[(r, side, ename)]].append((day[idx], out, out - bm[month[idx]], np.full(len(idx), grp)))
        print(f'  {b}', flush=True)
    names = ['X', 'E', 'N', 'S', 'SE', 'X15', 'X35', 'N15', 'N35', 'S15', 'S35']
    M = {k: np.zeros((n_days, K)) for k in names}
    for k, p in enumerate(parts):
        if not p:
            continue
        d, r, ex, g = (np.concatenate(x) for x in zip(*p))
        n = np.bincount(d, minlength=n_days).astype(float)
        w = np.minimum(1.0, DAY_CAP / n[d])
        bc = lambda m, val: np.bincount(d[m], val[m], minlength=n_days)  # noqa: E731
        every, g0, g1 = np.ones(len(d), bool), g == 0, g == 1
        one = np.ones(len(d))
        M['X'][:, k], M['E'][:, k], M['N'][:, k] = bc(every, r * w), bc(every, ex * w), n
        M['S'][:, k], M['SE'][:, k] = bc(every, r), bc(every, ex)
        M['X15'][:, k], M['X35'][:, k] = bc(g0, r * w), bc(g1, r * w)
        M['N15'][:, k], M['N35'][:, k], M['S15'][:, k], M['S35'][:, k] = bc(g0, one), bc(g1, one), bc(g0, r), bc(g1, r)
    return M, len(coins)


# ---------------------------------------------------------------- inference
def block_weights(n, draws, rng):
    """draws x n matrix: how many times each day appears in a circular block bootstrap sample."""
    nb = int(np.ceil(n / BLOCK))
    W = np.zeros((draws, n))
    for lo in range(0, draws, 500):
        m = min(500, draws - lo)
        idx = (rng.integers(0, n, (m, nb))[:, :, None] + np.arange(BLOCK)[None, None, :]) % n
        flat = (np.arange(m)[:, None, None] * n + idx).ravel()
        W[lo:lo + m] = np.bincount(flat, minlength=m * n).reshape(m, n)
    return W


def block_p(x, rng):
    """One-sided p for mean(x) > 0."""
    W = block_weights(len(x), N_BOOT, rng)
    return float((((W @ x) / W.sum(1)) <= 0).mean())


def sharpe(x):
    return x.mean() / x.std(ddof=1) * np.sqrt(365) if x.std(ddof=1) > 0 else np.nan


def cells(M, k, mask, split_day):
    """Raw net R per trade in the four cells of a day mask."""
    out = []
    for per in (np.arange(len(mask)) < split_day, np.arange(len(mask)) >= split_day):
        for g in ('15', '35'):
            m = mask & per
            n = M['N' + g][m, k].sum()
            out.append(M['S' + g][m, k].sum() / n if n else np.nan)
    return out


def reality_check(M, valid, off, split_day, rng):
    print('\n=== H_W1 reality check: timing skill of single systems (daily EXCESS series) ===')
    K = len(SYSTEMS)
    slices = {'all': valid, 'off': valid & off}
    E = M['E'][valid]
    off_v = off[valid].astype(float)
    n_all, n_off = len(E), off_v.sum()
    W = block_weights(n_all, N_RC, rng)
    T, Tb, rows = [], [], []
    for name, wv, n in (('all', np.ones(n_all), n_all), ('off', off_v, n_off)):
        keep = wv > 0
        mu, se = E[keep].mean(0), E[keep].std(0, ddof=1) / np.sqrt(n)
        ntr = M['N'][slices[name]].sum(0)
        ok = (ntr >= MIN_TRADES) & (se > 0)
        Wm = W * wv[None, :]
        mb = (Wm @ E) / Wm.sum(1)[:, None]
        with np.errstate(divide='ignore', invalid='ignore'):
            t, tb = np.where(ok, mu / se, np.nan), np.where(ok[None, :], (mb - mu[None, :]) / se[None, :], -np.inf)
        T.append(t)
        Tb.append(tb)
        for k in range(K):
            m = slices[name]
            rows.append(dict(system='|'.join(SYSTEMS[k]), family=FAMILY[SYSTEMS[k][0]], slice=name, n=int(ntr[k]),
                             raw_R=M['S'][m, k].sum() / max(ntr[k], 1), excess_R=M['SE'][m, k].sum() / max(ntr[k], 1),
                             t=t[k], cells=cells(M, k, m, split_day)))
    T, Tb = np.concatenate(T), np.concatenate(Tb, axis=1)
    mx = Tb.max(1)
    res = pd.DataFrame(rows)
    res['p_nominal'] = [(Tb[:, i] >= T[i]).mean() if np.isfinite(T[i]) else np.nan for i in range(len(T))]
    res['p_adjusted'] = [(mx >= T[i]).mean() if np.isfinite(T[i]) else np.nan for i in range(len(T))]
    res['cells_positive'] = res.cells.apply(lambda x: bool(np.all(np.array(x) > 0)))
    res['pass'] = (res.p_adjusted < ALPHA) & res.cells_positive
    tested = res.t.notna().sum()
    print(f'  days: all={n_all}  off={int(n_off)}   pairs tested={tested} (of {len(res)}; the rest have < {MIN_TRADES} trades)')
    print(f'  critical t for adjusted p < {ALPHA}: {np.quantile(mx, 1 - ALPHA):.2f}   (5% level: {np.quantile(mx, 0.95):.2f})')
    print(f'  pairs with adjusted p < {ALPHA}: {(res.p_adjusted < ALPHA).sum()}   of which all four cells raw > 0: {res["pass"].sum()}')
    show = res.sort_values('t', ascending=False).head(25)
    print('  top 25 by t (cells = raw R per trade: 2020-23 15 / 35, 2024-25 15 / 35):')
    for _, r in show.iterrows():
        print(f'    {r.system:18s} {r.family} {r.slice:3s} n={r.n:6d}  raw={r.raw_R:+.3f}R  excess={r.excess_R:+.3f}R  t={r.t:+.2f}  '
              f'p_nom={r.p_nominal:.4f}  p_adj={r.p_adjusted:.3f}  cells=' + '/'.join(f'{x:+.2f}' for x in r.cells)
              + ('  PASS' if r['pass'] else ''))
    worst = res.sort_values('t').head(5)
    print('  bottom 5 by t: ' + '   '.join(f'{r.system} {r.slice} t={r.t:+.2f} raw={r.raw_R:+.3f}R' for _, r in worst.iterrows()))
    print(f'  -> H_W1 {"PASS" if res["pass"].any() else "FAIL"}')
    return res


def family_table(M, valid, off):
    print('\n=== descriptive: family x side x regime, pooled per trade (not a test) ===')
    for fam in 'MRP':
        for side in 'LS':
            ks = [k for k, s in enumerate(SYSTEMS) if FAMILY[s[0]] == fam and s[1] == side]
            line = []
            for lab, m in (('all', valid), ('off', valid & off), ('on', valid & ~off)):
                n = M['N'][m][:, ks].sum()
                line.append(f'{lab}: n={int(n):7d} raw={M["S"][m][:, ks].sum() / n:+.3f}R excess={M["SE"][m][:, ks].sum() / n:+.3f}R')
            print(f'  {fam} {"long " if side == "L" else "short"}  ' + '   '.join(line))


def adaptive(M, valid, split_day, rng):
    X, N = M['X'], M['N']
    months = pd.period_range(OOS_START, END - pd.Timedelta(days=1), freq='M')
    passed = {}
    for L in LOOKBACKS:
        print(f'\n=== H_W2 adaptive selection, lookback {L} months, monthly re-selection, top decile ===')
        pnl = np.full(len(X), np.nan)
        rand_sum, picks, rho, spread = np.zeros(N_RANDOM), [], [], []
        for m in months:
            d0, d1 = (m.start_time - START).days, (m.end_time.normalize() - START).days + 1
            lb0, lb1 = ((m.start_time - pd.DateOffset(months=L)) - START).days, d0 - 2
            win = X[lb0:lb1]
            elig = np.where((N[lb0:lb1] > 0).sum(0) >= MIN_DAYS)[0]
            sd = win[:, elig].std(0, ddof=1)
            t = np.where(sd > 0, win[:, elig].mean(0) / (sd / np.sqrt(len(win))), -np.inf)
            k = max(1, int(round(0.10 * len(elig))))
            order = elig[np.argsort(-t)]
            chosen = [j for j, tv in zip(order[:k], np.sort(t)[::-1][:k]) if tv > 0]
            nxt = X[d0:d1]
            pnl[d0:d1] = nxt[:, chosen].mean(1) if chosen else 0.0
            tot = nxt[:, elig].sum(0)
            for i in range(N_RANDOM):
                rand_sum[i] += tot[rng.choice(len(elig), k, replace=False)].mean()
            picks.append((m.year, [SYSTEMS[j] for j in chosen]))
            fut = M['E'][d0:d1][:, elig].mean(0)
            rk = pd.Series(t).rank().values
            rho.append(np.corrcoef(rk, pd.Series(fut).rank().values)[0, 1])
            spread.append(fut[np.argsort(-t)[:k]].mean() - fut[np.argsort(t)[:k]].mean())
        x = pnl[np.isfinite(pnl)]
        days = np.where(np.isfinite(pnl))[0]
        p = block_p(x, rng)
        rand = rand_sum / len(x)
        a, b = x[days < split_day], x[days >= split_day]
        ok = bool(x.mean() > 0 and p < ALPHA and a.mean() > 0 and b.mean() > 0 and x.mean() > np.quantile(rand, 0.95))
        print(f'  OOS days={len(x)}  mean={x.mean():+.4f} R/day  Sharpe={sharpe(x):+.2f}  p={p:.4f}  '
              f'2021-23 {a.mean():+.4f} (Sharpe {sharpe(a):+.2f})  2024-25 {b.mean():+.4f} (Sharpe {sharpe(b):+.2f})')
        print(f'  random same-size selection: median {np.median(rand):+.4f}  p95 {np.quantile(rand, 0.95):+.4f}  '
              f'ours beats {(x.mean() > rand).mean() * 100:.1f}%')
        yr = pd.Series(x, index=(START + pd.to_timedelta(days, unit='D'))).groupby(lambda z: z.year)
        print('  by year (mean R/day, Sharpe): ' + '  '.join(f'{y}: {g.mean():+.4f}/{sharpe(g.values):+.2f}' for y, g in yr))
        print(f'  months with nothing selected: {sum(1 for _, c in picks if not c)} of {len(picks)}')
        for y in sorted({y for y, _ in picks}):
            sel = [s for yy, c in picks if yy == y for s in c]
            if sel:
                mix = pd.Series([FAMILY[s[0]] + s[1] for s in sel]).value_counts(normalize=True)
                print(f'    {y} selected mix: ' + '  '.join(f'{i} {v * 100:.0f}%' for i, v in mix.items()))
        print(f'  descriptive skill persistence (EXCESS): mean rank corr {np.mean(rho):+.3f}; '
              f'top minus bottom decile next month {np.mean(spread):+.4f} R/day (t={np.mean(spread) / (np.std(spread, ddof=1) / np.sqrt(len(spread))):+.2f})')
        print(f'  -> H_W2 L={L} {"PASS" if ok else "FAIL"}')
        passed[L] = ok
    return passed


def composite(M, valid, off, split_day, rng):
    print('\n=== H_W3 reversion composite on OFF days (84 R-family systems, equal weight, raw net R) ===')
    day_idx = np.arange(len(valid))
    out = {}
    for fam in 'RMP':
        ks = [k for k, s in enumerate(SYSTEMS) if FAMILY[s[0]] == fam]
        for lab, m in (('off', valid & off), ('on', valid & ~off)):
            x = M['X'][m][:, ks].mean(1)
            d = day_idx[m]
            a, b = x[d < split_day], x[d >= split_day]
            g15, g35 = M['X15'][m][:, ks].mean(1).mean(), M['X35'][m][:, ks].mean(1).mean()
            e = M['E'][m][:, ks].mean(1).mean()
            out[(fam, lab)] = (x, a, b, g15, g35)
            tag = 'TEST' if (fam, lab) == ('R', 'off') else 'descriptive'
            print(f'  {fam} {lab:3s} days={len(x)}  mean={x.mean():+.4f} R/day  Sharpe={sharpe(x):+.2f}  2020-23 {a.mean():+.4f}  '
                  f'2024-25 {b.mean() if len(b) else np.nan:+.4f}  15 coins {g15:+.4f}  35 coins {g35:+.4f}  excess {e:+.4f}   [{tag}]')
    x, a, b, g15, g35 = out[('R', 'off')]
    p = block_p(x, rng)
    ok = bool(x.mean() > 0 and p < ALPHA and a.mean() > 0 and b.mean() > 0 and g15 > 0 and g35 > 0)
    print(f'  R off: block bootstrap p={p:.4f}')
    print(f'  -> H_W3 {"PASS" if ok else "FAIL"}')
    return ok


def main():
    selftest()
    rng = np.random.default_rng(SEED)
    M, n_coins = build()
    n_days = (END - START).days
    dates = START + pd.to_timedelta(np.arange(n_days), unit='D')
    ann = btc_ann30().shift(1).reindex(dates)
    valid = (np.arange(n_days) >= FIRST_DAY) & ann.notna().values
    off = (ann <= GATE).values
    split_day = (SPLIT - START).days
    tot = M['N'].sum()
    print(f'\ncoins={n_coins}  systems={len(SYSTEMS)}  trades={int(tot):,}  days={int(valid.sum())}  off days={int((valid & off).sum())}  '
          f'pooled raw R per trade={M["S"].sum() / tot:+.4f}')
    np.savez_compressed(os.path.join(CACHE, 'ta_library_W.npz'), systems=np.array(['|'.join(s) for s in SYSTEMS]),
                        valid=valid, off=off, **M)
    family_table(M, valid, off)
    res = reality_check(M, valid, off, split_day, rng)
    res.drop(columns='cells').assign(**{f'cell{i}': res.cells.apply(lambda x, i=i: x[i]) for i in range(4)}).to_csv(
        os.path.join(ROOT, 'scripts', 'ta_library_W_systems.csv'), index=False)
    w2 = adaptive(M, valid, split_day, rng)
    w3 = composite(M, valid, off, split_day, rng)
    print(f'\nSUMMARY: W1 {"PASS" if res["pass"].any() else "FAIL"}  '
          + '  '.join(f'W2 L={L} {"PASS" if v else "FAIL"}' for L, v in w2.items()) + f'  W3 {"PASS" if w3 else "FAIL"}')


if __name__ == '__main__':
    main()
