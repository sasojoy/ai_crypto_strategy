"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第十二輪 X", 2026-11-26).
The two pure-TA directions left untested after rounds 8-10: mechanical
chart-pattern recognition, and "several indicators agree" confluence.

  python scripts/prereg_ta_patterns.py 1h
  python scripts/prereg_ta_patterns.py 4h

As in rounds 8 / 10 (prereg_ta_library.py is frozen and reused): 50 coins,
DEV 2020-01 .. 2025-12, 2026 and the 54 new coins are NOT read, entry at
the close of the bar that completes the signal, stop first inside a bar,
0.14 % + funding, one position per system per coin, 1 R per trade, no cap.

PATTERNS (every level comes from swing points that were already confirmed)
  Swings: zigzag on highs / lows; a swing high is confirmed at the first
  close that is theta x ATR(14) below it (mirror for lows). Two scales,
  theta = 2 and 4. tol = 0.25 x theta x ATR at the signal bar. Long side
  (short side = the same code on the mirrored series):
    last swing is a LOW (lA; before it hA, lB, hB, lC, hC)
      dbl     |lA-lB| <= tol, hB > hA, close > hA                (double bottom)
      tpl     three lows within tol, |hA-hB| <= 2 tol, close > max(hA,hB)
      hs      lB < min(lA,lC) - tol, |lA-lC| <= 2 tol, |hA-hB| <= 2 tol,
              hC > max(hA,hB), close > neckline through hB,hA    (inverse H&S)
      msb     lA > lB + tol, hB > hA, lC > lB, close > hA         (1-2-3 / higher low)
      tri_a   |hA-hB| <= tol, lA > lB + tol, close > max(hA,hB)   (ascending triangle)
      tri_s   hA < hB - tol, lA > lB + tol, close > line(hB,hA)   (symmetrical triangle)
      wedge   hA < hB - tol, lA < lB - tol, highs falling faster than
              lows, close > line(hB,hA)                           (falling wedge)
      tl_brk  hA < hB - tol, close > line(hB,hA)                  (trendline break)
      rect    |hA-hB| <= tol, |lA-lB| <= tol, close > max(hA,hB)  (rectangle)
    last swing is a HIGH (hA; before it lA, hB, lB)
      tl_bnc  lA > lB + tol, low <= line(lB,lA) + tol/2, close above the
              line and above the open                             (trendline bounce)
      retest  hA > hB + tol, lA < hB, low <= hB + tol/2, close > hB and
              above the open                                      (breakout retest)
    Each swing configuration fires a pattern at most once.
    flag    the highest high of the last 20 bars is 5..20 bars old, the
            12 bars into it rose >= 5 ATR, the pullback since kept above
            half of that pole, close > that high                  (bull flag)
  Candles at a 24-bar extreme (no swing logic): star (morning / evening),
  soldiers (three white soldiers / black crows, continuation), harami,
  pierce (piercing line / dark cloud).
  Exits: the library's A / B / C for every rule, plus for the 23 geometric
  rules the classic exit P: stop at the pattern's invalidation level
  (distance clipped to 1..4 ATR), target = measured move (clipped to
  1..4 x the stop distance), 48 hours at most.

CONFLUENCE (round-8 rule library; kinds group near-duplicates)
  momentum kinds: breakout, MA cross, trend flip, MACD, momentum, volume
  reversion kinds: band, oscillator, sweep, candle, divergence, streak
    M2 M3 M4    >= K momentum kinds fired on the same side within 3 bars
    R2 R3 R4    >= K reversion kinds within 3 bars
    RM1 RM2 RM3 >= K reversion kinds within 12 bars and a momentum signal now
    ...t        the same with the trend filter (EMA50 vs EMA200 and price vs EMA200)
  Exits A / B / C.

Hypotheses, Bonferroni alpha = 0.05 / 4 = 0.0125, criteria as rounds 8 / 10
(reality check on daily series over (system, all days / OFF days) pairs
with >= 300 trades; EXCESS R for exits A / B / C, raw R for exit P; pass =
adjusted p < 0.0125 and raw R per trade > 0 in all four cells):
  H_X1 patterns 1H   H_X2 patterns 4H   H_X3 confluence 1H   H_X4 confluence 4H
Printed, never gating: family tables, raw R by number of agreeing kinds.
Nothing is re-tuned; run once per bar size.
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

MODE = sys.argv[1] if len(sys.argv) > 1 else ''
CHECK = len(sys.argv) > 2 and sys.argv[2] == 'check'     # code check only: selftest and signal counts, no result
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_library as T  # noqa: E402
import prereg_ta_granularity as Z  # noqa: E402

T.ALPHA = 0.05 / 4
SEED = 20261130
THETAS = (2.0, 4.0)
GEO = ['dbl', 'tpl', 'hs', 'msb', 'tri_a', 'tri_s', 'wedge', 'tl_brk', 'rect', 'tl_bnc', 'retest']
DBL, TPL, HS, MSB, TRI_A, TRI_S, WEDGE, TL_BRK, RECT, TL_BNC, RETEST = range(11)
GEO_RULES = [f'{g}{int(th)}' for g in GEO for th in THETAS] + ['flag']
CANDLE = ['star', 'soldiers', 'harami', 'pierce']
CONF = [f'{f}{k}{t}' for f, ks in (('M', (2, 3, 4)), ('R', (2, 3, 4)), ('RM', (1, 2, 3))) for k in ks for t in ('', 't')]
FAMILY = {**{r: 'G' for r in GEO_RULES}, **{r: 'K' for r in CANDLE}, **{r: 'C' for r in CONF}}
EXITS = {'1h': T.EXITS, '4h': Z.SPEC['4h'][1]}
HOLD_P = {'1h': 48, '4h': 12}
KIND_M = {'breakout': ['don24', 'don72', 'don168', 'pdh', 'orb', 'inside'], 'ma': ['ema9x21', 'ema20x50', 'ema50x200'],
          'trend': ['supertrend', 'kumo', 'adx'], 'macd': ['macd', 'macd0'], 'momentum': ['rsi70', 'mom24z', 'bigbar'], 'volume': ['volbrk']}
KIND_R = {'band': ['bb2', 'bb3', 'stretch', 'vwap'], 'oscillator': ['rsi2', 'rsi30', 'rsi30up', 'stoch'], 'sweep': ['sweep24', 'sweep72'],
          'candle': ['hammer', 'engulf'], 'divergence': ['diverg'], 'streak': ['down4']}
NAMES = ['E', 'N', 'S', 'SE', 'N15', 'N35', 'S15', 'S35']


def systems(mode):
    ex = [e[0] for e in EXITS[mode]]
    return ([(r, s, e) for r in GEO_RULES for s in 'LS' for e in ex + ['P']]
            + [(r, s, e) for r in CANDLE + CONF for s in 'LS' for e in ex])


# ---------------------------------------------------------------- kernels
@njit(cache=True)
def zigzag(h, l, c, atr, theta):
    """Alternating swing points: type (+1 high, -1 low), price, bar of the extreme, bar of confirmation."""
    n = len(c)
    typ, px = np.zeros(n, np.int8), np.zeros(n)
    pi, pc = np.zeros(n, np.int64), np.zeros(n, np.int64)
    m, d, started = 0, 0, False
    hi, hi_i, lo, lo_i = 0.0, 0, 0.0, 0
    for t in range(n):
        a = atr[t]
        if not (a > 0.0):
            continue
        if not started:
            hi, hi_i, lo, lo_i, started = h[t], t, l[t], t, True
            continue
        if d >= 0 and h[t] > hi:
            hi, hi_i = h[t], t
        if d <= 0 and l[t] < lo:
            lo, lo_i = l[t], t
        if d >= 0 and c[t] <= hi - theta * a:
            typ[m], px[m], pi[m], pc[m] = 1, hi, hi_i, t
            m, d = m + 1, -1
            lo, lo_i = l[t], t
            for j in range(hi_i + 1, t):
                if l[j] < lo:
                    lo, lo_i = l[j], j
        elif d <= 0 and c[t] >= lo + theta * a:
            typ[m], px[m], pi[m], pc[m] = -1, lo, lo_i, t
            m, d = m + 1, 1
            hi, hi_i = h[t], t
            for j in range(lo_i + 1, t):
                if h[j] > hi:
                    hi, hi_i = h[j], j
    return typ[:m], px[:m], pi[:m], pc[:m]


@njit(cache=True)
def geo_long(o, h, l, c, atr, theta):
    """Long-side geometric patterns: signal, invalidation level and measured move per bar."""
    n = len(c)
    sig = np.zeros((11, n), np.bool_)
    stop, move = np.full((11, n), np.nan), np.full((11, n), np.nan)
    typ, px, pi, pc = zigzag(h, l, c, atr, theta)
    m = len(typ)
    done = np.full(11, -1)
    k = 0
    for t in range(n):
        while k < m and pc[k] <= t:
            k += 1
        a = atr[t]
        if k < 6 or not (a > 0.0):
            continue
        tol = 0.25 * theta * a
        p = k - 1
        ct = c[t]
        if typ[p] == -1:
            lA, iLA, hA, iHA = px[p], pi[p], px[p - 1], pi[p - 1]
            lB, iLB, hB, iHB = px[p - 2], pi[p - 2], px[p - 3], pi[p - 3]
            lC, hC = px[p - 4], px[p - 5]
            up = hA + (hA - hB) / (iHA - iHB) * (t - iHA)
            top, low2 = max(hA, hB), min(lA, lB)
            if done[DBL] != k and abs(lA - lB) <= tol and hB > hA and ct > hA:
                sig[DBL, t], stop[DBL, t], move[DBL, t], done[DBL] = True, low2, hA - low2, k
            if (done[TPL] != k and abs(lA - lB) <= tol and abs(lB - lC) <= tol and abs(lA - lC) <= tol
                    and abs(hA - hB) <= 2 * tol and ct > top):
                low3 = min(low2, lC)
                sig[TPL, t], stop[TPL, t], move[TPL, t], done[TPL] = True, low3, top - low3, k
            if (done[HS] != k and lB < min(lA, lC) - tol and abs(lA - lC) <= 2 * tol and abs(hA - hB) <= 2 * tol
                    and hC > top and ct > up):
                sig[HS, t], stop[HS, t], move[HS, t], done[HS] = True, lA, up - lB, k
            if done[MSB] != k and lA > lB + tol and hB > hA and lC > lB and ct > hA:
                sig[MSB, t], stop[MSB, t], move[MSB, t], done[MSB] = True, lA, hA - lB, k
            if done[TRI_A] != k and abs(hA - hB) <= tol and lA > lB + tol and ct > top:
                sig[TRI_A, t], stop[TRI_A, t], move[TRI_A, t], done[TRI_A] = True, lA, top - lB, k
            if done[TRI_S] != k and hA < hB - tol and lA > lB + tol and ct > up:
                sig[TRI_S, t], stop[TRI_S, t], move[TRI_S, t], done[TRI_S] = True, lA, hB - lB, k
            if (done[WEDGE] != k and hA < hB - tol and lA < lB - tol
                    and (hB - hA) / (iHA - iHB) > (lB - lA) / (iLA - iLB) and ct > up):
                sig[WEDGE, t], stop[WEDGE, t], move[WEDGE, t], done[WEDGE] = True, lA, hB - lB, k
            if done[TL_BRK] != k and hA < hB - tol and ct > up:
                sig[TL_BRK, t], stop[TL_BRK, t], move[TL_BRK, t], done[TL_BRK] = True, lA, hA - lA, k
            if done[RECT] != k and abs(hA - hB) <= tol and abs(lA - lB) <= tol and ct > top:
                sig[RECT, t], stop[RECT, t], move[RECT, t], done[RECT] = True, (top + low2) / 2, top - low2, k
        else:
            hA, lA, iLA = px[p], px[p - 1], pi[p - 1]
            hB, lB, iLB = px[p - 2], px[p - 3], pi[p - 3]
            green = ct > o[t]
            if done[TL_BNC] != k and lA > lB + tol:
                sup = lA + (lA - lB) / (iLA - iLB) * (t - iLA)
                if l[t] <= sup + 0.5 * tol and ct > sup and green:
                    sig[TL_BNC, t], stop[TL_BNC, t], move[TL_BNC, t], done[TL_BNC] = True, sup - 2 * tol, hA - ct, k
            if done[RETEST] != k and hA > hB + tol and lA < hB and l[t] <= hB + 0.5 * tol and ct > hB and green:
                sig[RETEST, t], stop[RETEST, t], move[RETEST, t], done[RETEST] = True, hB - 2 * tol, hA - ct, k
    return sig, stop, move


@njit(cache=True)
def flag_long(o, h, l, c, atr):
    n = len(c)
    sig, stop, move = np.zeros(n, np.bool_), np.full(n, np.nan), np.full(n, np.nan)
    for t in range(40, n):
        ti = t - 20
        for j in range(t - 20, t):
            if h[j] > h[ti]:
                ti = j
        if t - ti < 5:
            continue
        a = atr[ti]
        if not (a > 0.0):
            continue
        base = l[ti]
        for j in range(ti - 12, ti):
            if l[j] < base:
                base = l[j]
        pole = h[ti] - base
        if pole < 5.0 * a:
            continue
        fl = l[ti + 1]
        for j in range(ti + 1, t):
            if l[j] < fl:
                fl = l[j]
        if fl >= h[ti] - 0.5 * pole and c[t] > h[ti]:
            sig[t], stop[t], move[t] = True, fl, pole
    return sig, stop, move


@njit(cache=True)
def run_levels(sig, s, o, h, l, c, atr, stop_px, move, fcum, hold, cost, first):
    """Classic exit: stop at the pattern level (1..4 ATR away), target = measured move (1..4 x the stop distance)."""
    n = len(c)
    idx, out, m, busy = np.empty(n, np.int64), np.empty(n, np.float64), 0, -1
    for i in range(first, n - hold):
        if (not sig[i]) or i <= busy:
            continue
        a = atr[i]
        if not (a > 0.0):
            continue
        entry = c[i]
        d = s * (entry - stop_px[i])
        if not (d > a):
            d = a
        if d > 4.0 * a:
            d = 4.0 * a
        g = move[i]
        if not (g > d):
            g = d
        if g > 4.0 * d:
            g = 4.0 * d
        sl, tp = entry - s * d, entry + s * g
        j_exit, px, paid = i + hold, c[i + hold], fcum[i + hold] - fcum[i]
        for j in range(i + 1, i + hold + 1):
            if s > 0:
                if l[j] <= sl:
                    px, j_exit, paid = min(sl, o[j]), j, fcum[j - 1] - fcum[i]
                    break
                if h[j] >= tp:
                    px, j_exit, paid = tp, j, fcum[j - 1] - fcum[i]
                    break
            else:
                if h[j] >= sl:
                    px, j_exit, paid = max(sl, o[j]), j, fcum[j - 1] - fcum[i]
                    break
                if l[j] <= tp:
                    px, j_exit, paid = tp, j, fcum[j - 1] - fcum[i]
                    break
        idx[m], out[m], m, busy = i, (s * (px - entry) / entry - cost - s * paid) / (d / entry), m + 1, j_exit
    return idx[:m], out[:m]


# ---------------------------------------------------------------- signals
def lag(x, k):
    return np.concatenate([np.zeros(k, bool), x[:-k]])


def candles(df):
    o, h, l, c = (df[k] for k in ('open', 'high', 'low', 'close'))
    atr = T.compute_atr(df)
    body, rng = c - o, h - l
    lo24, hi24 = l.rolling(24).min(), h.rolling(24).max()
    at_low, at_high = np.minimum(l, l.shift(1)) <= lo24, np.maximum(h, h.shift(1)) >= hi24
    S = {}
    b2, mid2, a3 = body.shift(2), (o.shift(2) + c.shift(2)) / 2, atr.shift(3)
    small = body.shift(1).abs() <= 0.3 * b2.abs()
    S['star'] = ((b2 <= -0.75 * a3) & small & (body > 0) & (c > mid2) & at_low,
                 (b2 >= 0.75 * a3) & small & (body < 0) & (c < mid2) & at_high)
    a1 = atr.shift(1)
    su = ((body >= 0.5 * a1) & ((h - c) <= rng / 3) & (c > c.shift(1))).values
    sd = ((-body >= 0.5 * a1) & ((c - l) <= rng / 3) & (c < c.shift(1))).values
    S['soldiers'] = (su & lag(su, 1) & lag(su, 2) & ~lag(su, 3), sd & lag(sd, 1) & lag(sd, 2) & ~lag(sd, 3))
    b1, o1, c1, a2 = body.shift(1), o.shift(1), c.shift(1), atr.shift(2)
    S['harami'] = ((b1 <= -a2) & (body > 0) & (o >= c1) & (c <= o1) & (l.shift(1) <= lo24.shift(1)),
                   (b1 >= a2) & (body < 0) & (o <= c1) & (c >= o1) & (h.shift(1) >= hi24.shift(1)))
    mid1 = (o1 + c1) / 2
    S['pierce'] = ((b1 <= -0.75 * a2) & (body > 0) & (c > mid1) & (c < o1) & at_low,
                   (b1 >= 0.75 * a2) & (body < 0) & (c < mid1) & (c > o1) & at_high)
    return {k: (np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)) for k, (a, b) in S.items()}


def confluence(df):
    """Confluence entries and, for the descriptive table, the momentum / reversion kind counts per bar."""
    sg = T.signals(df)
    c = df['close']
    e50, e200 = c.ewm(span=50, adjust=False).mean(), c.ewm(span=200, adjust=False).mean()
    trend = (((e50 > e200) & (c > e200)).values, ((e50 < e200) & (c < e200)).values)
    within = lambda x, w: pd.Series(x.astype(float)).rolling(w, min_periods=1).max().values > 0  # noqa: E731
    prev = lambda s: np.concatenate([[0], s[:-1]])  # noqa: E731
    res, score = {}, {}
    for side in (0, 1):
        km = [np.logical_or.reduce([sg[r][side] for r in rules]) for rules in KIND_M.values()]
        kr = [np.logical_or.reduce([sg[r][side] for r in rules]) for rules in KIND_R.values()]
        s_m = sum(within(k, 3).astype(int) for k in km)
        s_r = sum(within(k, 3).astype(int) for k in kr)
        s_r12 = sum(within(k, 12).astype(int) for k in kr)
        ev_m = np.logical_or.reduce(km)
        for K in (2, 3, 4):
            res[(f'M{K}', side)] = (s_m >= K) & (prev(s_m) < K)
            res[(f'R{K}', side)] = (s_r >= K) & (prev(s_r) < K)
        for K in (1, 2, 3):
            res[(f'RM{K}', side)] = (s_r12 >= K) & ev_m
        score[side] = (s_m, s_r, ev_m, np.logical_or.reduce(kr))
    out = {}
    for name in sorted({n for n, _ in res}):
        out[name] = (res[(name, 0)], res[(name, 1)])
        out[name + 't'] = (res[(name, 0)] & trend[0], res[(name, 1)] & trend[1])
    return out, score


def entry_signals(df, o, h, l, c, atr):
    """rule -> {'L' / 'S': (signal, stop level or None, measured move or None)} and the confluence scores."""
    out = {}
    for th in THETAS:
        sl, stl, mvl = geo_long(o, h, l, c, atr, th)
        ss, sts, mvs = geo_long(-o, -l, -h, -c, atr, th)
        for g, name in enumerate(GEO):
            out[f'{name}{int(th)}'] = {'L': (sl[g], stl[g], mvl[g]), 'S': (ss[g], -sts[g], mvs[g])}
    fl, fs = flag_long(o, h, l, c, atr), flag_long(-o, -l, -h, -c, atr)
    out['flag'] = {'L': fl, 'S': (fs[0], -fs[1], fs[2])}
    for name, (a, b) in candles(df).items():
        out[name] = {'L': (a, None, None), 'S': (b, None, None)}
    conf, score = confluence(df)
    for name, (a, b) in conf.items():
        out[name] = {'L': (a, None, None), 'S': (b, None, None)}
    return out, score


# ---------------------------------------------------------------- data / build
def coin_frame(b, mode):
    if mode == '1h':
        df, ts, a, atr, fcum = T.frame(b)
        return df, a, atr, fcum, pd.DatetimeIndex(ts) + pd.Timedelta(hours=1)
    df, _ = Z.bars(b, '4h')
    a = {k: np.ascontiguousarray(df[k].values, dtype=np.float64) for k in ('open', 'high', 'low', 'close')}
    atr = np.ascontiguousarray(T.compute_atr(df).values, dtype=np.float64)
    close_t = pd.DatetimeIndex(df.timestamp.values.astype('datetime64[ns]')) + Z.SPEC['4h'][0]
    return df, a, atr, Z.funding_cum(b, close_t.values), close_t


def selftest(mode):
    """Code checks only: classic-exit kernel against the registered kernel, and no look-ahead in any signal."""
    rng = np.random.default_rng(2)
    df, a, atr, fcum, _ = coin_frame('ETH', mode)
    o, h, l, c = a['open'], a['high'], a['low'], a['close']
    _, slm, tpm, hold = EXITS[mode][0]
    sig = rng.random(len(c)) < 0.02
    for s in (1, -1):
        x = run_levels(sig, s, o, h, l, c, atr, c - s * slm * atr, tpm * atr, fcum, hold, T.COST, T.WARM)
        y = T.run_system(sig, s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
        assert np.array_equal(x[0], y[0]) and np.allclose(x[1], y[1], atol=1e-9)
    full, fscore = entry_signals(df, o, h, l, c, atr)
    assert set(full) == set(GEO_RULES + CANDLE + CONF)
    for t in rng.integers(3000, len(df) - 1, 8):
        t = int(t)
        part, pscore = entry_signals(df.iloc[:t + 1], o[:t + 1], h[:t + 1], l[:t + 1], c[:t + 1], atr[:t + 1])
        for r in full:
            for side in 'LS':
                f, p = full[r][side], part[r][side]
                assert f[0][t] == p[0][t], f'look-ahead in {r} {side} at bar {t}'
                if f[0][t] and f[1] is not None:
                    assert f[1][t] == p[1][t] and f[2][t] == p[2][t], f'look-ahead in the levels of {r} {side}'
        for side in (0, 1):
            assert all(fscore[side][k][t] == pscore[side][k][t] for k in range(4))
    print('selftest ok: classic-exit kernel matches the registered kernel; signals and levels unchanged when the future is removed', flush=True)
    print('  signal counts on ETH (long / short): ' + '  '.join(f'{r} {int(full[r]["L"][0].sum())}/{int(full[r]["S"][0].sum())}' for r in full), flush=True)


def build(mode):
    exits, SYS = EXITS[mode], systems(mode)
    sid = {s: k for k, s in enumerate(SYS)}
    basket = set(T.ORIGINAL + T.MAJORS)
    n_days = (T.END - T.START).days
    M = {k: np.zeros((n_days, len(SYS))) for k in NAMES}
    dose = {}                                                # (family, side, count) -> [sum R, n] with exit A at signal bars
    for b in T.universe():
        df, a, atr, fcum, close_t = coin_frame(b, mode)
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        sg, score = entry_signals(df, o, h, l, c, atr)
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        month = ((close_t.year - T.START.year) * 12 + close_t.month - 1).values
        g = '15' if b in basket else '35'

        def add(key, idx, out, ex):
            k, d = sid[key], day[idx]
            rs, ns = np.bincount(d, out, minlength=n_days), np.bincount(d, minlength=n_days)
            M['S'][:, k] += rs
            M['SE'][:, k] += np.bincount(d, ex, minlength=n_days)
            M['N'][:, k] += ns
            M['S' + g][:, k] += rs
            M['N' + g][:, k] += ns

        for side, s in (('L', 1), ('S', -1)):
            for ename, slm, tpm, hold in exits:
                bench = T.bench_all(s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
                ok = np.isfinite(bench)
                bm = np.bincount(month[ok], bench[ok], minlength=73) / np.maximum(np.bincount(month[ok], minlength=73), 1)
                for r in sg:
                    idx, out = T.run_system(sg[r][side][0], s, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, T.WARM)
                    if len(idx):
                        add((r, side, ename), idx, out, out - bm[month[idx]])
                if ename == 'A':
                    sm, sr, evm, evr = score[0 if s > 0 else 1]
                    for fam, cnt, ev in (('M', sm, evm), ('R', sr, evr)):
                        m = ev & ok
                        for kk in range(1, 6):
                            mm = m & ((cnt == kk) if kk < 5 else (cnt >= 5))
                            acc = dose.setdefault((fam, side, kk), [0.0, 0, 0.0])
                            acc[0] += bench[mm].sum()
                            acc[1] += int(mm.sum())
                            acc[2] += (bench[mm] - bm[month[mm]]).sum()
            for r in GEO_RULES:
                sig, st, mv = sg[r][side]
                idx, out = run_levels(sig, s, o, h, l, c, atr, st, mv, fcum, HOLD_P[mode], T.COST, T.WARM)
                if len(idx):
                    add((r, side, 'P'), idx, out, out)
        print(f'  {b}', flush=True)
    M['E'] = M['SE']
    return M, SYS, dose


# ---------------------------------------------------------------- report
def table(label, M, SYS, cols, valid):
    print(f'\n=== descriptive: {label}, pooled per trade (not a test) ===')
    fams = sorted({(FAMILY[SYS[k][0]], SYS[k][1], SYS[k][2]) for k in cols})
    for fam, side, ex in fams:
        ks = [k for k in cols if (FAMILY[SYS[k][0]], SYS[k][1], SYS[k][2]) == (fam, side, ex)]
        n = M['N'][valid][:, ks].sum()
        if n:
            print(f'  {fam} {"long " if side == "L" else "short"} exit {ex}: n={int(n):7d}  raw={M["S"][valid][:, ks].sum() / n:+.3f}R  '
                  f'excess={M["SE"][valid][:, ks].sum() / n:+.3f}R')


def check(label, M, SYS, cols, valid, off, split_day, rng, mode):
    print(f'\n################ {label} ################')
    sub = {k: v[:, cols] for k, v in M.items()}
    T.SYSTEMS, T.FAMILY = [SYS[k] for k in cols], FAMILY
    table(label, M, SYS, cols, valid)
    res = T.reality_check(sub, valid, off, split_day, rng)
    a = res[(res.slice == 'all') & (res.n > 0)]
    best = a.sort_values('raw_R', ascending=False).head(8)
    print('  best raw R per trade (all days): ' + '   '.join(
        f'{r.system} n={r.n} raw={r.raw_R:+.3f} ex={r.excess_R:+.3f} cells=' + '/'.join(f'{x:+.2f}' for x in r.cells) for r in best.itertuples()))
    big = a[a.n >= T.MIN_TRADES]
    print(f'  systems with trades: {len(a)}; with >= {T.MIN_TRADES} trades: {len(big)}, of which raw R > 0: {int((big.raw_R > 0).sum())}, '
          f'four cells > 0: {int(big.cells_positive.sum())}; median raw {big.raw_R.median():+.4f}  median excess (exit P = raw) {big.excess_R.median():+.4f}')
    res.drop(columns='cells').assign(**{f'cell{i}': res.cells.apply(lambda x, i=i: x[i]) for i in range(4)}).to_csv(
        os.path.join(T.ROOT, 'scripts', f'ta_patterns_X_{mode}_{label.split()[0]}.csv'), index=False)
    return bool(res['pass'].any())


def main():
    assert MODE in EXITS, 'usage: prereg_ta_patterns.py 1h|4h'
    selftest(MODE)
    if CHECK:
        return
    rng = np.random.default_rng(SEED + (0 if MODE == '1h' else 1))
    M, SYS, dose = build(MODE)
    n_days = (T.END - T.START).days
    dates = T.START + pd.to_timedelta(np.arange(n_days), unit='D')
    ann = T.btc_ann30().shift(1).reindex(dates)
    first = int(np.argmax(M['N'].sum(1) > 0))
    valid = (np.arange(n_days) >= first) & ann.notna().values
    off = (ann <= T.GATE).values
    split_day = (T.SPLIT - T.START).days
    tot = M['N'].sum()
    print(f'\n[{MODE}] systems={len(SYS)}  with trades={int((M["N"].sum(0) > 0).sum())}  trades={int(tot):,}  days={int(valid.sum())}  '
          f'off days={int((valid & off).sum())}  pooled raw R per trade={M["S"].sum() / tot:+.4f}')
    pat = [k for k, s in enumerate(SYS) if FAMILY[s[0]] in 'GK']
    con = [k for k, s in enumerate(SYS) if FAMILY[s[0]] == 'C']
    names = ('X1', 'X3') if MODE == '1h' else ('X2', 'X4')
    p1 = check(f'{names[0]} patterns {MODE}', M, SYS, pat, valid, off, split_day, rng, MODE)
    p2 = check(f'{names[1]} confluence {MODE}', M, SYS, con, valid, off, split_day, rng, MODE)
    print('\n=== descriptive: exit A entered at every signal bar, by number of agreeing kinds within 3 bars (not a test) ===')
    for fam in 'MR':
        for side in 'LS':
            print(f'  {fam} {"long " if side == "L" else "short"} ' + '   '.join(
                f'{kk}{"+" if kk == 5 else ""}: n={dose[(fam, side, kk)][1]} raw={dose[(fam, side, kk)][0] / max(dose[(fam, side, kk)][1], 1):+.3f} '
                f'ex={dose[(fam, side, kk)][2] / max(dose[(fam, side, kk)][1], 1):+.3f}' for kk in range(1, 6)))
    print(f'\nSUMMARY [{MODE}]: {names[0]} patterns {"PASS" if p1 else "FAIL"}   {names[1]} confluence {"PASS" if p2 else "FAIL"}')


if __name__ == '__main__':
    main()
