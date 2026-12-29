"""
PRE-REGISTERED TEST (RESEARCH_FINDINGS.md "第十四輪 EX", 2026-11-27).
The user's objection to rounds 8-13: the entry and exit conditions may be
the problem. Every rule so far was entered at the signal-bar close and left
by fixed ATR multiples. Here every entry rule of rounds 8 and 12 is run
through a grid of 3 entry methods x 8 exit methods.

  python scripts/prereg_ta_mechanics.py 1h|4h [check]

Same as before: 50 coins, DEV 2020-01 .. 2025-12, 2026 and the 54 new coins
are NOT read; signals, costs and funding from the frozen libraries; one
position (or one pending order) per system per coin; ATR = ATR(14) of the
signal bar. EVERY trade has the same size: a move of 2 ATR = 1 unit, so
"R" below is net return / (2 ATR / entry price) for all exits (for exits A
and B this is the old R; old exit-C numbers are 2/3 of the ones here).

RULES: 36 indicator rules (round 8), 23 geometric patterns and 4 candle
combinations (round 12), 18 confluence rules (round 12) = 81, long and short.

ENTRY (order placed at the close of the signal bar i)
  M  market at that close (the method of all earlier rounds), cost 0.14 %
  L  pullback limit 0.5 ATR better than the close, alive for 3 bars; filled
     at the limit only when a bar trades THROUGH it by 2 bp; entry is maker:
     cost 0.09 % round trip (0.02 + 0.07, as in the 2026-10-17 maker test)
  S  confirmation stop 0.1 ATR beyond the signal bar's high (long) / low
     (short), alive for 3 bars; filled at the level, or at the open of a bar
     that opens beyond it; cost 0.14 %
EXIT (levels measured from the fill price; hours for 1H bars / 4H bars)
  A  stop 2 ATR, target 4 ATR, 48 h          B  stop 2, target 2, 24 h
  C  stop 3, no target, 12 h                 T  stop 1, target 3, 48 h
  W  stop 3, target 1.5, 48 h
  R  chandelier: stop 2 ATR, then never below (best price since entry -
     3 ATR), no target, 48 h
  E  as A, and the stop moves to the entry price once a bar closes 1.5 ATR
     in favour
  D  structure: disaster stop 3 ATR, then never below the lowest low of the
     last 6 bars (short: highest high), no target, 48 h
FILL ASSUMPTIONS: stop before target inside a bar; a bar that opens beyond
a stop fills at the open. In the bar that fills a resting order: L - a
touch of the stop counts (it comes after the fill), a touch of the target
does not (it may have come first); S - a touch of the stop counts as a
loss even though it may have come first, the target counts only when the
stop was not touched. Trailing levels move at bar closes only. Every booked
price is one that traded after the order existed.

EXCESS R = R minus the mean R of placing the SAME order at every bar of the
same coin, side, entry, exit and calendar month.

HYPOTHESES, Bonferroni alpha = 0.05 / 6; each is the round-8 reality check
(daily EXCESS series, all days and OFF days, >= 300 trades, 5-day blocks,
5,000 draws); pass = adjusted p < alpha and raw R per trade > 0 in all four
cells (2020-23 / 2024-25 x 15 basket / 35 other coins):
  EX1 / EX2  single systems (rule x side x entry x exit), 1H / 4H
  EX3 / EX4  pooled portfolios: all rules of a family (M R P G K C) x side x
             entry x exit traded together, 1H / 4H
  EX5 / EX6  walk-forward choice of the mechanics per rule and side, 1H / 4H:
             each month from 2021-03 use the entry x exit with the best raw
             R per trade over the previous 12 months (>= 30 trades, entries
             up to 4 days before the month); flat when that best is <= 0
SECONDARY ANALYSIS (registered, explains but does not gate a strategy): does
the entry / exit method change what the signals are worth? All rules pooled
by side; for each of the 23 other methods, excess R per trade minus that of
M-A. Joint 5-day block bootstrap over the 46 differences (studentised
maximum, one-sided). "The method matters" = adjusted p < 0.05 and the
difference > 0 in 2020-23, 2024-25, the 15 coins and the 35 coins.
Printed, never gating: the family x side x mechanics table, fill rates, what
the walk-forward chose, persistence. Nothing is re-tuned; run once per bar size.
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

MODE = sys.argv[1] if len(sys.argv) > 1 else ''
CHECK = len(sys.argv) > 2 and sys.argv[2] == 'check'     # code check only: selftest, no result
DRY = len(sys.argv) > 2 and sys.argv[2] == 'dry'         # code test of the whole report: 6 coins, every signal replaced by random bars
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prereg_ta_library as T  # noqa: E402
import prereg_ta_patterns as X  # noqa: E402

LIB_FAMILY = dict(T.FAMILY)                               # taken before anything patches the library globals
T.ALPHA = 0.05 / 6
SEED = 20261202
ENTRIES = ['M', 'L', 'S']
EXIT_NAMES = ['A', 'B', 'C', 'T', 'W', 'R', 'E', 'D']
XA, XB, XC, XT, XW, XR, XE, XD = range(8)
SLM = np.array([2.0, 2.0, 3.0, 1.0, 3.0, 2.0, 2.0, 3.0])
TPM = np.array([4.0, 2.0, 0.0, 3.0, 1.5, 0.0, 4.0, 0.0])
HOLD = {'1h': np.array([48, 24, 12, 48, 48, 48, 48, 48]), '4h': np.array([12, 6, 3, 12, 12, 12, 12, 12])}
ORDER_BARS, LIM_K, THROUGH, STP_K, TRAIL, BE_TRIG, STRUCT = 3, 0.5, 0.0002, 0.1, 3.0, 1.5, 6
COST_T, COST_M = T.COST, 0.0009
MECHS = [f'{e}-{x}' for e in ENTRIES for x in EXIT_NAMES]
RULES = T.RULES + X.GEO_RULES + X.CANDLE + X.CONF
FAMILY = {**LIB_FAMILY, **X.FAMILY}
FAMS = ['M', 'R', 'P', 'G', 'K', 'C']
PS = [(f, side, m) for f in FAMS for side in 'LS' for m in MECHS]      # pooled portfolios: family x side x mechanics
PID = {p: k for k, p in enumerate(PS)}
LOOKBACK, MIN_LB = 12, 30
# round 8 / 10 / 12 results that entry M with exits A must reproduce: rule, side, n, raw R
REF = {'4h': [('diverg', 'L', 3140, 0.0855), ('tl_brk4', 'L', 2616, 0.1010), ('tl_brk4', 'S', 2293, 0.1302)],
       '1h': [('tl_brk4', 'S', 9360, 0.0662), ('dbl4', 'S', 2215, 0.0968), ('rect4', 'S', 991, 0.1502)]}


# ---------------------------------------------------------------- kernels
@njit(cache=True)
def trade(i, s, em, xm, o, h, l, c, a, fcum, ll, hh, hold):
    """One order placed at the close of bar i -> (R, fill bar or -1, last bar on which the system is busy)."""
    if em == 0:
        e, jf, cost, fref = c[i], i, COST_T, i
    else:
        jf = -1
        if em == 1:
            e, cost = c[i] - s * LIM_K * a, COST_M
            thr = e * (1.0 - s * THROUGH)
            for j in range(i + 1, i + ORDER_BARS + 1):
                if (s > 0 and l[j] < thr) or (s < 0 and h[j] > thr):
                    jf = j
                    break
        else:
            e, cost = (h[i] if s > 0 else l[i]) + s * STP_K * a, COST_T
            for j in range(i + 1, i + ORDER_BARS + 1):
                if (s > 0 and h[j] >= e) or (s < 0 and l[j] <= e):
                    jf = j
                    if s * (o[j] - e) > 0.0:
                        e = o[j]
                    break
        if jf < 0:
            return np.nan, -1, i + ORDER_BARS
        fref = jf - 1
    unit = 2.0 * a / e
    stop, tpm = e - s * SLM[xm] * a, TPM[xm]
    tp = e + s * tpm * a
    best = e
    if em != 0:                                              # the bar that filled the resting order
        lo, hi = (l[jf], h[jf]) if s > 0 else (h[jf], l[jf])
        if s * (lo - stop) <= 0.0:
            px = stop
            if em == 1 and s * (o[jf] - stop) < 0.0:
                px = o[jf]
            return (s * (px - e) / e - cost) / unit, jf, jf
        if em == 2 and tpm > 0.0 and s * (hi - tp) >= 0.0:
            return (s * (tp - e) / e - cost) / unit, jf, jf
    k = jf
    while True:
        # levels move at the close of bar k (the fill bar counts with its close only)
        if xm == XR:
            fav = c[k] if k == jf else (h[k] if s > 0 else l[k])
            if s * (fav - best) > 0.0:
                best = fav
            ns = best - s * TRAIL * a
            if s * (ns - stop) > 0.0:
                stop = ns
        elif xm == XE:
            if s * (c[k] - e) >= BE_TRIG * a and s * (e - stop) > 0.0:
                stop = e
        elif xm == XD:
            ns = ll[k] if s > 0 else hh[k]
            if s * (ns - stop) > 0.0:
                stop = ns
        k += 1
        if k > jf + hold:
            break
        lo, hi = (l[k], h[k]) if s > 0 else (h[k], l[k])
        if s * (lo - stop) <= 0.0:
            px = stop if s * (o[k] - stop) > 0.0 else o[k]
            return (s * (px - e) / e - cost - s * (fcum[k - 1] - fcum[fref])) / unit, jf, k
        if tpm > 0.0 and s * (hi - tp) >= 0.0:
            return (s * (tp - e) / e - cost - s * (fcum[k - 1] - fcum[fref])) / unit, jf, k
    k = jf + hold
    return (s * (c[k] - e) / e - cost - s * (fcum[k] - fcum[fref])) / unit, jf, k


@njit(cache=True)
def run(sig, s, em, xm, o, h, l, c, atr, fcum, ll, hh, hold, first):
    n = len(c)
    last = n - hold - (ORDER_BARS if em > 0 else 0)
    idx, out, m, busy, orders = np.empty(n, np.int64), np.empty(n, np.float64), 0, -1, 0
    for i in range(first, last):
        if (not sig[i]) or i <= busy:
            continue
        a = atr[i]
        if not (a > 0.0):
            continue
        r, jf, busy = trade(i, s, em, xm, o, h, l, c, a, fcum, ll, hh, hold)
        orders += 1
        if jf >= 0:
            idx[m], out[m], m = i, r, m + 1
    return idx[:m], out[:m], orders


@njit(cache=True)
def bench(s, em, xm, o, h, l, c, atr, fcum, ll, hh, hold, first):
    n = len(c)
    out = np.full(n, np.nan)
    for i in range(first, n - hold - (ORDER_BARS if em > 0 else 0)):
        a = atr[i]
        if a > 0.0:
            r, jf, _ = trade(i, s, em, xm, o, h, l, c, a, fcum, ll, hh, hold)
            if jf >= 0:
                out[i] = r
    return out


def ref_trade(i, s, em, xm, o, h, l, c, a, fcum, ll, hh, hold):
    """Plain-Python reference written from the docstring, long and short spelled out separately."""
    long = s > 0
    if em == 0:
        e, jf, cost, f0 = c[i], i, 0.0014, fcum[i]
    else:
        jf = None
        for j in range(i + 1, i + 4):
            if em == 1:
                e = c[i] - 0.5 * a if long else c[i] + 0.5 * a
                if (long and l[j] < e * 0.9998) or (not long and h[j] > e * 1.0002):
                    jf = j
                    break
            else:
                e = h[i] + 0.1 * a if long else l[i] - 0.1 * a
                if (long and h[j] >= e) or (not long and l[j] <= e):
                    jf = j
                    e = max(e, o[j]) if long else min(e, o[j])
                    break
        if jf is None:
            return np.nan, -1, i + 3
        cost, f0 = (0.0009 if em == 1 else 0.0014), fcum[jf - 1]
    sl_m, tp_m = [2, 2, 3, 1, 3, 2, 2, 3][xm], [4, 2, 0, 3, 1.5, 0, 4, 0][xm]
    stop = e - sl_m * a if long else e + sl_m * a
    tp = (e + tp_m * a if long else e - tp_m * a) if tp_m else None
    def res(px, fund, k):
        return (((px - e) / e if long else (e - px) / e) - cost - (fund if long else -fund)) / (2 * a / e), jf, k
    if em != 0:
        hit_stop = l[jf] <= stop if long else h[jf] >= stop
        if hit_stop:
            px = stop
            if em == 1 and ((long and o[jf] < stop) or (not long and o[jf] > stop)):
                px = o[jf]
            return res(px, 0.0, jf)
        if em == 2 and tp is not None and (h[jf] >= tp if long else l[jf] <= tp):
            return res(tp, 0.0, jf)
    best = e
    for k in range(jf, jf + hold + 1):
        if k > jf:
            if (l[k] <= stop) if long else (h[k] >= stop):
                px = (min(stop, o[k]) if long else max(stop, o[k]))
                return res(px, fcum[k - 1] - f0, k)
            if tp is not None and ((h[k] >= tp) if long else (l[k] <= tp)):
                return res(tp, fcum[k - 1] - f0, k)
        if k == jf + hold:
            return res(c[k], fcum[k] - f0, k)
        if xm == 5:
            fav = c[k] if k == jf else (h[k] if long else l[k])
            best = max(best, fav) if long else min(best, fav)
            stop = max(stop, best - 3 * a) if long else min(stop, best + 3 * a)
        elif xm == 6:
            if ((c[k] - e) if long else (e - c[k])) >= 1.5 * a:
                stop = max(stop, e) if long else min(stop, e)
        elif xm == 7:
            stop = max(stop, ll[k]) if long else min(stop, hh[k])


# ---------------------------------------------------------------- data
def coin_data(b, mode):
    df, a, atr, fcum, close_t = X.coin_frame(b, mode)
    o, h, l, c = a['open'], a['high'], a['low'], a['close']
    ll = np.ascontiguousarray(pd.Series(l).rolling(STRUCT, min_periods=1).min().values)
    hh = np.ascontiguousarray(pd.Series(h).rolling(STRUCT, min_periods=1).max().values)
    lib = T.signals(df)
    pat, _ = X.entry_signals(df, o, h, l, c, atr)
    sig = {}
    for side, k in (('L', 0), ('S', 1)):
        for r in T.RULES:
            sig[(r, side)] = np.ascontiguousarray(np.asarray(lib[r][k], dtype=np.bool_))
        for r in X.GEO_RULES + X.CANDLE + X.CONF:
            sig[(r, side)] = np.ascontiguousarray(np.asarray(pat[r][side][0], dtype=np.bool_))
    if DRY:                                                  # same number of signals, at random bars: the output means nothing
        rng = np.random.default_rng(len(c))
        sig = {k: rng.random(len(c)) < max(v.mean(), 0.003) for k, v in sig.items()}
    return (o, h, l, c, atr, fcum, ll, hh), sig, close_t


def selftest(mode):
    rng = np.random.default_rng(3)
    (o, h, l, c, atr, fcum, ll, hh), sig, _ = coin_data('ETH', mode)
    n, hold = len(c), HOLD[mode]
    rs = rng.random(n) < 0.02
    for s in (1, -1):
        for xm, (_, slm, tpm, hd) in zip((XA, XB, XC), X.EXITS[mode]):
            i0, r0 = T.run_system(rs, s, o, h, l, c, atr, fcum, slm, tpm, hd, T.COST, T.WARM)
            i1, r1, orders = run(rs, s, 0, xm, o, h, l, c, atr, fcum, ll, hh, int(hold[xm]), T.WARM)
            assert np.array_equal(i0, i1) and np.allclose(r0 * slm / 2.0, r1, atol=1e-9) and orders == len(i1)
    cnt = np.zeros((3, 8, 2), int)
    for _ in range(6000):
        i, s, em, xm = int(rng.integers(T.WARM, n - 60)), int(rng.choice([1, -1])), int(rng.integers(0, 3)), int(rng.integers(0, 8))
        if not atr[i] > 0:
            continue
        x = trade(i, s, em, xm, o, h, l, c, atr[i], fcum, ll, hh, int(hold[xm]))
        y = ref_trade(i, s, em, xm, o, h, l, c, atr[i], fcum, ll, hh, int(hold[xm]))
        assert x[1] == y[1] and x[2] == y[2] and (np.isnan(x[0]) and np.isnan(y[0]) or abs(x[0] - y[0]) < 1e-9), (i, s, em, xm, x, y)
        cnt[em, xm, 0 if x[1] >= 0 else 1] += 1
        if x[1] >= 0:
            assert i <= x[1] <= i + ORDER_BARS and x[1] <= x[2] <= x[1] + hold[xm]
    assert set(k[0] for k in sig) == set(RULES) and len(RULES) == 81
    print('selftest ok: entry M with exits A / B / C equals the registered kernel trade by trade; the numba kernel equals the plain-Python '
          f'reference on {int(cnt.sum())} random orders (all 24 mechanics, both sides; filled {int(cnt[:, :, 0].sum())}, unfilled {int(cnt[:, :, 1].sum())})', flush=True)


def build(mode):
    SYS = [(r, side, m) for r in RULES for side in 'LS' for m in MECHS]
    sid = {s: k for k, s in enumerate(SYS)}
    basket = set(T.ORIGINAL + T.MAJORS)
    n_days, hold = (T.END - T.START).days, HOLD[mode]
    M = {k: np.zeros((n_days, len(SYS))) for k in ('SE', 'S15', 'S35', 'N15', 'N35')}
    PG = {k: np.zeros((n_days, len(PS))) for k in ('SE15', 'SE35')}       # pooled excess by coin group
    orders = np.zeros(len(SYS))
    for b in (T.universe()[:6] if DRY else T.universe()):
        arr, sig, close_t = coin_data(b, mode)
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        month = ((close_t.year - T.START.year) * 12 + close_t.month - 1).values
        g = '15' if b in basket else '35'
        for side, s in (('L', 1), ('S', -1)):
            for em in range(3):
                for xm in range(8):
                    hd = int(hold[xm])
                    bn = bench(s, em, xm, *arr, hd, T.WARM)
                    ok = np.isfinite(bn)
                    bm = np.bincount(month[ok], bn[ok], minlength=73) / np.maximum(np.bincount(month[ok], minlength=73), 1)
                    mech = MECHS[em * 8 + xm]
                    for r in RULES:
                        idx, out, n_ord = run(sig[(r, side)], s, em, xm, *arr, hd, T.WARM)
                        k = sid[(r, side, mech)]
                        orders[k] += n_ord
                        if len(idx):
                            d = day[idx]
                            M['S' + g][:, k] += np.bincount(d, out, minlength=n_days)
                            M['N' + g][:, k] += np.bincount(d, minlength=n_days)
                            bx = np.bincount(d, out - bm[month[idx]], minlength=n_days)
                            M['SE'][:, k] += bx
                            PG['SE' + g][:, PID[(FAMILY[r], side, mech)]] += bx
        print(f'  {b}', flush=True)
    M['S'], M['N'] = M['S15'] + M['S35'], M['N15'] + M['N35']
    M['E'] = M['SE']
    return M, SYS, orders, PG


# ---------------------------------------------------------------- inference
def block_t(x):
    k = len(x) // T.BLOCK
    b = x[:k * T.BLOCK].reshape(k, T.BLOCK).sum(1)
    sd = b.std(ddof=1)
    return b.mean() / (sd / np.sqrt(k)) if sd > 0 else np.nan


def check(label, tag, M, SYS, fam, valid, off, split_day, rng, mode):
    print(f'\n################ {label} ################')
    T.SYSTEMS, T.FAMILY = SYS, fam
    res = T.reality_check(M, valid, off, split_day, rng)
    a = res[(res.slice == 'all') & (res.n >= T.MIN_TRADES)]
    print(f'  {label}: with >= {T.MIN_TRADES} trades: {len(a)}, raw R > 0: {int((a.raw_R > 0).sum())}, four cells > 0: {int(a.cells_positive.sum())}; '
          f'median raw {a.raw_R.median():+.4f}  median excess {a.excess_R.median():+.4f}')
    best = a[a.cells_positive].sort_values('raw_R', ascending=False).head(12)
    print('  best raw R among those with four cells > 0: ' + '   '.join(
        f'{r.system} n={r.n} raw={r.raw_R:+.3f} ex={r.excess_R:+.3f} t={r.t:+.2f}' for r in best.itertuples()))
    res.drop(columns='cells').assign(**{f'cell{i}': res.cells.apply(lambda x, i=i: x[i]) for i in range(4)}).to_csv(
        os.path.join(T.ROOT, 'scripts', f'ta_mechanics_EX_{mode}_{tag}.csv'), index=False)
    ok = bool(res['pass'].any())
    print(f'  -> {label}: {"PASS" if ok else "FAIL"}')
    return ok


def pools(M, SYS, PG):
    """Family x side x mechanics portfolios: every rule of the family traded together."""
    cols = {p: [k for k, s in enumerate(SYS) if (FAMILY[s[0]], s[1], s[2]) == p] for p in PS}
    P = {key: np.column_stack([M[key][:, cols[p]].sum(1) for p in PS]) for key in ('SE', 'S15', 'S35', 'N15', 'N35', 'S', 'N')}
    P['E'] = P['SE']
    P.update(PG)
    return P, cols


def pool_table(P, cols, orders, valid, split_day):
    print('\n=== descriptive: family x side x entry-exit, all rules of the family pooled (not a test) ===')
    print('    fill = filled orders / orders placed; raw and excess are R per trade; t = t of the 5-day blocks of the daily excess series')
    days = np.arange(len(valid))
    early, late = valid & (days < split_day), valid & (days >= split_day)
    for f in FAMS:
        for side in 'LS':
            print(f'  {f} {"long" if side == "L" else "short"}')
            for m in MECHS:
                k = PID[(f, side, m)]
                n = P['N'][valid, k].sum()
                if not n:
                    continue
                print(f'    {m}  n={int(n):7d} fill={n / max(orders[cols[(f, side, m)]].sum(), 1) * 100:5.1f}%  raw={P["S"][valid, k].sum() / n:+.3f}  excess={P["SE"][valid, k].sum() / n:+.3f} '
                      f'(t={block_t(P["SE"][valid, k]):+.1f})  raw 2020-23 {P["S"][early, k].sum() / max(P["N"][early, k].sum(), 1):+.3f}  2024-25 {P["S"][late, k].sum() / max(P["N"][late, k].sum(), 1):+.3f}  '
                      f'15 coins {P["S15"][valid, k].sum() / max(P["N15"][valid, k].sum(), 1):+.3f}  35 coins {P["S35"][valid, k].sum() / max(P["N35"][valid, k].sum(), 1):+.3f}')


def mechanics_effect(P, cols, orders, valid, split_day, rng):
    """Secondary analysis: excess R per trade of each entry-exit minus that of M-A, all rules pooled by side."""
    print('\n=== SECONDARY ANALYSIS: does the entry / exit method change what the signals are worth? (all rules pooled by side) ===')
    days = np.arange(len(valid))
    masks = {'d_early': valid & (days < split_day), 'd_late': valid & (days >= split_day)}
    W = T.block_weights(int(valid.sum()), T.N_RC, rng)
    side_sum = lambda key, side, m, mask: sum(P[key][mask, PID[(f, side, m)]] for f in FAMS)  # noqa: E731
    rows, boots = [], []
    for side in 'LS':
        se = np.column_stack([side_sum('SE', side, m, valid) for m in MECHS])
        nn = np.column_stack([side_sum('N', side, m, valid) for m in MECHS])
        ex, exb = se.sum(0) / nn.sum(0), (W @ se) / (W @ nn)
        for j, m in enumerate(MECHS):
            split = {}
            for lab, mask in masks.items():
                split[lab] = (side_sum('SE', side, m, mask).sum() / side_sum('N', side, m, mask).sum()
                              - side_sum('SE', side, 'M-A', mask).sum() / side_sum('N', side, 'M-A', mask).sum())
            for g in ('15', '35'):
                split['d_' + g] = (side_sum('SE' + g, side, m, valid).sum() / side_sum('N' + g, side, m, valid).sum()
                            - side_sum('SE' + g, side, 'M-A', valid).sum() / side_sum('N' + g, side, 'M-A', valid).sum())
            n_ord = sum(orders[cols[(f, side, m)]].sum() for f in FAMS)
            rows.append(dict(side=side, mech=m, n=int(nn[:, j].sum()), fill=nn[:, j].sum() / n_ord, raw=side_sum('S', side, m, valid).sum() / nn[:, j].sum(),
                             excess=ex[j], diff=ex[j] - ex[0], **split))
            boots.append(exb[:, j] - exb[:, 0])
    res, B = pd.DataFrame(rows), np.column_stack(boots)
    other = (res.mech != 'M-A').values
    sd = B[:, other].std(0, ddof=1)
    t = res['diff'].values[other] / sd
    mx = ((B[:, other] - res['diff'].values[other][None, :]) / sd[None, :]).max(1)
    res['t'], res['p_adj'] = np.nan, np.nan
    res.loc[other, 't'], res.loc[other, 'p_adj'] = t, [(mx >= v).mean() for v in t]
    res['robust'] = (res[['d_early', 'd_late', 'd_15', 'd_35']] > 0).all(axis=1)
    res['matters'] = (res.p_adj < 0.05) & res.robust
    print(f'  critical t of the maximum over the 46 differences: 5% {np.quantile(mx, 0.95):.2f}')
    for side in 'LS':
        print(f'  {"long" if side == "L" else "short"}: method, trades, fill, raw R, excess R, difference to M-A (t, adjusted p), difference in 2020-23 / 2024-25 / 15 coins / 35 coins')
        for r in res[res.side == side].itertuples():
            tail = '' if r.mech == 'M-A' else (f'  diff={r.diff:+.4f} (t={r.t:+.2f}, p_adj={r.p_adj:.3f})  {r.d_early:+.3f} / {r.d_late:+.3f} / {r.d_15:+.3f} / {r.d_35:+.3f}'
                                               + ('  MATTERS' if r.matters else ''))
            print(f'    {r.mech}  n={r.n:8d} fill={r.fill * 100:5.1f}%  raw={r.raw:+.4f}  excess={r.excess:+.4f}{tail}')
    return res


def adaptive(M, SYS, valid, rng):
    """Per rule and side: each month the entry-exit with the best raw R per trade over the previous 12 months."""
    months = pd.period_range(T.OOS_START, T.END - pd.Timedelta(days=1), freq='M')
    AS = [(r, side, 'adapt') for r in RULES for side in 'LS']
    A = {key: np.zeros((len(valid), len(AS))) for key in ('SE', 'S15', 'S35', 'N15', 'N35')}
    S, N = M['S'], M['N']
    col = {s: k for k, s in enumerate(SYS)}
    picks, rho, flat, tot = {}, [], 0, 0
    for m in months:
        d0, d1 = (m.start_time - T.START).days, (m.end_time.normalize() - T.START).days + 1
        lb0, lb1 = ((m.start_time - pd.DateOffset(months=LOOKBACK)) - T.START).days, d0 - 3
        for j, (r, side, _) in enumerate(AS):
            ks = np.array([col[(r, side, mm)] for mm in MECHS])
            n_lb, s_lb = N[lb0:lb1][:, ks].sum(0), S[lb0:lb1][:, ks].sum(0)
            score = np.where(n_lb >= MIN_LB, s_lb / np.maximum(n_lb, 1), -np.inf)
            tot += 1
            nxt_n = N[d0:d1][:, ks].sum(0)
            if np.isfinite(score).sum() >= 8 and (nxt_n > 0).sum() >= 8:
                nxt = np.where(nxt_n > 0, S[d0:d1][:, ks].sum(0) / np.maximum(nxt_n, 1), np.nan)
                both = np.isfinite(score) & np.isfinite(nxt)
                if both.sum() >= 8:
                    rho.append(np.corrcoef(pd.Series(score[both]).rank(), pd.Series(nxt[both]).rank())[0, 1])
            best = int(np.argmax(score))
            if not score[best] > 0:
                flat += 1
                continue
            picks[MECHS[best]] = picks.get(MECHS[best], 0) + 1
            for key in A:
                A[key][d0:d1, j] = M[key][d0:d1, ks[best]]
    A['S'], A['N'] = A['S15'] + A['S35'], A['N15'] + A['N35']
    A['E'] = A['SE']
    oos = valid & (np.arange(len(valid)) >= (T.OOS_START - T.START).days)
    n = A['N'][oos].sum()
    base = [col[(r, side, 'M-A')] for r, side, _ in AS]
    nb = N[oos][:, base].sum()
    print('\n=== descriptive: walk-forward choice of mechanics (not a test) ===')
    print(f'  rule-side-months: {tot}, flat (no mechanics with a positive lookback) {flat} = {flat / tot * 100:.1f}%')
    print(f'  pooled over all rules, 2021-03 .. 2025-12: adaptive n={int(n)} raw={A["S"][oos].sum() / n:+.4f} excess={A["SE"][oos].sum() / n:+.4f}   '
          f'always M-A: n={int(nb)} raw={S[oos][:, base].sum() / nb:+.4f}   all mechanics: raw={S[oos].sum() / N[oos].sum():+.4f}')
    top = sorted(picks.items(), key=lambda kv: -kv[1])
    ne = {e: sum(v for k, v in picks.items() if k[0] == e) for e in ENTRIES}
    nx = {x: sum(v for k, v in picks.items() if k[2] == x) for x in EXIT_NAMES}
    sel = sum(picks.values())
    print('  chosen entries: ' + '  '.join(f'{e} {v / sel * 100:.0f}%' for e, v in ne.items()) + '   exits: ' + '  '.join(f'{x} {v / sel * 100:.0f}%' for x, v in nx.items())
          + '   most chosen: ' + '  '.join(f'{k} {v / sel * 100:.1f}%' for k, v in top[:6]))
    print(f'  persistence of the ranking of the 24 mechanics within a rule (lookback vs next month, rank correlation): mean {np.mean(rho):+.3f} over {len(rho)} rule-side-months '
          f'(t={np.mean(rho) / (np.std(rho, ddof=1) / np.sqrt(len(rho))):+.1f})')
    return A, AS, oos


def main():
    assert MODE in HOLD, 'usage: prereg_ta_mechanics.py 1h|4h [check]'
    selftest(MODE)
    if CHECK:
        return
    rng = np.random.default_rng(SEED + (0 if MODE == '1h' else 1))
    M, SYS, orders, PG = build(MODE)
    n_days = (T.END - T.START).days
    dates = T.START + pd.to_timedelta(np.arange(n_days), unit='D')
    ann = T.btc_ann30().shift(1).reindex(dates)
    first = int(np.argmax(M['N'].sum(1) > 0))
    valid = (np.arange(n_days) >= first) & ann.notna().values
    off = (ann <= T.GATE).values
    split_day = (T.SPLIT - T.START).days
    col = {s: k for k, s in enumerate(SYS)}
    print(f'\n[{MODE}] systems={len(SYS)}  with trades={int((M["N"].sum(0) > 0).sum())}  trades={int(M["N"].sum()):,}  days={int(valid.sum())}  off days={int((valid & off).sum())}')
    if DRY:
        print('########## DRY RUN: 6 coins, every signal replaced by random bars - every number below is meaningless ##########')
    print('pipeline check (entry M, exit A must reproduce the earlier rounds):')
    for r, side, n0, r0 in ([] if DRY else REF[MODE]):
        k = col[(r, side, 'M-A')]
        n1, r1 = int(M['N'][valid, k].sum()), M['S'][valid, k].sum() / M['N'][valid, k].sum()
        print(f'  {r}|{side}|M-A  n={n1} raw={r1:+.4f}   earlier: n={n0} raw={r0:+.4f}   {"ok" if n1 == n0 and abs(r1 - r0) < 6e-5 else "MISMATCH"}')
        assert n1 == n0 and abs(r1 - r0) < 6e-5, 'baseline not reproduced'
    print('  pooled raw R per trade by mechanics (all rules, both sides): ' + '  '.join(
        f'{m} {M["S"][:, [k for k, s in enumerate(SYS) if s[2] == m]].sum() / max(M["N"][:, [k for k, s in enumerate(SYS) if s[2] == m]].sum(), 1):+.3f}' for m in MECHS))

    names = ('EX1', 'EX3', 'EX5') if MODE == '1h' else ('EX2', 'EX4', 'EX6')
    p1 = check(f'{names[0]} single systems {MODE}', 'systems', M, SYS, FAMILY, valid, off, split_day, rng, MODE)
    P, cols = pools(M, SYS, PG)
    me = mechanics_effect(P, cols, orders, valid, split_day, rng)
    me.to_csv(os.path.join(T.ROOT, 'scripts', f'ta_mechanics_EX_{MODE}_effect.csv'), index=False)
    pool_table(P, cols, orders, valid, split_day)
    p2 = check(f'{names[1]} pooled family portfolios {MODE}', 'pools', P, PS, {f: f for f in FAMS}, valid, off, split_day, rng, MODE)
    A, AS, oos = adaptive(M, SYS, valid, rng)
    p3 = check(f'{names[2]} walk-forward mechanics {MODE}', 'adaptive', A, AS, FAMILY, oos, off, split_day, rng, MODE)
    print(f'\nSUMMARY [{MODE}]: ' + '   '.join(f'{n} {"PASS" if p else "FAIL"}' for n, p in zip(names, (p1, p2, p3)))
          + f'   secondary: methods that matter: {", ".join(me[me.matters].side + ":" + me[me.matters].mech) or "none"}')


if __name__ == '__main__':
    main()
