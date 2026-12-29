"""
PRE-REGISTERED TEST, round 18 XR (RESEARCH_FINDINGS.md "第十八輪"). DEV WINDOW ONLY (2020-01..2025-12, 50 coins).
Short-hold cross-sectional, market-neutral, price-only.

Why: rounds 15-17 found real timing information (rules beat the coin-month benchmark) that was always eaten
by direction + cost. A long/short book across coins removes the market direction by construction. Short-hold
cross-sectional books have not been tested here (round "新策略3" was weekly, 7/28-day ranks).

Book: every 1H close, rank eligible coins by a score; MOM = long top 20 %, short bottom 20 %; REV = opposite.
Each side 0.5 gross, equal weight. Hold H hours with H staggered sub-books (weight = mean of the last H target
vectors). Hourly P&L = w(t) . r(t+1) - w(t) . funding(t, t+1] - 0.07 % x sum|w(t) - w(t-1)|.
Weight drift inside a hold is ignored (stated approximation).

Scores at the close of bar t (only data up to and including bar t):
  RET_k   sum of the last k hourly log returns                              k = 4, 24, 72
  RES_k   RET_k - beta x (same sum of the market return)                    k = 4, 24, 72
          market = cross-sectional mean hourly log return; beta = 720-bar rolling (min 360) OLS slope
  ZRES_k  RES_k / (residual hourly sd x sqrt(k)), residual var = var_i - beta^2 var_m on the same window
  DIST_n  (close - EMA_n(close)) / ATR14                                    n = 20, 80
11 scores x {REV, MOM} x H in {4, 24, 48} = 66 strategies.
Eligible: >= 720 bars of history, finite beta/residual var/score; book only when >= 10 coins eligible
(subset books: >= 5).

Test H_XR: daily net series (UTC day of the P&L hour) from 2020-02-01, round-8 reality check (circular 5-day
blocks, 5,000 draws, max t over the 66), alpha 0.05. Pass = adjusted p < 0.05 AND net mean > 0 in 2020-23 and
2024-25 for the 50-coin book AND for the 15-coin and 35-coin books (same rule run on each subset alone).
Secondary (no verdict): gross (price only) mean and t, turnover, cost and funding per day, beta of the daily
net series to the equal-weight market, per-year net, break-even cost per side.

Calibration (dry <seed>): the whole score panel is circularly shifted in time by a random 25-75 % of its length
(keeps score autocorrelation, turnover and cross-section, breaks the link to future returns). Reported with
the registered cost and with cost 0 (the cost-0 runs check the size of the test).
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
from dev_coin_personality import ORIGINAL, MAJORS  # noqa: E402
from fetch_holdout_2026 import coins as universe  # noqa: E402

SCORES = ['RET4', 'RET24', 'RET72', 'RES4', 'RES24', 'RES72', 'ZRES4', 'ZRES24', 'ZRES72', 'DIST20', 'DIST80']
DIRS = ['REV', 'MOM']
HOLDS = [4, 24, 48]
STRATS = [(s, d, h) for s in SCORES for d in DIRS for h in HOLDS]
FRAC, MIN_COINS, MIN_SUB = 0.2, 10, 5
BETA_WIN, BETA_MIN, AGE = 720, 360, 720
COST_SIDE = 0.0007
ALPHA, SEED = 0.05, 20261203
OUT = os.path.join(T.ROOT, 'scripts')


# ---------------------------------------------------------------- data
def load_panel():
    coins = universe()
    idx = pd.date_range(T.START, T.END - pd.Timedelta(hours=1), freq='h')
    n, N = len(idx), len(coins)
    C, F, A = (np.full((n, N), np.nan) for _ in range(3))
    for j, b in enumerate(coins):
        df, ts, a, atr, fcum = T.frame(b)
        pos = idx.get_indexer(pd.DatetimeIndex(ts))
        assert (pos >= 0).all()
        C[pos, j], F[pos, j], A[pos, j] = a['close'], fcum, atr
    return idx, coins, C, F, A


def rolling_sum(x, w):
    cs = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, 0)])
    out = cs[w:] - cs[:-w]
    return np.concatenate([np.full((w - 1,) + x.shape[1:], np.nan), out])


def ksum(lr, k):
    """Sum of the last k values; nan unless all k are finite."""
    v = np.isfinite(lr)
    s = rolling_sum(np.where(v, lr, 0.0), k)
    c = rolling_sum(v.astype(float), k)
    return np.where(c == k, s, np.nan)


def scores(C, A):
    lr = np.full_like(C, np.nan)
    lr[1:] = np.log(C[1:] / C[:-1])
    cnt = np.isfinite(lr).sum(1)
    mr = np.where(cnt >= 2, np.nansum(lr, 1) / np.maximum(cnt, 1), np.nan)
    v = np.isfinite(lr) & np.isfinite(mr)[:, None]
    x = np.where(v, mr[:, None], 0.0)
    y = np.where(v, lr, 0.0)
    n = rolling_sum(v.astype(float), BETA_WIN)
    sx, sy = rolling_sum(x, BETA_WIN), rolling_sum(y, BETA_WIN)
    sxy, sxx, syy = rolling_sum(x * y, BETA_WIN), rolling_sum(x * x, BETA_WIN), rolling_sum(y * y, BETA_WIN)
    with np.errstate(divide='ignore', invalid='ignore'):
        cxx, cxy, cyy = sxx - sx * sx / n, sxy - sx * sy / n, syy - sy * sy / n
        beta = np.where(n >= BETA_MIN, cxy / cxx, np.nan)
        rvar = np.where(n >= BETA_MIN, (cyy - beta * beta * cxx) / (n - 1), np.nan)
    rvar = np.where(rvar > 1e-12, rvar, np.nan)
    age = np.cumsum(np.isfinite(C), 0)
    base = (age > AGE) & np.isfinite(beta) & np.isfinite(rvar) & np.isfinite(C)
    S = {}
    for k in (4, 24, 72):
        L, Mk = ksum(lr, k), ksum(mr[:, None], k)
        S[f'RET{k}'] = L
        S[f'RES{k}'] = L - beta * Mk
        S[f'ZRES{k}'] = S[f'RES{k}'] / np.sqrt(rvar * k)
    for n_ in (20, 80):
        ema = pd.DataFrame(C).ewm(span=n_, adjust=False, ignore_na=True).mean().values
        S[f'DIST{n_}'] = (C - ema) / A
    return {k: np.where(base, s, np.nan) for k, s in S.items()}, lr


# ---------------------------------------------------------------- book
def targets(sc, allow, min_coins):
    """MOM target weights (n x N): +0.5/k on the top k, -0.5/k on the bottom k. REV = -MOM."""
    s = np.where(allow, sc, np.nan)
    ok = np.isfinite(s)
    cnt = ok.sum(1)
    k = np.maximum(1, (cnt * FRAC).astype(int))
    lo = np.where(ok, s, np.inf)
    hi = np.where(ok, -s, np.inf)
    r_lo = np.argsort(np.argsort(lo, 1, kind='stable'), 1, kind='stable')
    r_hi = np.argsort(np.argsort(hi, 1, kind='stable'), 1, kind='stable')
    live = (cnt >= min_coins)[:, None]
    w = np.where(live & ok & (r_hi < k[:, None]), 0.5 / k[:, None], 0.0)
    w = w - np.where(live & ok & (r_lo < k[:, None]), 0.5 / k[:, None], 0.0)
    return w


def hold_book(tg, H, tradable):
    """Mean of the last H target vectors; a coin without a next-bar return is closed (weight 0)."""
    cs = np.concatenate([np.zeros((1, tg.shape[1])), np.cumsum(tg, 0)])
    n = len(tg)
    lo = np.maximum(np.arange(n) + 1 - H, 0)
    return np.where(tradable, (cs[np.arange(n) + 1] - cs[lo]) / H, 0.0)


def pnl(w, R1, dF, cost_side):
    """Hourly P&L earned over bar t+1 by the book held after the close of bar t (index t)."""
    gross = np.nansum(w * R1, 1)
    fund = np.nansum(w * dF, 1)
    dw = np.abs(np.diff(np.vstack([np.zeros((1, w.shape[1])), w]), axis=0)).sum(1)
    return gross, fund, cost_side * dw, dw


def daily(x, day, nd):
    return np.bincount(day, x, minlength=nd)


# ---------------------------------------------------------------- inference
def rc(D, rng, label):
    n = len(D)
    W = T.block_weights(n, T.N_RC, rng)
    mu, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(n)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(se > 0, mu / se, np.nan)
        mb = (W @ D) / W.sum(1)[:, None]
        tb = np.where(se > 0, (mb - mu) / se, -np.inf)
    mx = tb.max(1)
    p_adj = np.array([(mx >= x).mean() if np.isfinite(x) else np.nan for x in t])
    crit = np.quantile(mx, 1 - ALPHA)
    return t, p_adj, crit


def run(shift_seed=None):
    idx, coins, C, F, A = load_panel()
    S, lr = scores(C, A)
    n, N = C.shape
    if shift_seed is not None:
        rng_s = np.random.default_rng(shift_seed)
        sh = int(rng_s.uniform(0.25, 0.75) * n)
        alive = np.isfinite(C)
        S = {k: np.where(alive, np.roll(v, sh, axis=0), np.nan) for k, v in S.items()}
        print(f'DRY seed {shift_seed}: score panel shifted by {sh} hours')
    R1 = np.full_like(C, np.nan)
    R1[:-1] = C[1:] / C[:-1] - 1
    dF = np.full_like(F, np.nan)
    dF[:-1] = F[1:] - F[:-1]
    valid_next = np.isfinite(R1)
    close_next = idx + pd.Timedelta(hours=2)          # P&L of index t is realised at the close of bar t+1
    day = ((close_next - T.START) / pd.Timedelta(days=1)).astype(int).values
    nd = day.max() + 1
    first = T.FIRST_DAY
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(nd), 'D'))
    keep_d = (np.arange(nd) >= first) & (days < T.END)
    split = days[keep_d] >= T.SPLIT
    basket = np.array([c in set(ORIGINAL + MAJORS) for c in coins])
    subsets = {'50': (np.ones(N, bool), MIN_COINS), '15': (basket, MIN_SUB), '35': (~basket, MIN_SUB)}
    mkt = np.where(valid_next.sum(1) > 0, np.nanmean(np.where(valid_next, R1, np.nan), 1), 0.0)
    mkt_d = daily(np.nan_to_num(mkt), day, nd)[keep_d]
    res = {}
    for sname in SCORES:
        for sub, (cols, mc) in subsets.items():
            tg = targets(S[sname], cols[None, :] & valid_next, mc)
            for H in HOLDS:
                w = hold_book(tg, H, valid_next)
                g, f, c, dw = pnl(w, np.nan_to_num(R1), np.nan_to_num(dF), COST_SIDE)
                for d, sg in (('MOM', 1.0), ('REV', -1.0)):
                    gd = daily(sg * g, day, nd)[keep_d]
                    fd = daily(sg * f, day, nd)[keep_d]
                    cd = daily(c, day, nd)[keep_d]
                    res[(sname, d, H, sub)] = dict(gross=gd, fund=fd, cost=cd, net=gd - fd - cd,
                                                   turn=daily(dw, day, nd)[keep_d])
    return res, split, days[keep_d], mkt_d


def report(res, split, dates, mkt_d, tag, cost_zero=False):
    rng = np.random.default_rng(SEED)
    D = np.column_stack([(res[(s, d, h, '50')]['gross'] - res[(s, d, h, '50')]['fund']) if cost_zero
                         else res[(s, d, h, '50')]['net'] for s, d, h in STRATS])
    t, p_adj, crit = rc(D, rng, tag)
    rows = []
    for i, (s, d, h) in enumerate(STRATS):
        r = {'score': s, 'dir': d, 'hold': h, 't': t[i], 'p_adj': p_adj[i]}
        for sub in ('50', '15', '35'):
            x = res[(s, d, h, sub)]
            ser = (x['gross'] - x['fund']) if cost_zero else x['net']
            r[f'a{sub}_early'] = ser[~split].mean() * 365 * 100
            r[f'a{sub}_late'] = ser[split].mean() * 365 * 100
        x = res[(s, d, h, '50')]
        r['ann_net'] = x['net'].mean() * 365 * 100
        r['ann_gross'] = x['gross'].mean() * 365 * 100
        r['t_gross'] = x['gross'].mean() / (x['gross'].std(ddof=1) / np.sqrt(len(x['gross'])))
        r['ann_fund'] = -x['fund'].mean() * 365 * 100
        r['ann_cost'] = -x['cost'].mean() * 365 * 100
        r['turn_day'] = x['turn'].mean()
        r['beta_mkt'] = np.cov(x['net'], mkt_d)[0, 1] / np.var(mkt_d, ddof=1)
        r['sharpe'] = x['net'].mean() / x['net'].std(ddof=1) * np.sqrt(365)
        r['breakeven_side_bp'] = (x['gross'].mean() - x['fund'].mean()) / max(x['turn'].mean(), 1e-12) * 1e4
        cells = [r[f'a{sub}_{p}'] for sub in ('50', '15', '35') for p in ('early', 'late')]
        r['cells_pos'] = bool(np.all(np.array(cells) > 0))
        r['pass'] = bool(p_adj[i] < ALPHA and r['cells_pos'])
        rows.append(r)
    df = pd.DataFrame(rows)
    lbl = 'COST 0' if cost_zero else 'REGISTERED COST'
    print(f'\n=== H_XR [{tag}] {lbl}: daily series {len(D)} days, 66 strategies ===')
    print(f'  critical t (adjusted p < {ALPHA}): {crit:.2f}   max t: {np.nanmax(t):.2f}   '
          f'adjusted p < alpha: {(p_adj < ALPHA).sum()}   all six cells > 0: {df.cells_pos.sum()}   PASS: {df["pass"].sum()}')
    top = df.sort_values('t', ascending=False).head(15)
    print('  top 15 by t (annualised %, 50/15/35 coins x 2020-23/2024-25):')
    for _, r in top.iterrows():
        print(f"   {r.score:7s} {r.dir} H{r.hold:<2d} t={r.t:+.2f} p_adj={r.p_adj:.3f} net={r.ann_net:+6.1f}% gross={r.ann_gross:+6.1f}% "
              f"(t {r.t_gross:+.2f}) fund={r.ann_fund:+5.1f}% cost={r.ann_cost:+6.1f}% turn={r.turn_day:.2f}/d beta={r.beta_mkt:+.2f} "
              f"cells={r.a50_early:+.0f}/{r.a50_late:+.0f} {r.a15_early:+.0f}/{r.a15_late:+.0f} {r.a35_early:+.0f}/{r.a35_late:+.0f}"
              + ('  PASS' if r['pass'] else ''))
    print(f"  -> H_XR [{tag}] {lbl}: {'PASS' if df['pass'].any() else 'FAIL'}")
    return df


def secondary(res, split, dates):
    print('\n=== Secondary (no verdict): gross (price only) annualised %, 50 coins, MOM sign (REV = minus) ===')
    print('  score     ' + '  '.join(f'H{h:<2d} gross(t)  turn/d  breakeven bp/side' for h in HOLDS))
    for s in SCORES:
        parts = []
        for h in HOLDS:
            x = res[(s, 'MOM', h, '50')]
            g = x['gross']
            parts.append(f"{g.mean()*36500:+6.1f}({g.mean()/(g.std(ddof=1)/np.sqrt(len(g))):+.1f}) {x['turn'].mean():5.2f} "
                         f"{abs(g.mean())/max(x['turn'].mean(),1e-12)*1e4:6.2f}")
        print(f'  {s:8s}  ' + '   '.join(parts))
    print('\n  per-year net annualised %, best 6 by full-period t (50 coins):')
    years = dates.year
    best = sorted(STRATS, key=lambda k: -res[(*k, '50')]['net'].mean() / res[(*k, '50')]['net'].std(ddof=1))[:6]
    for k in best:
        x = res[(*k, '50')]['net']
        print(f'   {k[0]:7s} {k[1]} H{k[2]:<2d} ' + ' '.join(f'{y}:{x[years == y].mean()*36500:+6.1f}' for y in sorted(set(years))))


# ---------------------------------------------------------------- self-test
def selftest():
    print('SELFTEST')
    idx, coins, C, F, A = load_panel()
    S, lr = scores(C, A)
    t0 = len(C) // 2
    C2 = C.copy()
    rng = np.random.default_rng(1)
    C2[t0 + 1:] *= np.exp(rng.normal(0, 0.05, C2[t0 + 1:].shape)).cumprod(0)
    S2, _ = scores(C2, A)
    for k in SCORES:
        a, b = S[k][:t0 + 1], S2[k][:t0 + 1]
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[np.isfinite(a)], b[np.isfinite(b)]), k
    print('  no look-ahead in scores: OK (future prices perturbed after t0, scores up to t0 unchanged)')
    # targets: row sums and per-side gross
    R1 = np.full_like(C, np.nan)
    R1[:-1] = C[1:] / C[:-1] - 1
    tg = targets(S['RES24'], np.isfinite(R1), MIN_COINS)
    live = np.abs(tg).sum(1) > 0
    assert np.allclose(tg[live].sum(1), 0) and np.allclose(np.abs(tg[live]).sum(1), 1)
    print(f'  targets dollar-neutral, gross 1 on {live.sum()} live hours: OK')
    # brute-force ranking on a few rows
    for t in rng.choice(np.where(live)[0], 50, replace=False):
        s = S['RES24'][t]
        ok = np.isfinite(s) & np.isfinite(R1[t])
        k = max(1, int(ok.sum() * FRAC))
        order = [j for j in np.argsort(np.where(ok, s, np.inf), kind='stable') if ok[j]]
        assert set(np.where(tg[t] < 0)[0]) == set(order[:k]) and set(np.where(tg[t] > 0)[0]) == set(order[-k:])
    print('  ranking matches brute force on 50 random hours: OK')
    # engine vs plain loop
    dF = np.full_like(F, np.nan)
    dF[:-1] = F[1:] - F[:-1]
    w = hold_book(tg, 24, np.isfinite(R1))
    g, f, c, dw = pnl(w, np.nan_to_num(R1), np.nan_to_num(dF), COST_SIDE)
    sl = slice(30000, 30500)
    prev = w[sl.start - 1]
    for t in range(sl.start, sl.stop):
        wt = np.mean([tg[max(t - j, 0)] if t - j >= 0 else np.zeros(len(coins)) for j in range(24)], 0)
        assert np.allclose(wt, w[t])
        gg = sum(wt[j] * R1[t, j] for j in range(len(coins)) if wt[j] != 0)
        ff = sum(wt[j] * dF[t, j] for j in range(len(coins)) if wt[j] != 0)
        cc = COST_SIDE * np.abs(wt - prev).sum()
        assert np.isclose(gg, g[t]) and np.isclose(ff, f[t]) and np.isclose(cc, c[t])
        prev = wt
    print('  book/P&L engine matches a plain loop on 500 hours: OK')
    assert not np.any((w != 0) & ~np.isfinite(R1)), 'position on a coin without a next return'
    print('  no position without a next-bar return: OK')
    print('SELFTEST OK')


def main():
    if MODE == 'selftest':
        selftest()
        return
    if MODE == 'dry':
        res, split, dates, mkt_d = run(shift_seed=DRY_SEED)
        report(res, split, dates, mkt_d, f'dry{DRY_SEED}')
        report(res, split, dates, mkt_d, f'dry{DRY_SEED}', cost_zero=True)
        return
    res, split, dates, mkt_d = run()
    df = report(res, split, dates, mkt_d, 'REAL')
    dz = report(res, split, dates, mkt_d, 'REAL', cost_zero=True)
    secondary(res, split, dates)
    df.to_csv(os.path.join(OUT, 'xs_short_XR_tests.csv'), index=False)
    dz.to_csv(os.path.join(OUT, 'xs_short_XR_tests_cost0.csv'), index=False)
    pd.DataFrame({f'{s}|{d}|{h}': res[(s, d, h, '50')]['net'] for s, d, h in STRATS}, index=dates).to_csv(
        os.path.join(OUT, 'xs_short_XR_daily.csv'))
    print(f"\nH_XR VERDICT: {'PASS' if df['pass'].any() else 'FAIL'}")


if __name__ == '__main__':
    main()
