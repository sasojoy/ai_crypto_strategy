"""
PRE-REGISTERED TEST, round 19 XG (RESEARCH_FINDINGS.md "第十九輪"). DEV WINDOW ONLY (2020-01..2025-12, 50 coins).
Round-18 cross-sectional MOM book, traded only while a "hot market" gate is on, flat otherwise.

Known contamination (stated in the registration): round 18's per-year results were seen before this was
written; the MOM spread sat in 2020-21 and 2024, the years the funding gate is mostly on. A DEV pass is
therefore only a ticket to the clean data (2026 + the 54 new coins), never a result by itself.

Book, scores, costs: imported unchanged from the frozen round-18 script (prereg_xs_short.py, SHA 7407265E...).
Only MOM, H in {24, 48}: 11 scores x 2 holds = 22 books, under 2 gates = 44 strategies.
Gate applies to NEW targets: target(t) x on(t); held sub-books run off within H hours (no forced close).
  GF  funding gate (round 8 definition, T.GATE): BTC mean daily funding over the last 30 days x 365 > 10 %,
      value of the previous UTC day (dev funding file only).
  GP  price-only gate: equal-weight 50-coin index (mean hourly log return) summed over the last 720 hours > 0.
Test H_XG: round-8 reality check on daily net (flat days = 0) over the 44, alpha 0.05; pass = adjusted p < 0.05
AND net > 0 in 2020-23 and in 2024-25 for the 50-, 15- and 35-coin books.
Calibration: as round 18 (score panel shifted 25-75 % in time, gates NOT shifted), registered cost and cost 0.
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

import prereg_xs_short as X  # noqa: E402
import prereg_ta_library as T  # noqa: E402
from dev_coin_personality import ORIGINAL, MAJORS  # noqa: E402

HOLDS = [24, 48]
GATES = ['GF', 'GP']
STRATS = [(g, s, h) for g in GATES for s in X.SCORES for h in HOLDS]
ALPHA, SEED = 0.05, 20261204


def funding_gate(idx):
    f = pd.read_csv(os.path.join(T.CACHE, 'funding_basket', 'BTC_USDT_funding.csv'))
    f['timestamp'] = pd.to_datetime(f['timestamp'], format='mixed').dt.floor('s')
    f = f.drop_duplicates('timestamp').set_index('timestamp').sort_index()['funding_rate']
    f = f[f.index < T.END]
    ann = f.resample('1D').sum().rolling(30).mean() * 365
    prev = ann.shift(1)                                    # value of the previous UTC day
    close_day = (idx + pd.Timedelta(hours=1)).floor('D')   # day of the bar's close
    v = prev.reindex(close_day).values
    return np.where(np.isfinite(v), v > T.GATE, False)


def price_gate(lr):
    cnt = np.isfinite(lr).sum(1)
    mr = np.where(cnt >= 2, np.nansum(lr, 1) / np.maximum(cnt, 1), np.nan)
    s = X.ksum(mr[:, None], 720)[:, 0]
    return np.where(np.isfinite(s), s > 0, False)


def run(shift_seed=None):
    idx, coins, C, F, A = X.load_panel()
    S, lr = X.scores(C, A)
    n, N = C.shape
    gates = {'GF': funding_gate(idx), 'GP': price_gate(lr)}
    if shift_seed is not None:
        rng_s = np.random.default_rng(shift_seed)
        sh = int(rng_s.uniform(0.25, 0.75) * n)
        alive = np.isfinite(C)
        S = {k: np.where(alive, np.roll(v, sh, axis=0), np.nan) for k, v in S.items()}
        print(f'DRY seed {shift_seed}: score panel shifted by {sh} hours (gates not shifted)')
    R1 = np.full_like(C, np.nan)
    R1[:-1] = C[1:] / C[:-1] - 1
    dF = np.full_like(F, np.nan)
    dF[:-1] = F[1:] - F[:-1]
    valid_next = np.isfinite(R1)
    close_next = idx + pd.Timedelta(hours=2)
    day = ((close_next - T.START) / pd.Timedelta(days=1)).astype(int).values
    nd = day.max() + 1
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(nd), 'D'))
    keep_d = (np.arange(nd) >= T.FIRST_DAY) & (days < T.END)
    split = days[keep_d] >= T.SPLIT
    basket = np.array([c in set(ORIGINAL + MAJORS) for c in coins])
    subsets = {'50': (np.ones(N, bool), X.MIN_COINS), '15': (basket, X.MIN_SUB), '35': (~basket, X.MIN_SUB)}
    on_day = {g: np.bincount(day, gates[g].astype(float), minlength=nd)[keep_d] > 0 for g in GATES}
    res = {}
    for sname in X.SCORES:
        for sub, (cols, mc) in subsets.items():
            tg0 = X.targets(S[sname], cols[None, :] & valid_next, mc)
            for g in GATES:
                tg = tg0 * gates[g][:, None]
                for H in HOLDS:
                    w = X.hold_book(tg, H, valid_next)
                    gr, f, c, dw = X.pnl(w, np.nan_to_num(R1), np.nan_to_num(dF), X.COST_SIDE)
                    d = lambda v: np.bincount(day, v, minlength=nd)[keep_d]  # noqa: E731
                    gd, fd, cd = d(gr), d(f), d(c)
                    res[(g, sname, H, sub)] = dict(gross=gd, fund=fd, cost=cd, net=gd - fd - cd, turn=d(dw))
    return res, split, days[keep_d], on_day, gates


def report(res, split, dates, on_day, tag, cost_zero=False):
    rng = np.random.default_rng(SEED)
    ser = lambda x: (x['gross'] - x['fund']) if cost_zero else x['net']  # noqa: E731
    D = np.column_stack([ser(res[(g, s, h, '50')]) for g, s, h in STRATS])
    t, p_adj, crit = X.rc(D, rng, tag)
    rows = []
    for i, (g, s, h) in enumerate(STRATS):
        r = {'gate': g, 'score': s, 'hold': h, 't': t[i], 'p_adj': p_adj[i]}
        for sub in ('50', '15', '35'):
            x = ser(res[(g, s, h, sub)])
            r[f'a{sub}_early'] = x[~split].mean() * 36500
            r[f'a{sub}_late'] = x[split].mean() * 36500
        x = res[(g, s, h, '50')]
        on = on_day[g]
        r['ann_net'] = x['net'].mean() * 36500
        r['ann_net_on'] = x['net'][on].mean() * 36500
        r['ann_gross_on'] = x['gross'][on].mean() * 36500
        r['ann_cost'] = x['cost'].mean() * 36500
        r['sharpe'] = x['net'].mean() / x['net'].std(ddof=1) * np.sqrt(365)
        cells = [r[f'a{sub}_{p}'] for sub in ('50', '15', '35') for p in ('early', 'late')]
        r['cells_pos'] = bool(np.all(np.array(cells) > 0))
        r['pass'] = bool(p_adj[i] < ALPHA and r['cells_pos'])
        rows.append(r)
    df = pd.DataFrame(rows)
    lbl = 'COST 0' if cost_zero else 'REGISTERED COST'
    print(f'\n=== H_XG [{tag}] {lbl}: {len(D)} days, {len(STRATS)} strategies; gate-on days GF={on_day["GF"].sum()} '
          f'GP={on_day["GP"].sum()} ===')
    print(f'  critical t (adjusted p < {ALPHA}): {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < alpha: '
          f'{(p_adj < ALPHA).sum()}   all six cells > 0: {df.cells_pos.sum()}   PASS: {df["pass"].sum()}')
    print('  top 12 by t (net %/yr over all days; cells 50/15/35 x 2020-23/2024-25):')
    for _, r in df.sort_values('t', ascending=False).head(12).iterrows():
        print(f"   {r.gate} {r.score:7s} H{r.hold:<2d} t={r.t:+.2f} p_adj={r.p_adj:.3f} net={r.ann_net:+6.1f}% "
              f"(on-days {r.ann_net_on:+6.1f}%, gross on {r.ann_gross_on:+6.1f}%) cost={r.ann_cost:5.1f}% Sharpe={r.sharpe:+.2f} "
              f"cells={r.a50_early:+.0f}/{r.a50_late:+.0f} {r.a15_early:+.0f}/{r.a15_late:+.0f} {r.a35_early:+.0f}/{r.a35_late:+.0f}"
              + ('  PASS' if r['pass'] else ''))
    print(f"  -> H_XG [{tag}] {lbl}: {'PASS' if df['pass'].any() else 'FAIL'}")
    return df


def secondary(res, dates, on_day):
    print('\n=== Secondary (no verdict): per-year net %/yr over all days, 50 coins ===')
    yrs = dates.year
    for g in GATES:
        print(f'  gate {g}: on days per year ' + ' '.join(f'{y}:{on_day[g][yrs == y].sum()}' for y in sorted(set(yrs))))
        for s in ('DIST80', 'DIST20', 'ZRES72', 'RES72', 'RET72'):
            for h in HOLDS:
                x = res[(g, s, h, '50')]['net']
                print(f'    {s:7s} H{h:<2d} ' + ' '.join(f'{y}:{x[yrs == y].mean()*36500:+6.1f}' for y in sorted(set(yrs))))


def selftest():
    print('SELFTEST')
    idx, coins, C, F, A = X.load_panel()
    S, lr = X.scores(C, A)
    gf, gp = funding_gate(idx), price_gate(lr)
    # gates must not depend on the future: perturb prices after t0, GP up to t0 unchanged
    t0 = len(C) // 2
    C2 = C.copy()
    C2[t0 + 1:] *= 1.5
    _, lr2 = X.scores(C2, A)
    assert np.array_equal(price_gate(lr2)[:t0 + 1], gp[:t0 + 1])
    # funding gate at a bar uses the previous UTC day only: recompute one value by hand
    f = pd.read_csv(os.path.join(T.CACHE, 'funding_basket', 'BTC_USDT_funding.csv'))
    f['timestamp'] = pd.to_datetime(f['timestamp'], format='mixed').dt.floor('s')
    f = f.drop_duplicates('timestamp').set_index('timestamp').sort_index()['funding_rate']
    for t in (20000, 35000, 50000):
        d = (idx[t] + pd.Timedelta(hours=1)).floor('D')
        win = f[(f.index >= d - pd.Timedelta(days=30)) & (f.index < d)]
        assert (win.sum() / 30 * 365 > T.GATE) == gf[t], t
    print(f'  gates causal, funding gate recomputed by hand: OK  (on share GF {gf.mean():.2f}, GP {gp.mean():.2f})')
    # ungated targets x all-on gate reproduce round 18
    R1 = np.full_like(C, np.nan)
    R1[:-1] = C[1:] / C[:-1] - 1
    v = np.isfinite(R1)
    tg = X.targets(S['DIST80'], v, X.MIN_COINS)
    assert np.array_equal(X.hold_book(tg * np.ones(len(C), bool)[:, None], 48, v), X.hold_book(tg, 48, v))
    w = X.hold_book(tg * gf[:, None], 48, v)
    off_long = ~np.convolve(gf.astype(int), np.ones(48, int))[:len(gf)].astype(bool)
    assert np.all(np.abs(w[off_long]).sum(1) == 0), 'position more than 48 h after the gate closed'
    print('  all-on gate reproduces round 18; no position later than 48 h after the gate closes: OK')
    print('SELFTEST OK')


def main():
    if MODE == 'selftest':
        selftest()
        return
    if MODE == 'dry':
        res, split, dates, on_day, _ = run(shift_seed=DRY_SEED)
        report(res, split, dates, on_day, f'dry{DRY_SEED}')
        report(res, split, dates, on_day, f'dry{DRY_SEED}', cost_zero=True)
        return
    res, split, dates, on_day, _ = run()
    df = report(res, split, dates, on_day, 'REAL')
    report(res, split, dates, on_day, 'REAL', cost_zero=True)
    secondary(res, dates, on_day)
    df.to_csv(os.path.join(X.OUT, 'xs_gated_XG_tests.csv'), index=False)
    print(f"\nH_XG VERDICT: {'PASS' if df['pass'].any() else 'FAIL'}")


if __name__ == '__main__':
    main()
