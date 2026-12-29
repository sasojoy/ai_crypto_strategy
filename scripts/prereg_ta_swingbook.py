"""
PRE-REGISTERED TEST, round 41 LS (RESEARCH_FINDINGS.md "第四十一輪"). DEV DATES ONLY (2020-01..2025-12).
Round 40's daily long picks and short picks traded together as one book per hold.
Usage: prereg_ta_swingbook.py selftest | calib <n> | run

Why: round 40 (daily story model, holds 3 / 5 / 7 days) failed at t 2.28 vs 2.59. Its long picks earn in
2023-24 and lose in 2022 and 2025; its short picks (hold 3) were positive in every year. One account that
takes both sides may be steadier across years than either side.
Contamination (heavy): I have seen round 40's result for every one of the six series, by cell and partly by
year, on these same dates. The books below are sums of those series. A pass therefore only qualifies for a
separately registered one-shot 2026 test; it is not evidence by itself.

Nothing of round 40 is changed: same features, same models, same picks, same stop (3 daily ATR), same cost
(0.14 %), same pools. Book H (H = 3, 5, 7) = all trades of the long-H series plus all trades of the short-H
series; a coin can be long and short in different series only if both models pick it (each series still holds
one trade per coin at a time). 3 books. Reference: every day long plus every day short, same H.
H_LS: round-8 reality check on the 104-coin daily raw R sum of 2022-25 of the 3 books (>= 300 trades in each
pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2022-23 and 2024-25 in the 50 pool AND in the 54 pool
       AND raw R per trade > 0 in each of the years 2022, 2023, 2024, 2025 (both pools together).
The per-year condition is new and stricter than round 40's rule; it is the point of the round.
Secondary (no verdict): each side's share of the book per year.
Calibration (calib <n>): round 40's time shift of the real picks (one offset per run for all coins and series).
At most 5 % of such runs may pass.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
NCAL = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sys.argv = sys.argv[:1]

import prereg_ta_swing as SW  # noqa: E402  (frozen round 40)
import prereg_short_both as SH  # noqa: E402  (frozen round 22: rc)

T = SW.T
HOLDS, YEARS, ND, D0, NT = SW.HOLDS, SW.YEARS, SW.ND, SW.D0, SW.NT
NB = len(HOLDS)
ALPHA, SEED, MIN_TR = 0.05, 20261228, 300
LCOL = [SW.SERIES.index(('L', h)) for h in HOLDS]
SCOL = [SW.SERIES.index(('S', h)) for h in HOLDS]


def books(S, N):
    """(ND, 2*NB) per pool: NB books of the picks, then NB reference books; plus the long part of the picks."""
    B, C, L = {}, {}, {}
    for p in ('50', '54'):
        B[p] = np.hstack([S[p][:, LCOL] + S[p][:, SCOL], S[p][:, [NT + k for k in LCOL]] + S[p][:, [NT + k for k in SCOL]]])
        C[p] = np.hstack([N[p][:, LCOL] + N[p][:, SCOL], N[p][:, [NT + k for k in LCOL]] + N[p][:, [NT + k for k in SCOL]]])
        L[p] = (S[p][:, LCOL], N[p][:, LCOL])
    return B, C, L


def report(S, N, tag, quiet=False):
    B, C, L = books(S, N)
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= D0[YEARS[0]]
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda p, m: B[p][m].sum(0) / np.maximum(C[p][m].sum(0), 1)  # noqa: E731
    cells = np.vstack([per('50', early), per('50', late), per('54', early), per('54', late)])
    tot, ntot = B['50'] + B['54'], C['50'] + C['54']
    yrs = np.vstack([tot[days.year == y].sum(0) / np.maximum(ntot[days.year == y].sum(0), 1) for y in YEARS])
    ok = ((C['50'][keep].sum(0) >= MIN_TR) & (C['54'][keep].sum(0) >= MIN_TR))[:NB]
    SH.ALPHA = ALPHA
    t, p_adj, crit = SH.rc(tot[keep][:, :NB], ok, np.random.default_rng(SEED))
    cpos = (cells[:, :NB] > 0).all(0) & ok
    ypos = (yrs[:, :NB] > 0).all(0) & ok
    passed = (p_adj < ALPHA) & cpos & ypos
    if quiet:
        return bool(passed.any()), int((p_adj < ALPHA).sum()), int((cpos & ypos).sum()), float(np.nanmax(t)) if ok.any() else np.nan, crit
    print(f'\n=== H_LS [{tag}]: {int(keep.sum())} test days (2022-25), {NB} books ({int(ok.sum())} with enough trades) ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   four years > 0: {int(ypos.sum())}   PASS: {int(passed.sum())}')
    for k in range(2 * NB):
        h = HOLDS[k % NB]
        head = f'BOOK H{h} t={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NB else f'ALL  H{h} reference          '
        print(f'   {head} n={int(ntot[keep][:, k].sum()):6d} (50:{int(C["50"][keep][:, k].sum())} 54:{int(C["54"][keep][:, k].sum())}) R/trade={tot[keep][:, k].sum()/max(ntot[keep][:, k].sum(), 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  years ' + ' '.join(f'{y}:{yrs[i, k]:+.3f}({int(ntot[days.year == y][:, k].sum())})' for i, y in enumerate(YEARS))
              + ('  PASS' if k < NB and passed[k] else ''))
    print('  R sum per year, long part / short part of each book:')
    for k, h in enumerate(HOLDS):
        ls = L['50'][0][:, k] + L['54'][0][:, k]
        print(f'   H{h}: ' + '  '.join(f'{y}: {ls[days.year == y].sum():+.1f} / {tot[days.year == y][:, k].sum() - ls[days.year == y].sum():+.1f}' for y in YEARS))
    print(f"  -> H_LS [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def selftest():
    rng = np.random.default_rng(1)
    S = {p: rng.normal(size=(ND, 2 * NT)) for p in ('50', '54')}
    N = {p: rng.integers(0, 3, size=(ND, 2 * NT)).astype(float) for p in ('50', '54')}
    B, C, L = books(S, N)
    assert SW.SERIES[LCOL[2]] == ('L', 7) and SW.SERIES[SCOL[0]] == ('S', 3)
    assert np.allclose(B['50'][:, 2], S['50'][:, LCOL[2]] + S['50'][:, SCOL[2]])                 # book H7 = long H7 + short H7
    assert np.allclose(B['54'][:, NB], S['54'][:, NT + LCOL[0]] + S['54'][:, NT + SCOL[0]])      # reference H3
    assert np.allclose(C['50'][:, 1], N['50'][:, LCOL[1]] + N['50'][:, SCOL[1]]) and np.allclose(L['54'][0][:, 1], S['54'][:, LCOL[1]])
    print('SELFTEST OK: books are the sums of round 40 long and short series of the same hold; reference likewise')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        D, coins = SW.load()
        P = SW.fit_predict(D)
        picks = np.nan_to_num(P, nan=-1.0) > 0
        if MODE == 'calib':
            rng = np.random.default_rng(41000)
            res = [report(*SW.trade(D, coins, SW.shifted(D, picks, rng.uniform(0.1, 0.9))), '', quiet=True) for _ in range(NCAL)]
            print(f'CALIB: {sum(r[0] for r in res)} of {NCAL} pass; runs with an adjusted p < 0.05: {sum(r[1] > 0 for r in res)}; runs with a book positive in 4 cells and 4 years: {sum(r[2] > 0 for r in res)}; max t range {min(r[3] for r in res):+.2f}..{max(r[3] for r in res):+.2f}; crit {min(r[4] for r in res):.2f}..{max(r[4] for r in res):.2f}')
        else:
            report(*SW.trade(D, coins, picks), 'REAL')
