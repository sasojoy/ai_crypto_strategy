"""
PRE-REGISTERED TEST, round 30 ST (RESEARCH_FINDINGS.md "第三十輪"). DEV DATES ONLY (2020-01..2025-12).
Three-step setups: a shock (step 1), how the market digests it (step 2), a confirming close (step 3) that decides
the direction and the entry. Usage: prereg_ta_staged.py selftest | dry <seed> | run

Why: the user's objection of 2026-12-04 - every rule so far went long or short on the bar where one phenomenon
appeared; the phenomenon is only the first step and the entry should come from what the market does next.
Rounds 28-29 entered on the shock bar itself. Here the same shock only opens a watch window.
Known from round 28 on the same dates (contamination): on the shock bar, fading a drop earned +0.08R (few days),
fading a pump lost 0.07-0.11R, coin-specific drops kept falling. A pass only qualifies for a separate 2026 test.

4H bars (frozen builders), both pools (50 DEV coins, 54 new coins, rows before 2026).
STEP 1, the shock at bar t0 (round 28's z, imported): DROP k: z crosses below -k; PUMP k: z crosses above +k.
  P0 = close 6 bars before t0, C0 = close of t0, move = |P0 - C0|,
  L0 = lowest low / H0 = highest high of the 6 bars ending at t0.
STEP 2, digestion: bars t0+1 .. t-1, at least 2 of them, at most 11 (the trigger bar t is t0+3 .. t0+12).
  hi2 / lo2 = highest high / lowest low of the digestion bars. The watch ends at the first trigger, at t0+12,
  or when the next shock of the same kind starts.
STEP 3, the trigger at bar t (entry at its close):
  DROP -> REV  long : no close below L0 since t0, and close(t) > hi2            (the low held, the range breaks up)
  DROP -> CONT short: the bounce stayed small, (hi2 - C0) / move < 0.382, and close(t) < L0 for the first time
  PUMP -> CONT long : the pullback stayed small, (C0 - lo2) / move < 0.382, and close(t) > H0 for the first time
  PUMP -> REV  short: no close above H0 since t0, and close(t) < lo2            (the high held, the range breaks down)
  A close beyond L0 (H0) during the first two bars after the shock kills the watch.
Exit: stop 3 ATR(14, 4H), no target, exit at the close after 6 or 12 bars (24 / 48 h), cost 0.14 %, funding
paid, one trade per series per coin at a time, 1R = 3 ATR (frozen kernel).
Series: 4 setups x k {2, 3} x hold {6, 12} = 16. Reference: ALLBAR per side.
H_ST: round-8 reality check on the 104-coin daily raw R sum (>= 300 trades in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2020-23 and 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): excess over ALLBAR, per-year raw R, total R against the best 5 days, and what share of
shocks ends in each branch.
Calibration (dry <seed>): each setup's signals replaced by random bars at the same rate per coin.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.argv = sys.argv[:1]

import prereg_ta_shock as SK  # noqa: E402  (frozen round 28: zscore; imports the frozen builders)

SH, T, X = SK.SH, SK.T, SK.X
EXITS = [('H6', 3.0, 0.0, 6), ('H12', 3.0, 0.0, 12)]
SETUPS = [('DROP', 'REV', 1), ('DROP', 'CONT', -1), ('PUMP', 'CONT', 1), ('PUMP', 'REV', -1)]
KS = (2, 3)
SIGS = [(ev, br, k) for ev, br, _ in SETUPS for k in KS]
SIDE = {(ev, br, k): s for ev, br, s in SETUPS for k in KS}
SERIES = [(f'{ev}{k}>{br}', 'L' if SIDE[(ev, br, k)] > 0 else 'S', e[0]) for ev, br, k in SIGS for e in EXITS] \
    + [(f'ALLBAR-{s}', s, e[0]) for s in 'LS' for e in EXITS]
NT = 16
ALPHA, SEED, MIN_TR, WARM, LB, DMIN, WMAX, FIB = 0.05, 20261217, 300, SK.WARM, 6, 2, 12, 0.382
ND = SH.ND


def staged(h, l, c, z, k):
    """Signals of the four setups for threshold k; plain loops over the shocks (a few hundred per coin)."""
    n = len(c)
    out = {b: np.zeros(n, bool) for b in (('DROP', 'REV'), ('DROP', 'CONT'), ('PUMP', 'CONT'), ('PUMP', 'REV'))}
    zp = np.r_[np.nan, z[:-1]]
    for kind, ev in (('DROP', (z <= -k) & (zp > -k)), ('PUMP', (z >= k) & (zp < k))):
        starts = np.where(ev)[0]
        H, L, C = (h, l, c) if kind == 'DROP' else (-l, -h, -c)   # PUMP: the mirrored price, everything as a drop
        for i, t0 in enumerate(starts):
            if t0 < LB:
                continue
            end = min(t0 + WMAX, n - 1, starts[i + 1] - 1 if i + 1 < len(starts) else n)
            p0, c0, l0 = C[t0 - LB], C[t0], L[t0 - LB + 1:t0 + 1].min()
            move = p0 - c0
            if not move > 0:
                continue
            broken = False                                      # a close below L0 has happened
            for t in range(t0 + 1, end + 1):
                first_break = (C[t] < l0) and not broken
                if t >= t0 + DMIN + 1:
                    hi2 = H[t0 + 1:t].max()
                    if not broken and C[t] >= l0 and C[t] > hi2:
                        out[(kind, 'REV')][t] = True
                        break
                    if first_break and (hi2 - c0) / move < FIB:
                        out[(kind, 'CONT')][t] = True
                        break
                if C[t] < l0:
                    if t < t0 + DMIN + 1:
                        break                                   # broke before two digestion bars: watch dead
                    broken = True
                    break                                       # first break without a small bounce: nothing left to trigger
    return out


def signals(df, a, rng=None):
    z = SK.zscore(df['close']).values
    out = {}
    for k in KS:
        s = staged(a['high'], a['low'], a['close'], z, k)
        for (ev, br), x in s.items():
            out[(ev, br, k)] = x
    if rng is not None:
        out = {key: rng.random(len(df)) < x[WARM:].mean() for key, x in out.items()}
    return {key: np.ascontiguousarray(x) for key, x in out.items()}, z


def build(dry_seed=None):
    S = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    N = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    shocks, fired = np.zeros(len(SIGS)), np.zeros(len(SIGS))
    todo = [(b, '50') for b in SH.universe()] + [(b, '54') for b in SH.NEW]
    for ci, (b, pool) in enumerate(todo):
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == '50' else SH.frame_new(b)
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        sig, z = signals(df, a, np.random.default_rng(1000 * (1 + dry_seed) + ci) if dry_seed is not None else None)
        zp = np.r_[np.nan, z[:-1]]
        for j, (ev, br, k) in enumerate(SIGS):
            e = ((z <= -k) & (zp > -k)) if ev == 'DROP' else ((z >= k) & (zp < k))
            shocks[j] += e[WARM:].sum()
            fired[j] += sig[(ev, br, k)][WARM:].sum()
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        col = 0
        for key in SIGS + ['ALL-L', 'ALL-S']:
            side = (1 if key == 'ALL-L' else -1) if isinstance(key, str) else SIDE[key]
            for _, slm, tpm, hold in EXITS:
                s = np.ones(len(c), bool) if isinstance(key, str) else sig[key]
                idx, out = T.run_system(s, side, o, h, l, c, atr, fcum, slm, tpm, hold, T.COST, WARM)
                if len(idx):
                    S[pool][:, col] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                    N[pool][:, col] += np.bincount(day[idx], minlength=ND + 1)[:ND]
                col += 1
    return S, N, shocks, fired


def ref_of(col):
    return NT + (0 if SERIES[col][1] == 'L' else 2) + col % 2


def report(S, N, shocks, fired, tag):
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
    print(f'\n=== H_ST [{tag}]: {len(D)} days, {NT} series ({int(ok.sum())} with enough trades) ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    print('  share of shocks that end in the branch: ' + '  '.join(f'{ev}{k}>{br} {100 * fired[j] / max(shocks[j], 1):.0f}% of {int(shocks[j])}' for j, (ev, br, k) in enumerate(SIGS)))
    for k in range(len(SERIES)):
        ref = ref_of(k)
        tot, ntot = (S['50'] + S['54'])[:, k], (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[keep & (days.year == y)].sum()/max(ntot[keep & (days.year == y)].sum(), 1):+.3f}' for y in range(2020, 2026))
        head = f't={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else 'reference           '
        print(f'   {"|".join(SERIES[k]):20s} {head} n={int(n[k]):7d} (50:{int(N["50"][keep][:, k].sum())} 54:{int(N["54"][keep][:, k].sum())}) R/trade={tot[keep].sum()/max(n[k], 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  excess ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, ref])
              + f'  {yr}  total {tot[keep].sum():+.0f}R best5days {np.sort(tot[keep])[-5:].sum():+.0f}R' + ('  PASS' if k < NT and passed[k] else ''))
    print(f"  -> H_ST [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def selftest():
    # hand-built paths: 300 quiet bars, one bar that drops 1.0 (the shock, t0 = 300), then different continuations
    def path(tail):
        rng = np.random.default_rng(5)
        base = 100 + np.cumsum(rng.normal(0, 0.05, 300))
        c = np.r_[base, base[-1] - 1.0, base[-1] - 1.0 + np.array(tail, float)]
        return c + 0.1, c - 0.1, c                              # high, low, close
    t0 = 300
    def run(tail):                                              # noqa: E306
        h, l, c = path(tail)
        z = SK.zscore(pd.Series(c)).values
        assert z[t0] <= -3 < z[t0 - 1]
        s = staged(h, l, c, z, 3)
        return {key: list(np.where(x)[0] - t0) for key, x in s.items() if key[0] == 'DROP' and x.any()}
    assert run([0.3, 0.2, 0.6, 0.5]) == {('DROP', 'REV'): [3]}                 # held, closes above the range of bars 1-2 at bar 3
    assert run([0.2, 0.1, 0.0, -0.5, -1.0]) == {('DROP', 'CONT'): [4]}         # small bounce, first close below L0 at bar 4
    assert run([-0.5, 0.5, 1.0, 2.0]) == {}                                    # broke the low on bar 1: watch dead
    assert run([3.0, 2.5, 2.0, 1.0, -0.5]) == {}                               # bounce of 50 %: no CONT, never above hi2: no REV
    assert run([0.3, 0.6, 0.2, 0.25, 0.3]) == {}                               # nothing inside the first bars; later closes stay under hi2
    h, l, c = path([0.3, 0.2, 0.6, 0.5])                                       # mirror: the same path upside down is a PUMP
    z = SK.zscore(pd.Series(200 - c)).values
    s = staged(200 - l, 200 - h, 200 - c, z, 3)
    assert list(np.where(s[('PUMP', 'REV')])[0] - t0) == [3] and not s[('PUMP', 'CONT')].any()
    df, a, atr, fcum, close_t = X.coin_frame('ETH', '4h')
    sig, _ = signals(df, a)
    cut = len(df) - 300
    part, _ = signals(df.iloc[:cut + 1], {k: v[:cut + 1] for k, v in a.items()})
    assert all((part[k] == sig[k][:cut + 1]).all() for k in sig)
    assert all(SERIES[ref_of(k)][1] == SERIES[k][1] and SERIES[ref_of(k)][2] == SERIES[k][2] and SERIES[ref_of(k)][0].startswith('ALLBAR') for k in range(len(SERIES)))
    print(f'SELFTEST OK: 5 hand-built paths + mirror, no look-ahead on ETH, reference mapping; ETH signals { {"".join(map(str, k)): int(x.sum()) for k, x in sig.items()} }')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        seed = DRY_SEED if MODE == 'dry' else None
        report(*build(seed), f'dry{seed}' if MODE == 'dry' else 'REAL')
