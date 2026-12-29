"""
PRE-REGISTERED TEST, round 32 BX (RESEARCH_FINDINGS.md "第三十二輪"). DEV DATES ONLY (2020-01..2025-12).
Three steps on a different phenomenon: tight box -> breakout -> retest of the broken level (holds / fails).
Usage: prereg_ta_box.py selftest | dry <seed> | run

Why: the staged idea (user, 2026-12-04) was tried on shocks in rounds 30-31; this is its textbook use. The
breakout bar is NOT traded. The entry is at the retest of the level (not a chase), and the same breakout leads
to a trade with it (the level held) or against it (the breakout failed).
Known before the run: breakout closes entered at once are negative on the 54 new coins (rounds 24, 27); pulling
a v7 signal back to a limit order showed heavy adverse selection (2026-09-30); the 4H squeeze breakout failed.

4H bars (frozen builders), both pools (50 DEV coins, 54 new coins, rows before 2026).
STEP 1, the box and its break at bar t0: HH / LL = highest high / lowest low of the 18 bars before t0 (3 days);
  tight = HH - LL <= 4 x the mean true range of the 100 bars that end where the box begins;
  UP: close(t0) > HH.  DN: close(t0) < LL (mirrored below). A = ATR(14) at t0.
STEP 2-3, bars t0+1 .. t0+9, the first of:
  FAIL: close < HH - 0.5 A                                   -> trade AGAINST the breakout at that close
  HOLD: low <= HH + 0.25 A and HH < close <= HH + 1.0 A      -> trade WITH the breakout at that close
        HOLDDRY = HOLD and the mean volume of the bars since t0 is below the volume of the breakout bar.
Exit: stop 1.5 ATR (T) or 3 ATR (W), no target, exit at the close after 12 bars (48 h); cost 0.14 %, funding
paid, one trade per series per coin at a time, 1R = the stop distance (frozen kernel).
Series: {UP, DN} x {HOLD, HOLDDRY, FAIL} x {T, W} = 12. Reference: ALLBAR per side and exit.
H_BX: round-8 reality check on the 104-coin daily raw R sum (>= 300 trades in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2020-23 and 2024-25 in the 50 pool AND in the 54 pool.
Secondary (no verdict): excess over ALLBAR, per-year raw R, total against the best 5 days, share of breakouts
that end in each branch.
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
EXITS = [('T', 1.5, 0.0, 12), ('W', 3.0, 0.0, 12)]
SIGS = [(d, br) for d in ('UP', 'DN') for br in ('HOLD', 'HOLDDRY', 'FAIL')]
SIDE = {(d, br): (1 if d == 'UP' else -1) * (-1 if br == 'FAIL' else 1) for d, br in SIGS}
SERIES = [(f'{d}>{br}', 'L' if SIDE[(d, br)] > 0 else 'S', e[0]) for d, br in SIGS for e in EXITS] \
    + [(f'ALLBAR-{s}', s, e[0]) for s in 'LS' for e in EXITS]
NT = 12
ALPHA, SEED, MIN_TR, WARM = 0.05, 20261219, 300, SK.WARM
BOX, REF, TIGHT, WATCH, FAILB, TOUCH, NEAR = 18, 100, 4.0, 9, 0.5, 0.25, 1.0
ND = SH.ND


def breakouts(h, l, c):
    """(up, dn, HH, LL): tight-box breaks at every bar, from bars before it only (plus its own close)."""
    hs, ls = pd.Series(h), pd.Series(l)
    pc = np.r_[np.nan, c[:-1]]
    tr = pd.Series(np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc))))
    hh, ll = hs.rolling(BOX).max().shift(1).values, ls.rolling(BOX).min().shift(1).values
    ref = tr.rolling(REF).mean().shift(BOX + 1).values
    tight = (hh - ll) <= TIGHT * ref
    return tight & (c > hh), tight & (c < ll), hh, ll


def staged(h, l, c, v, atr):
    n = len(c)
    out = {k: np.zeros(n, bool) for k in SIGS}
    up, dn, hh, ll = breakouts(h, l, c)
    for d, ev in (('UP', up), ('DN', dn)):
        H, L, C, lev = (h, l, c, hh) if d == 'UP' else (-l, -h, -c, -ll)   # DN: mirrored, everything as an up-break
        for t0 in np.where(ev)[0]:
            a = atr[t0]
            if not a > 0:
                continue
            for t in range(t0 + 1, min(t0 + WATCH, n - 1) + 1):
                if C[t] < lev[t0] - FAILB * a:
                    out[(d, 'FAIL')][t] = True
                    break
                if L[t] <= lev[t0] + TOUCH * a and lev[t0] < C[t] <= lev[t0] + NEAR * a:
                    out[(d, 'HOLD')][t] = True
                    out[(d, 'HOLDDRY')][t] = v[t0 + 1:t + 1].mean() < v[t0]
                    break
    return out, up, dn


def signals(df, a, atr, rng=None):
    out, up, dn = staged(a['high'], a['low'], a['close'], df['volume'].values.astype(float), atr)
    if rng is not None:
        out = {key: rng.random(len(df)) < x[WARM:].mean() for key, x in out.items()}
    return {key: np.ascontiguousarray(x) for key, x in out.items()}, up, dn


def build(dry_seed=None):
    S = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    N = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    shocks, fired = np.zeros(len(SIGS)), np.zeros(len(SIGS))
    todo = [(b, '50') for b in SH.universe()] + [(b, '54') for b in SH.NEW]
    for ci, (b, pool) in enumerate(todo):
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == '50' else SH.frame_new(b)
        o, h, l, c = a['open'], a['high'], a['low'], a['close']
        sig, up, dn = signals(df, a, atr, np.random.default_rng(1000 * (1 + dry_seed) + ci) if dry_seed is not None else None)
        for j, (d, br) in enumerate(SIGS):
            shocks[j] += (up if d == 'UP' else dn)[WARM:].sum()
            fired[j] += sig[(d, br)][WARM:].sum()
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
    print(f'\n=== H_BX [{tag}]: {len(D)} days, {NT} series ({int(ok.sum())} with enough trades) ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t):.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    print('  share of breakouts that end in the branch: ' + '  '.join(f'{d}>{br} {100 * fired[j] / max(shocks[j], 1):.0f}% of {int(shocks[j])}' for j, (d, br) in enumerate(SIGS)))
    for k in range(len(SERIES)):
        ref = ref_of(k)
        tot, ntot = (S['50'] + S['54'])[:, k], (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[keep & (days.year == y)].sum()/max(ntot[keep & (days.year == y)].sum(), 1):+.3f}' for y in range(2020, 2026))
        head = f't={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else 'reference           '
        print(f'   {"|".join(SERIES[k]):20s} {head} n={int(n[k]):7d} (50:{int(N["50"][keep][:, k].sum())} 54:{int(N["54"][keep][:, k].sum())}) R/trade={tot[keep].sum()/max(n[k], 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  excess ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, ref])
              + f'  {yr}  total {tot[keep].sum():+.0f}R best5days {np.sort(tot[keep])[-5:].sum():+.0f}R' + ('  PASS' if k < NT and passed[k] else ''))
    print(f"  -> H_BX [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def selftest():
    def path(tail, vols):
        base = 100 + 0.08 * (-1.0) ** np.arange(200)            # zig-zag with true range 0.26: 4 x 0.26 admits the 0.3 box, not the range after the break
        box = 100 + 0.05 * (-1.0) ** np.arange(BOX)             # ... then 18 quiet bars: the box, HH = 100.15
        c = np.r_[base, box, 101.0, 100.15 + np.array(tail, float)]
        return c + 0.1, c - 0.1, c, np.r_[np.ones(200 + BOX), 5.0, vols], np.full(len(c), 1.0)
    t0 = 200 + BOX
    def run(tail, vols):                                        # noqa: E306
        h, l, c, v, atr = path(tail, vols)
        s, up, dn = staged(h, l, c, v, atr)
        assert up[t0] and up.sum() == 1 and not dn.any()
        return {k: list(np.where(x)[0] - t0) for k, x in s.items() if x.any()}
    assert run([1.5, 0.3, 0.9], [1, 1, 1]) == {('UP', 'HOLD'): [2], ('UP', 'HOLDDRY'): [2]}     # bar 1 far above, bar 2 low 0.2 above the level, close near
    assert run([0.3, 0.9], [9, 1]) == {('UP', 'HOLD'): [1]}                                      # retest on heavier volume: not DRY
    assert run([1.5, -0.6, 0.5], [1, 1, 1]) == {('UP', 'FAIL'): [2]}                             # closes 0.6 A below the level
    assert run([1.5, -0.2, 0.3], [1, 1, 1]) == {("UP", "HOLD"): [3], ("UP", "HOLDDRY"): [3]}     # dips inside (not a fail), then a bar that touches and closes back above
    assert run([1.5] * 9 + [0.3], [1] * 10) == {}                                               # retest only on bar 10: outside the watch
    h, l, c, v, atr = path([1.5, 0.3, 0.9], [1, 1, 1])
    s, up, dn = staged(200 - l, 200 - h, 200 - c, v, atr)
    assert dn[t0] and list(np.where(s[('DN', 'HOLD')])[0] - t0) == [2] and not s[('UP', 'HOLD')].any()
    df, a, atr, fcum, close_t = X.coin_frame('ETH', '4h')
    sig, up, dn = signals(df, a, atr)
    cut = len(df) - 300
    part, _, _ = signals(df.iloc[:cut + 1], {k: x[:cut + 1] for k, x in a.items()}, atr[:cut + 1])
    assert all((part[k] == sig[k][:cut + 1]).all() for k in sig)
    assert all(SERIES[ref_of(k)][1] == SERIES[k][1] and SERIES[ref_of(k)][2] == SERIES[k][2] and SERIES[ref_of(k)][0].startswith('ALLBAR') for k in range(len(SERIES)))
    print(f'SELFTEST OK: 5 hand-built paths + mirror, no look-ahead on ETH, reference mapping; ETH breakouts up {int(up.sum())} dn {int(dn.sum())}, signals { {">".join(k): int(x.sum()) for k, x in sig.items()} }')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        seed = DRY_SEED if MODE == 'dry' else None
        report(*build(seed), f'dry{seed}' if MODE == 'dry' else 'REAL')
