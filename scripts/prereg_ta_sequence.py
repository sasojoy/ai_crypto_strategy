"""
PRE-REGISTERED TEST, round 33 SQ (RESEARCH_FINDINGS.md "第三十三輪"). DEV DATES ONLY (2020-01..2025-12).
Every three-step sequence of price and volume enumerated; the data picks which ones to trade, walk-forward.
Usage: prereg_ta_sequence.py selftest | counts | dry <seed> | run

Why: the user (2026-12-04): "not by eye - purely from the data". Rounds 30 and 32 used step definitions I
picked; round 31 let a model learn, but only after a phenomenon I picked. Here nothing is picked: every bar
is described as a three-step story, all 1,000 stories are enumerated, and each year the stories that earned
money in the past (by a fixed statistical rule) are traded in the following year.

4H bars (frozen builders), both pools (50 DEV coins, 54 new coins, rows before 2026).
The story of bar t (uses bars up to t only), sd = standard deviation of the 180 one-bar log returns ending 10
bars before t, vb = mean volume of the 60 bars ending 10 bars before t:
  step 1 = the 6 bars t-9..t-4 (a day), step 2 = the 3 bars t-3..t-1 (half a day), step 3 = bar t.
  move of a step = its log return / (sd x sqrt(bars)), in 5 classes: < -1.5, -1.5..-0.5, -0.5..0.5, 0.5..1.5, > 1.5
  volume of a step = its mean volume / vb, in 2 classes: <= 1, > 1.
  10 classes per step -> 1,000 stories.
Outcome: R of a long / of a short entered at the close of t, stop 3 ATR(14), exit at the close 6 bars later,
cost 0.14 %, funding paid, 1R = 3 ATR (frozen kernel), computed at every bar.
Walk-forward, test years 2022, 2023, 2024, 2025: with the 50 DEV coins' bars that close at least 2 days before
the test year, a story is selected for the long side when it has >= 150 bars and the t of its daily R sum
(days without the story count as 0) is >= 2; likewise for the short side. (First draft: 300 bars and t >= 3,
which selected 0-3 stories a year - seen as counts only, before any test-year outcome.) In the test year every selected
story is traded on both pools (one trade per side per coin at a time).
Series: LONG picks, SHORT picks. Reference: every bar long / short.
H_SQ: round-8 reality check on the 104-coin daily raw R sum of 2022-25 (>= 300 trades in each pool), alpha 0.05.
Pass = adjusted p < 0.05 AND raw R per trade > 0 in 2022-23 and 2024-25 in the 50 pool AND in the 54 pool
(the 54 coins are never used for selection).
Secondary (no verdict): number of stories selected per year, how many stay selected, the selected stories with
their past and next-year R, per-year R.
Calibration (dry <seed>): the picks replaced by the same number of random bars of the same coin, side and year.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
DRY_SEED = int(sys.argv[2]) if len(sys.argv) > 2 else None
sys.argv = sys.argv[:1]

import prereg_ta_digest as DG  # noqa: E402  (frozen round 31: every_bar; imports the frozen builders)

SH, T, X = DG.SH, DG.T, DG.X
S1, S2, LAG, SDN, VBN = 6, 3, 10, 180, 60
RB = np.array([-1.5, -0.5, 0.5, 1.5])
YEARS = (2022, 2023, 2024, 2025)
MIN_N, T_SEL, GAP_DAYS = 150, 2.0, 2
ALPHA, SEED, MIN_TR, WARM, NP = 0.05, 20261220, 300, 260, 1000
ND = SH.ND
SERIES = ['LONG', 'SHORT', 'ALLBAR-L', 'ALLBAR-S']
NT = 2
D0 = {y: (pd.Timestamp(y, 1, 1) - T.START).days for y in YEARS + (2026,)}


def stories(close, vol):
    """Story id (0..999) of every bar, -1 where it is undefined."""
    c, v = pd.Series(np.asarray(close, float)), pd.Series(np.asarray(vol, float))
    lc = np.log(c)
    sd = lc.diff().rolling(SDN).std().shift(LAG)
    vb = v.rolling(VBN).mean().shift(LAG)
    z = [(lc.shift(1 + S2) - lc.shift(1 + S2 + S1)) / (sd * np.sqrt(S1)), (lc.shift(1) - lc.shift(1 + S2)) / (sd * np.sqrt(S2)), (lc - lc.shift(1)) / sd]
    w = [v.rolling(S1).mean().shift(1 + S2) / vb, v.rolling(S2).mean().shift(1) / vb, v / vb]
    pid, ok = np.zeros(len(c), int), np.ones(len(c), bool)
    for zi, wi in zip(z, w):
        ok &= np.isfinite(zi.values) & np.isfinite(wi.values)
        pid = pid * 10 + np.searchsorted(RB, np.nan_to_num(zi.values)) * 2 + (np.nan_to_num(wi.values) > 1.0)
    pid[~ok] = -1
    pid[:WARM] = -1
    return pid


def name(p):
    out = []
    for d in (p // 100, p // 10 % 10, p % 10):
        out.append(['DD', 'D', '-', 'U', 'UU'][d // 2] + ('+' if d % 2 else ''))
    return '>'.join(out)


def load():
    coins = []
    DL, DS, N = np.zeros((ND, NP)), np.zeros((ND, NP)), np.zeros((ND, NP))
    for b, pool in [(b, '50') for b in SH.universe()] + [(b, '54') for b in SH.NEW]:
        df, a, atr, fcum, close_t = X.coin_frame(b, '4h') if pool == '50' else SH.frame_new(b)
        pid = stories(a['close'], df['volume'].values)
        day = ((close_t - T.START) / pd.Timedelta(days=1)).astype(int).values
        coins.append((b, pool, a, atr, fcum, day, pid))
        if pool == '50':                                        # selection sees the 50 DEV coins only
            rl, rs = DG.every_bar(a, atr, fcum, 1), DG.every_bar(a, atr, fcum, -1)
            m = (pid >= 0) & np.isfinite(rl) & np.isfinite(rs) & (day < ND)
            flat = day[m] * NP + pid[m]
            DL += np.bincount(flat, rl[m], minlength=ND * NP).reshape(ND, NP)
            DS += np.bincount(flat, rs[m], minlength=ND * NP).reshape(ND, NP)
            N += np.bincount(flat, minlength=ND * NP).reshape(ND, NP)
    return coins, DL, DS, N


def tstat(D):
    with np.errstate(divide='ignore', invalid='ignore'):
        return D.mean(0) / (D.std(0, ddof=1) / np.sqrt(len(D)))


def select(DL, DS, N):
    """{year: (long stories, short stories)} from days that end GAP_DAYS before the year."""
    sel = {}
    for y in YEARS:
        e = D0[y] - GAP_DAYS
        n = N[:e].sum(0)
        sel[y] = (np.where((n >= MIN_N) & (tstat(DL[:e]) >= T_SEL))[0], np.where((n >= MIN_N) & (tstat(DS[:e]) >= T_SEL))[0])
    return sel


def trade(coins, sel, dry_seed=None):
    S = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    N = {p: np.zeros((ND, len(SERIES))) for p in ('50', '54')}
    for ci, (b, pool, a, atr, fcum, day, pid) in enumerate(coins):
        rng = np.random.default_rng(33000 * (1 + dry_seed) + ci) if dry_seed is not None else None
        sig = [np.zeros(len(day), bool), np.zeros(len(day), bool)]
        for y in YEARS:
            iny = (day >= D0[y]) & (day < D0[y + 1] if y + 1 in D0 else True)
            for k in (0, 1):
                m = iny & np.isin(pid, sel[y][k])
                if rng is not None and m.any():
                    pick = rng.choice(np.where(iny & (pid >= 0))[0], int(m.sum()), replace=False)
                    m = np.zeros(len(day), bool)
                    m[pick] = True
                sig[k] |= m
        test = (day >= D0[YEARS[0]]) & (pid >= 0)
        for col, (s, side) in enumerate([(sig[0], 1), (sig[1], -1), (test, 1), (test, -1)]):
            idx, out = T.run_system(np.ascontiguousarray(s), side, a['open'], a['high'], a['low'], a['close'], atr, fcum, 3.0, 0.0, 6, T.COST, WARM)
            if len(idx):
                S[pool][:, col] += np.bincount(day[idx], out, minlength=ND + 1)[:ND]
                N[pool][:, col] += np.bincount(day[idx], minlength=ND + 1)[:ND]
    return S, N


def report(S, N, tag):
    days = pd.DatetimeIndex(T.START + pd.to_timedelta(np.arange(ND), 'D'))
    keep = np.arange(ND) >= D0[YEARS[0]]
    early, late = keep & (days < T.SPLIT), keep & (days >= T.SPLIT)
    per = lambda p, m: S[p][m].sum(0) / np.maximum(N[p][m].sum(0), 1)  # noqa: E731
    cells = np.vstack([per('50', early), per('50', late), per('54', early), per('54', late)])
    D = (S['50'] + S['54'])[keep][:, :NT]
    ok = ((N['50'][keep].sum(0) >= MIN_TR) & (N['54'][keep].sum(0) >= MIN_TR))[:NT]
    SH.ALPHA = ALPHA
    t, p_adj, crit = SH.rc(D, ok, np.random.default_rng(SEED))
    cpos = (cells[:, :NT] > 0).all(0) & ok
    passed = (p_adj < ALPHA) & cpos
    print(f'\n=== H_SQ [{tag}]: {int(keep.sum())} test days (2022-25), {NT} series ===')
    print(f'  critical t: {crit:.2f}   max t: {np.nanmax(t) if ok.any() else np.nan:.2f}   adjusted p < {ALPHA}: {int((p_adj < ALPHA).sum())}   four cells > 0: {int(cpos.sum())}   PASS: {int(passed.sum())}')
    for k, nm in enumerate(SERIES):
        tot, ntot = (S['50'] + S['54'])[:, k], (N['50'] + N['54'])[:, k]
        yr = ' '.join(f'{y}:{tot[days.year == y].sum()/max(ntot[days.year == y].sum(), 1):+.3f}' for y in YEARS)
        head = f't={t[k]:+.2f} p_adj={p_adj[k]:.3f}' if k < NT else 'reference           '
        print(f'   {nm:9s} {head} n={int(ntot[keep].sum()):7d} (50:{int(N["50"][keep][:, k].sum())} 54:{int(N["54"][keep][:, k].sum())}) R/trade={tot[keep].sum()/max(ntot[keep].sum(), 1):+.3f}  cells '
              + ' / '.join(f'{x:+.3f}' for x in cells[:, k]) + '  excess ' + ' / '.join(f'{x:+.3f}' for x in cells[:, k] - cells[:, NT + k % 2])
              + f'  {yr}' + ('  PASS' if k < NT and passed[k] else ''))
    print(f"  -> H_SQ [{tag}]: {'PASS' if passed.any() else 'FAIL'}")


def describe(sel, DL, DS, N):
    print('\n  selected stories (50 DEV coins): past = every bar before the test year, next = the test year itself (every bar, not one at a time)')
    for k, (side, D) in enumerate((('LONG', DL), ('SHORT', DS))):
        for y in YEARS:
            e, a, b = D0[y] - GAP_DAYS, D0[y], D0[y + 1]
            ps = sel[y][k]
            stay = len(set(ps) & set(sel[y + 1][k])) if y + 1 in sel else -1
            pm = D[:e][:, ps].sum() / max(N[:e][:, ps].sum(), 1)
            nm = D[a:b][:, ps].sum() / max(N[a:b][:, ps].sum(), 1)
            print(f'   {side:5s} {y}: {len(ps):3d} stories, past R {pm:+.3f} -> next-year R {nm:+.3f} ({int(N[a:b][:, ps].sum())} bars)' + (f', {stay} still selected the year after' if stay >= 0 else ''))
            top = ps[np.argsort(-tstat(D[:e])[ps])][:8]
            print('        ' + '   '.join(f'{name(p)} {D[:e][:, p].sum()/N[:e][:, p].sum():+.2f}->{D[a:b][:, p].sum()/max(N[a:b][:, p].sum(), 1):+.2f}' for p in top))


def selftest():
    n = 400
    c = np.full(n, 100.0) * np.exp(np.cumsum(np.tile([0.001, -0.001], n // 2)))     # sd of 1-bar returns about 0.001
    v = np.ones(n)
    t = 350
    lr = np.diff(np.log(c), prepend=np.nan)
    sd = lr[t - LAG - SDN + 1:t - LAG + 1].std(ddof=1)
    c2 = c.copy()
    c2[t - 9:] *= np.exp(-2.0 * sd * np.sqrt(6))            # step 1: jump down at its first bar -> 6-bar move about -2 sd: class 0 (DD)
    c2[t - 2:] *= np.exp(1.0 * sd * np.sqrt(3))             # step 2: up 1 sd over the 3 bars: class 3 (U)
    c2[t:] *= np.exp(0.2 * sd)                              # step 3: about flat: class 2
    v2 = v.copy()
    v2[t - 3:t] = 2.0                                       # step 2 on high volume
    pid = stories(c2, v2)
    z1 = np.log(c2[t - 4] / c2[t - 10]) / (sd * np.sqrt(6))
    z2 = np.log(c2[t - 1] / c2[t - 4]) / (sd * np.sqrt(3))
    z3 = np.log(c2[t] / c2[t - 1]) / sd
    want = (np.searchsorted(RB, z1) * 2 + 0) * 100 + (np.searchsorted(RB, z2) * 2 + 1) * 10 + np.searchsorted(RB, z3) * 2 + 0
    assert pid[t] == want and z1 < -1.5 and want // 100 == 0 and want // 10 % 10 % 2 == 1, (pid[t], want, z1, z2, z3)   # step 1 DD on low volume, step 2 on high volume
    assert name(7) == 'DD>DD>U+' and name(444) == '->->-' and name(999) == 'UU+>UU+>UU+' and name(want).startswith('DD>')
    df, a, atr, fcum, close_t = X.coin_frame('ETH', '4h')
    full, cut = stories(a['close'], df['volume'].values), len(df) - 300
    assert (stories(a['close'][:cut + 1], df['volume'].values[:cut + 1]) == full[:cut + 1]).all()        # no look-ahead
    D = np.zeros((10, 2))
    D[:, 0] = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    assert abs(tstat(D)[0] - 0.5 / (D[:, 0].std(ddof=1) / np.sqrt(10))) < 1e-12
    assert D0[2022] == 731 and D0[2026] == ND
    print(f'SELFTEST OK: story of a hand-built bar, names, no look-ahead on ETH, t of the daily sum; ETH stories used {len(np.unique(full[full >= 0]))} of {NP}')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
    else:
        coins, DL, DS, N = load()
        sel = select(DL, DS, N)
        if MODE == 'counts':                                   # counts only, no outcomes of the test years
            for y in YEARS:
                print(f'{y}: long stories {len(sel[y][0])}, short stories {len(sel[y][1])}; stories with >= {MIN_N} bars {int((N[:D0[y] - GAP_DAYS].sum(0) >= MIN_N).sum())}')
        else:
            report(*trade(coins, sel, DRY_SEED if MODE == 'dry' else None), f'dry{DRY_SEED}' if MODE == 'dry' else 'REAL')
            if MODE == 'run':
                describe(sel, DL, DS, N)
