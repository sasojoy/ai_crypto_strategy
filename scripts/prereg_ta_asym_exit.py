"""
PRE-REGISTERED TEST, round 46 AX (RESEARCH_FINDINGS.md "第四十六輪"). HELD-OUT DATES ONLY for the verdict:
2017-11..2019-12 (Binance spot) and 2020-04..2021-12 (reverse time). Nothing of 2026 is read.
Usage: prereg_ta_asym_exit.py selftest | check | run

Hypothesis (new; observed twice after the fact on 2022-25, never tested): when an open trade of book H7 is
re-checked every day and closed as soon as the in-trade model expects the rest of the trade to lose, the LONG
trades give up nothing while the SHORT trades give up their profit. Round 44 (entry model re-asks) and round 45
(in-trade model) saw the same picture on 2022-25: longs managed +322 / +352R vs fixed +329R, shorts managed
+29 / +62R vs fixed +202R. Neither round tested it; both looked at the sum of the two sides.
Why held-out periods: the managed exits have never been run on 2017-19 or 2020-21. Book H7's FIXED results
there are known (rounds "第四十三輪之後" and "第四十五輪之後"); what the in-trade model would have done there is not.
2026 is not used: the 2026 one-shot of book H7 committed not to test other versions of this model on 2026.

Entries: book H7's long-7d and short-7d picks, exactly as in the two one-shots:
  P1 2020-21  reverse time: entry models fitted on the 50 pool's 2022-25 days (reverse_ta_swingbook.py).
  P2 2017-19  spot: entry models fitted on all 50-pool dev days 2020-25 (pre2020_ta_swingbook.py), no funding.
In-trade model (round 45's, unchanged: days held, unrealised R, best and worst excursion since the entry, the
last day's move, the day's 13 story numbers; target = R of staying minus R of closing now; one model per side,
gradient boosting with round 40's settings), fitted on the open-trade states of EVERY daily entry of the 50
pool, on the same dev days as that period's entry models (P1: entry day >= 2022-01-01 + 8 days; P2: all
2020-25 dev days). No state of the test period is in any training set.
Fixed trade: stop 3 daily ATR, exit at the close 7 days later. Managed trade: the same, but at each close before
day 7 the trade is closed when the predicted remainder is < 0. Cost 0.14 % + funding (none on spot).
For each side s: Delta_s(t) = managed R sum - fixed R sum of side s, booked on the entry day.
Primary series: a(t) = Delta_long(t) - Delta_short(t), the daily asymmetry, P2 days followed by P1 days.
Reading (fixed before any held-out managed trade is computed):
  CONFIRMED  round-8 reality check on a (one series, block bootstrap, one-sided) p < 0.05 AND the summed
             asymmetry > 0 in P1 AND in P2
  CONSISTENT (not a confirmation) asymmetry > 0 in P1 and in P2
  NOT HELD   otherwise
What a confirmation allows (fixed now): proposing book H7 with "manage longs, hold shorts the full week" for
paper tracking - but only if, in addition, managed longs lose at most 0.02R per fixed long trade AND earn more R
per day held than fixed longs, in both periods. Otherwise the finding is only "managing shorts costs more".
Descriptive (no verdict): Delta_long and Delta_short per period; trades, R per trade, days held, R per day held;
the same asymmetry with the close decisions moved to unrelated days (20 random time shifts per period), which
says how much of the asymmetry any early exit would produce and how much is the model's timing.
Descriptive too: the whole run repeated with the models' random_state 1..4 (the validation rows of early
stopping), because one training row more or less changes the picks (see the data note in RESEARCH_FINDINGS).
Data: the cache rebuilt from the Binance archive by fetch_rebuild_cache.py; rounds 41 and 45 do not reproduce
exactly on it (dev book 6,264 trades instead of 6,571), so the dev numbers are re-measured and printed by `check`.
`check` prints, without any held-out managed outcome: counts, the dev book on the rebuilt data, the dev
asymmetry and its random-timing reference, held-out pick and close-decision counts, and the power of the reading
(pseudo-periods of the held-out length from 20-day blocks of the dev asymmetry series). Run once.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
sys.argv = sys.argv[:1]

import prereg_ta_swing as SW  # noqa: E402  (frozen round 40)
import prereg_ta_intrade as IT  # noqa: E402  (frozen round 45)
import reverse_ta_swingbook as RV  # noqa: E402  (P1 entries)
import pre2020_ta_swingbook as PO  # noqa: E402  (P2 entries, spot frames)
import holdout_ta_swingbook as H  # noqa: E402  (pvalue)

T, HOLD, KS, GAP = SW.T, 7, IT.KS, SW.GAP_DAYS
ALPHA, SEED, NSHIFT, NONINF = 0.05, 20270118, 20, -0.02
KL, KSH = SW.SERIES.index(('L', HOLD)), SW.SERIES.index(('S', HOLD))


def intrade_models(D, coins, train_rows):
    """One in-trade model per side, fitted on open-trade states of every daily entry in train_rows (bool, D rows)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    out = []
    for k_side in range(2):
        X, rem, alive = IT.table(D, coins, k_side)
        tr = train_rows[:, None] & alive & np.isfinite(X).all(2) & np.isfinite(rem)
        mdl = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
        mdl.fit(X[tr], rem[tr])
        out.append(mdl)
    return out


def close_decisions(D, coins, models, test_rows):
    """(rows, 6, 2): predicted remainder < 0 on test rows (False without a full state)."""
    close = np.zeros((len(D), KS, 2), bool)
    for k_side, mdl in enumerate(models):
        X, _, _ = IT.table(D, coins, k_side)
        te = test_rows[:, None] & np.isfinite(X).all(2)
        q = np.zeros(te.shape)
        q[te] = mdl.predict(X[te])
        close[:, :, k_side] = te & (q < 0.0)
    return close


def trade(D, coins, pick, close, pools, nd):
    """S, N, U per pool: (nd, 4) = fixed long, fixed short, managed long, managed short (booked on the entry day)."""
    S = {p: np.zeros((nd, 4)) for p in pools}
    N = {p: np.zeros((nd, 4)) for p in pools}
    U = {p: np.zeros((nd, 4)) for p in pools}
    by, tt = D.groupby('ci').indices, D.t.values
    for ci, (b, pool, a, atr, fcum, day) in enumerate(coins):
        g = by.get(ci)
        if g is None:
            continue
        for k, (_, side) in enumerate(IT.SIDES):
            sig = np.zeros(len(day), np.bool_)
            sig[tt[g][pick[g, k]]] = True
            cl = np.zeros((len(day), KS), np.bool_)
            cl[tt[g]] = close[g, :, k]
            for col, cc in ((k, np.zeros((len(day), KS), np.bool_)), (2 + k, cl)):
                idx, out, dur = IT.run_managed(sig, side, a['open'], a['high'], a['low'], a['close'], atr, fcum, cc, SW.SLM, HOLD, T.COST, SW.WARM)
                if len(idx):
                    S[pool][:, col] += np.bincount(day[idx], out, minlength=nd + 1)[:nd]
                    N[pool][:, col] += np.bincount(day[idx], minlength=nd + 1)[:nd]
                    U[pool][:, col] += np.bincount(day[idx], dur, minlength=nd + 1)[:nd]
    return S, N, U


def shift(D, close, lo, hi, frac):
    """Close decisions of entries on days [lo, hi) moved forward by frac of the period (circular, same for all coins)."""
    day, ci = D.day.values, D.ci.values
    key = pd.Series(np.arange(len(D)), index=pd.MultiIndex.from_arrays([ci, day]))
    out = np.zeros_like(close)
    n = hi - lo
    m = (day >= lo) & (day < hi)
    new = lo + (day[m] - lo + int(frac * n)) % n
    rows = key.reindex(pd.MultiIndex.from_arrays([ci[m], new])).values
    ok = np.isfinite(rows)
    out[rows[ok].astype(int)] = close[m][ok]
    return out


def summary(S, N, U, m):
    """Per side: fixed and managed totals over day mask m (both pools)."""
    tot = lambda X, c: sum(X[p][m][:, c].sum() for p in X)  # noqa: E731
    r = {}
    for k, s in enumerate('LS'):
        r[s] = dict(nf=tot(N, k), rf=tot(S, k), uf=tot(U, k), nm=tot(N, 2 + k), rm=tot(S, 2 + k), um=tot(U, 2 + k))
        r[s]['delta'] = r[s]['rm'] - r[s]['rf']
    r['asym'] = r['L']['delta'] - r['S']['delta']
    return r


def asym_series(S, m):
    x = sum(S[p][m] for p in S)
    return (x[:, 2] - x[:, 0]) - (x[:, 3] - x[:, 1])


def show(tag, r):
    print(f'  [{tag}] asymmetry (Delta long - Delta short) {r["asym"]:+.1f}R')
    for s, name in (('L', 'long '), ('S', 'short')):
        x = r[s]
        print(f'     {name}: fixed n={int(x["nf"])} {x["rf"]:+.1f}R ({x["rf"] / max(x["nf"], 1):+.3f}/trade, {x["uf"] / max(x["nf"], 1):.2f} d, {x["rf"] / max(x["uf"], 1):+.4f}/day held)'
              f'   managed n={int(x["nm"])} {x["rm"]:+.1f}R ({x["rm"] / max(x["nm"], 1):+.3f}/trade, {x["um"] / max(x["nm"], 1):.2f} d, {x["rm"] / max(x["um"], 1):+.4f}/day held)'
              f'   Delta {x["delta"]:+.1f}R ({x["delta"] / max(x["nf"], 1):+.3f} per fixed trade)')


def periods(D, coins):
    """Both held-out periods: dict tag -> (Dp, coinsp, pick, close, pools, nd, lo, hi)."""
    out = {}
    day, dev = D.day.values, (D.pool == '50').values
    # P1 reverse time
    rp, te = RV.reverse_picks(D)
    m1 = intrade_models(D, coins, dev & (day >= SW.D0[2022] + GAP))
    lo1 = int(day[te].min())
    out['P1 2020-21'] = (D, coins, np.column_stack([rp[:, KL], rp[:, KSH]]), close_decisions(D, coins, m1, te), ('50', '54'), SW.ND, lo1, RV.CUT)
    # P2 spot 2017-19
    O, ocoins, _ = PO.load_old()
    for s in 'LS':
        O[f'r{s}{HOLD}'] = np.nan                     # outcomes of the test rows are never used as a target
    m2 = intrade_models(D, coins, dev)
    out['P2 2017-19'] = (O, ocoins, PO.picks_old(D, O), close_decisions(O, ocoins, m2, np.ones(len(O), bool)), ('50', 'other'), PO.NDO, int(O.day.min()), int(O.day.max()) + 1)
    return out


def dev_check(D, coins):
    pick, close = IT.fit(D, coins)
    S, N, U = IT.trade(D, coins, pick, close)
    m = np.arange(SW.ND) >= SW.D0[2022]
    r = summary(S, N, U, m)
    nf, nm = r['L']['nf'] + r['S']['nf'], r['L']['nm'] + r['S']['nm']
    print(f'DEV REPRODUCTION (2022-25): fixed {int(nf)} trades {r["L"]["rf"] + r["S"]["rf"]:+.1f}R (round 41/45: 6571, +530.8R); '
          f'managed {int(nm)} {r["L"]["rm"] + r["S"]["rm"]:+.1f}R (round 45: 7406, +414.3R)')
    # Not asserted: the cache was rebuilt from the Binance archive (fetch_rebuild_cache.py) and the gradient-boosted
    # models change when a single training row changes (early stopping draws its validation rows at random).
    show('dev 2022-25, seen', r)
    rng = np.random.default_rng(SEED)
    sh = [summary(*IT.trade(D, coins, pick, IT.shifted(D, close, rng.uniform(0.1, 0.9))), m)['asym'] for _ in range(NSHIFT)]
    print(f'  dev random-timing reference ({NSHIFT} shifts of the close decisions): asymmetry {np.mean(sh):+.1f}R (range {min(sh):+.1f}..{max(sh):+.1f})')
    return asym_series(S, m)


def power(x, n, sims=1000, blk=20):
    rng = np.random.default_rng(SEED + 1)
    hit = np.zeros(2)
    for _ in range(sims):
        st = rng.integers(len(x), size=n // blk + 1)
        w = np.take(x, (st[:, None] + np.arange(blk)[None, :]).ravel()[:n] % len(x))
        for j, y in enumerate((w, w - x.mean())):
            hit[j] += H.pvalue(y, rng)[1] < ALPHA
    print(f'POWER on {sims} pseudo-periods of {n} days from the dev asymmetry series ({x.sum():+.1f}R over {len(x)} days): '
          f'p < {ALPHA} as is {hit[0] / sims:.0%}, mean removed {hit[1] / sims:.0%} (false positives); the two-period sign condition is not simulated')


def selftest():
    IT.selftest()
    D = pd.DataFrame({'ci': [0] * 6 + [1] * 6, 'day': list(range(10, 16)) * 2})
    c = np.zeros((12, KS, 2), bool)
    c[0, 0, 0] = c[7, 1, 1] = True
    s = shift(D, c, 10, 16, 0.5)
    assert s[3, 0, 0] and s[10, 1, 1] and s.sum() == 2                       # moved by 3 of 6 days, per coin
    S = {'a': np.array([[1.0, 2.0, 3.0, 1.0]]), 'b': np.array([[0.0, 1.0, -1.0, 0.0]])}
    assert abs(asym_series(S, np.array([True]))[0] - ((2.0 - 1.0) - (1.0 - 3.0))) < 1e-12   # (mL - fL) - (mS - fS)
    print('SELFTEST OK (round 45 kernel, shift, asymmetry sign)')


if __name__ == '__main__':
    if MODE == 'selftest':
        selftest()
        sys.exit()
    D, coins = SW.load()
    P = periods(D, coins)
    if MODE == 'check':
        x = dev_check(D, coins)
        nd = 0
        for tag, (Dp, cp, pick, close, pools, nd_, lo, hi) in P.items():
            S, N, U = trade(Dp, cp, pick, np.zeros_like(close), pools, nd_)   # fixed only: managed columns = fixed
            m = (np.arange(nd_) >= lo) & (np.arange(nd_) < hi)
            r = summary(S, N, U, m)
            rows = (Dp.day.values >= lo) & (Dp.day.values < hi)
            frac = ' '.join(f'{close[rows & pick[:, k], :, k].mean(0).round(2).tolist()}' for k in range(2))
            print(f'{tag}: entry days {hi - lo}; fixed trades (counts only): long {int(r["L"]["nf"])}, short {int(r["S"]["nf"])}; '
                  f'share of pick states with a close decision by day held (long, short): {frac}')
            nd += hi - lo
        power(x, nd)
    else:
        rng = np.random.default_rng(SEED)
        xs, res = [], {}
        print('\n=== ROUND 46 AX: asymmetric value of in-trade exits, held-out periods ===')
        for tag, (Dp, cp, pick, close, pools, nd_, lo, hi) in P.items():
            S, N, U = trade(Dp, cp, pick, close, pools, nd_)
            m = (np.arange(nd_) >= lo) & (np.arange(nd_) < hi)
            res[tag] = summary(S, N, U, m)
            xs.append((tag, asym_series(S, m)))
            show(tag, res[tag])
            sh = [summary(*trade(Dp, cp, pick, shift(Dp, close, lo, hi, rng.uniform(0.1, 0.9)), pools, nd_), m)['asym'] for _ in range(NSHIFT)]
            print(f'     random-timing reference ({NSHIFT} shifts): asymmetry {np.mean(sh):+.1f}R (range {min(sh):+.1f}..{max(sh):+.1f})')
        x = np.concatenate([v for t, v in sorted(xs, key=lambda z: z[0], reverse=True)])   # P2 then P1
        t, p = H.pvalue(x, np.random.default_rng(SEED))
        both = all(res[k]['asym'] > 0 for k in res)
        verdict = 'CONFIRMED' if (p < ALPHA and both) else 'CONSISTENT' if both else 'NOT HELD'
        print(f'  primary: asymmetry {x.sum():+.1f}R over {len(x)} days, t={t:+.2f}, p={p:.3f}; > 0 in both periods: {both}')
        usable = verdict == 'CONFIRMED' and all(
            res[k]['L']['delta'] / max(res[k]['L']['nf'], 1) >= NONINF and res[k]['L']['rm'] / max(res[k]['L']['um'], 1) > res[k]['L']['rf'] / max(res[k]['L']['uf'], 1) for k in res)
        print(f'  -> H_AX: {verdict};  "manage longs, hold shorts" qualifies for paper tracking: {usable}')
        # Descriptive only: the same run with the models' random_state 1..4 (validation split of early stopping).
        import sklearn.ensemble as SK
        base = SK.HistGradientBoostingRegressor
        for seed in range(1, 5):
            SK.HistGradientBoostingRegressor = lambda seed=seed, **kw: base(**{**kw, 'random_state': seed})  # noqa: E731
            Q = periods(D, coins)
            rr = {}
            for tag, (Dp, cp, pick, close, pools, nd_, lo, hi) in Q.items():
                S, N, U = trade(Dp, cp, pick, close, pools, nd_)
                m = (np.arange(nd_) >= lo) & (np.arange(nd_) < hi)
                rr[tag] = summary(S, N, U, m)
            print(f'  seed {seed} (descriptive): ' + '   '.join(f'{k}: asym {v["asym"]:+.1f}R (long {v["L"]["delta"]:+.1f}, short {v["S"]["delta"]:+.1f})' for k, v in rr.items()))
        SK.HistGradientBoostingRegressor = base
