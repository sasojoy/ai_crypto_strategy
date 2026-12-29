"""
AUDIT (2026-11-25): is the v3/v7 "anticipatory entry" dev-window result an
artefact of its entry-fill assumption?

The dev backtest (dev_momentum_v3_early_reject.simulate_symbol, reused by
dev_momentum_v3_plus_v6 = v7) books every entry AT THE RSI THRESHOLD PRICE in
the first 1-minute bar where (bar touched the threshold) AND (volume projected
from the cumulative volume INCLUDING that whole minute >= cutoff). Two things
make that price unobtainable in general:
  1. the volume condition can become true only because of that minute's own
     volume -- known at the minute's close, when price is no longer at the
     threshold;
  2. the bar can lie entirely beyond the threshold (price crossed it earlier,
     while volume was still insufficient), so "touch" is trivially true and the
     booked price is behind the market.

Signals, cooldown, exits, friction and the VOL_UNCONFIRMED rule are taken
unchanged from the original; ONLY the fill price differs. Fill rules were
fixed before running:
  A  original     : fill at the threshold price.
  B  minute close : fill at the close of the signal minute (the first moment
                    the signal is knowable from 1-minute bars); SL/TP are
                    re-anchored on the fill (as live_v7 does); exits are
                    scanned from the next minute.
  C  stop if armed: if the volume condition already held at the end of the
                    previous minute (so a stop order could be resting at the
                    threshold), fill at the threshold, or at the minute's open
                    if it gapped through; otherwise as B.
C is the most favourable rule a real system could achieve; B is what a
1-minute poller achieves; A is the published backtest.

Part 2 (`--live`) measures the same gap on REAL detections: for every signal
the WebSocket daemon logged since 2026-09-28, the mainnet trade price one
second after the detection instant vs the threshold price, in R units.

Usage: python scripts/audit_v7_entry_fill.py [--live]
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]

from dev_volume_confirm import (  # noqa: E402
    SYMBOLS, load_1h, compute_atr, compute_rsi, SL_ATR_MULT, TP_ATR_MULT, ROUND_TRIP_FRICTION, MAX_HOLD_BARS,
)
from dev_momentum_adx_trend_filter import compute_adx  # noqa: E402
from dev_momentum_v3_early_reject import (  # noqa: E402
    compute_rsi_state, threshold_price, load_1m_dev, calibrate_dev_cutoffs,
)

MAX_HOLD_MINUTES = MAX_HOLD_BARS * 60
OUT = os.path.join(ROOT, 'scripts', 'audit_v7_entry_fill_trades.csv')


def resolve(direction, entry, start, atr, hour_end, confirmed, hour_close, ts1m, high1m, low1m, close1m):
    """Original exit logic, from a given fill price and first scanned minute. Returns (R, reason) or None."""
    n1m = len(ts1m)
    sgn = 1 if direction == 'long' else -1
    sl, tp = entry - sgn * SL_ATR_MULT * atr, entry + sgn * TP_ATR_MULT * atr
    end = min(start + MAX_HOLD_MINUTES, n1m)
    if end <= start + 1:
        return None
    fh, fl, fc = high1m[start:end], low1m[start:end], close1m[start:end]
    sl_hit, tp_hit = (fl <= sl, fh >= tp) if sgn > 0 else (fh >= sl, fl <= tp)
    first_sl = int(np.argmax(sl_hit)) if sl_hit.any() else None
    first_tp = int(np.argmax(tp_hit)) if tp_hit.any() else None
    if first_sl is None and first_tp is None:
        if end - start < MAX_HOLD_MINUTES and end == n1m:
            return None
        rel, reason = MAX_HOLD_MINUTES - 1, 'TIMEOUT'
    elif first_tp is None or (first_sl is not None and first_sl <= first_tp):
        rel, reason = first_sl, 'SL'
    else:
        rel, reason = first_tp, 'TP'
    rel = min(rel, len(fc) - 1)
    t_exit = ts1m[start + rel]
    px = sl if reason == 'SL' else tp if reason == 'TP' else fc[rel]
    if hour_end < t_exit and not confirmed:
        px, reason = hour_close, 'VOL_UNCONFIRMED'
    r = (sgn * (px - entry) / entry - ROUND_TRIP_FRICTION) / (SL_ATR_MULT * atr / entry)
    return r, reason


def indicators(df):
    df['rsi'] = compute_rsi(df['close'])
    df['atr'] = compute_atr(df)
    df['adx'] = compute_adx(df)
    df['avg_gain'], df['avg_loss'] = compute_rsi_state(df['close'])
    df['vol_ma20'] = df['volume'].rolling(20).mean()
    df['vol_ratio'] = df['volume'] / df['vol_ma20']
    df['vol_ma20_causal'] = df['vol_ma20'].shift(1)
    df['vol_ratio_causal'] = df['volume'] / df['vol_ma20_causal']
    return df


def simulate(symbol, df=None, dfm=None, cutoffs=None, walk_from=None, count_from=None, strict=False):
    """Dev window by default. For 2026 pass continuous data, cutoffs calibrated on the 2026 trigger
    population, walk_from (cooldown continuity) and count_from, and strict=True (drop trades whose
    7-day window is not complete) -- the conventions of holdout_v3_anticipatory_entry.py."""
    if df is None:
        df = indicators(load_1h(symbol))
        cutoff, cutoff_causal, _ = calibrate_dev_cutoffs(df, symbol)
        dfm = load_1m_dev(symbol)
    else:
        cutoff, cutoff_causal = cutoffs
    first_H = 30 if walk_from is None else max(30, int(np.searchsorted(df['timestamp'].values, np.datetime64(walk_from))))
    ts1h, adx1h = df['timestamp'].values, df['adx'].values
    close1h, atr1h, agv, alv = df['close'].values, df['atr'].values, df['avg_gain'].values, df['avg_loss'].values
    vma1h, vr1h = df['vol_ma20_causal'].values, df['vol_ratio'].values
    ts1m = dfm['timestamp'].values
    open1m, high1m, low1m, close1m, vol1m = (dfm[c].values for c in ('open', 'high', 'low', 'close', 'volume'))

    rows, last_entry = [], None
    for H in range(first_H, len(df) - 1):
        if np.isnan(agv[H - 1]) or np.isnan(alv[H - 1]) or np.isnan(atr1h[H - 1]) or atr1h[H - 1] <= 0:
            continue
        vma = vma1h[H]
        if np.isnan(vma) or vma <= 0:
            continue
        hour_start = ts1h[H]
        if last_entry is not None and (hour_start - last_entry) < np.timedelta64(8, 'h'):
            continue
        hour_end = hour_start + np.timedelta64(1, 'h')
        i0, i1 = np.searchsorted(ts1m, hour_start, side='left'), np.searchsorted(ts1m, hour_end, side='left')
        if i1 - i0 < 1:
            continue
        last_rsi = 50.0 if alv[H - 1] == 0 else 100 - 100 / (1 + agv[H - 1] / alv[H - 1])
        thr_long = threshold_price(close1h[H - 1], agv[H - 1], alv[H - 1], 70) if last_rsi <= 70 else None
        thr_short = threshold_price(close1h[H - 1], agv[H - 1], alv[H - 1], 30) if last_rsi >= 30 else None
        if thr_long is None and thr_short is None:
            continue
        vol_h, high_h, low_h = vol1m[i0:i1], high1m[i0:i1], low1m[i0:i1]
        minutes = np.arange(1, len(vol_h) + 1)
        proj = np.cumsum(vol_h) * (60.0 / minutes) / vma
        lt = (high_h >= thr_long) if thr_long is not None else np.zeros(len(vol_h), dtype=bool)
        st = (low_h <= thr_short) if thr_short is not None else np.zeros(len(vol_h), dtype=bool)
        vol_ok = proj >= cutoff_causal
        qual = np.where(lt, vol_ok, np.where(st, vol_ok, False))
        if not qual.any():
            continue
        k = int(np.argmax(qual))
        direction = 'long' if lt[k] else 'short'
        sgn = 1 if direction == 'long' else -1
        thr = thr_long if direction == 'long' else thr_short
        idx = i0 + k
        atr = atr1h[H - 1]
        confirmed = bool(vr1h[H] >= cutoff) if not np.isnan(vr1h[H]) else False
        common = (atr, hour_end, confirmed, close1h[H], ts1m, high1m, low1m, close1m)

        # original (A) decides whether the trade exists at all, exactly as the published backtest
        if strict and idx + MAX_HOLD_MINUTES > len(ts1m):
            last_entry = ts1m[idx]
            continue                      # outcome not knowable yet: excluded, cooldown still applies
        a = resolve(direction, thr, idx, *common)
        if a is None:
            continue
        last_entry = ts1m[idx]
        if count_from is not None and hour_start < np.datetime64(count_from):
            continue                      # walked only so the cooldown state is right at the boundary

        o, h, l, c = open1m[idx], high1m[idx], low1m[idx], close1m[idx]
        armed = bool(k >= 1 and vol_ok[k - 1])                      # volume already sufficient before this minute
        beyond = bool(l > thr) if sgn > 0 else bool(h < thr)         # whole bar already past the threshold
        b = resolve(direction, c, idx + 1, *common)
        if armed:
            stop_fill = max(thr, o) if sgn > 0 else min(thr, o)
            cc = resolve(direction, stop_fill, idx, *common)
            c_fill = stop_fill
        else:
            cc, c_fill = b, c
        if b is None or cc is None:
            continue
        r_unit = SL_ATR_MULT * atr
        rows.append(dict(
            symbol=symbol, hour=pd.Timestamp(hour_start), minute=k + 1, direction=direction, thr=thr, atr=atr,
            adx=adx1h[H - 1], armed=armed, beyond=beyond,
            slip_close_R=sgn * (c - thr) / r_unit, slip_C_R=sgn * (c_fill - thr) / r_unit,
            R_A=a[0], why_A=a[1], R_B=b[0], why_B=b[1], R_C=cc[0], why_C=cc[1]))
    return rows


def summarise(d, col, label):
    r = d[col]
    gw, gl = r[r > 0].sum(), -r[r <= 0].sum()
    t = r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))
    print(f'  {label:26s} n={len(r):5d}  win={100 * (r > 0).mean():5.1f}%  meanR={r.mean():+.3f}  t={t:+5.1f}  '
          f'PF={gw / gl:4.2f}  sum@2%={2 * r.sum():+8.1f}%  sum@ADX={(d.risk * 100 * r).sum():+8.1f}%')


def dev():
    rows = []
    for s in SYMBOLS:
        x = simulate(s)
        rows += x
        print(f'  {s}: {len(x)} entries', flush=True)
    d = pd.DataFrame(rows)
    d['risk'] = 0.01 + d.groupby('symbol')['adx'].rank(pct=True).fillna(0.5) * 0.02
    d.to_csv(OUT, index=False)
    print(f'\n=== DEV WINDOW 2020-2025, 5 coins, identical signals, three fill rules (n={len(d)}) ===')
    summarise(d, 'R_A', 'A threshold price (orig)')
    summarise(d, 'R_B', 'B signal-minute close')
    summarise(d, 'R_C', 'C stop if armed, else B')
    print('\n=== where the booked price comes from ===')
    print(f'  volume already sufficient before the signal minute (stop order possible): {100 * d.armed.mean():.1f}%')
    print(f'  signal bar entirely beyond the threshold (booked price behind the market): {100 * d.beyond.mean():.1f}%')
    q = d.slip_close_R.quantile([.1, .25, .5, .75, .9])
    print(f'  gap between booked price and signal-minute close, in R: mean {d.slip_close_R.mean():+.3f}, '
          f'median {q[.5]:+.3f}, p10 {q[.1]:+.3f}, p25 {q[.25]:+.3f}, p75 {q[.75]:+.3f}, p90 {q[.9]:+.3f}')
    print(f'  gap under rule C, in R: mean {d.slip_C_R.mean():+.3f}')
    for lab, m in (('armed', d.armed), ('not armed', ~d.armed)):
        g = d[m]
        print(f'  {lab:10s} n={len(g):5d}  R_A={g.R_A.mean():+.3f}  R_B={g.R_B.mean():+.3f}  R_C={g.R_C.mean():+.3f}  '
              f'gap_to_close={g.slip_close_R.mean():+.3f}')
    print('\n=== mean R by year ===')
    y = d.groupby(d.hour.dt.year)[['R_A', 'R_B', 'R_C']].agg(['mean']).round(3)
    y.columns = ['A', 'B', 'C']
    y['n'] = d.groupby(d.hour.dt.year).size()
    print(y.to_string())
    print('\n=== mean R by symbol / direction ===')
    print(d.groupby('symbol')[['R_A', 'R_B', 'R_C']].mean().round(3).to_string())
    print(d.groupby('direction')[['R_A', 'R_B', 'R_C']].mean().round(3).to_string())
    print('\n=== exit reasons ===')
    print(pd.concat([d.why_A.value_counts(), d.why_B.value_counts(), d.why_C.value_counts()], axis=1,
                    keys=['A', 'B', 'C']).to_string())
    qs = d.assign(q=d.hour.dt.to_period('Q')).groupby('q')[['R_A', 'R_B', 'R_C']].sum()
    print(f'\n  quarters with positive total R: A {(qs.R_A > 0).sum()}/{len(qs)}, '
          f'B {(qs.R_B > 0).sum()}/{len(qs)}, C {(qs.R_C > 0).sum()}/{len(qs)}')


def live():
    """Real detections: mainnet price one second after the daemon saw the signal vs the threshold price."""
    import ccxt
    ex = ccxt.binanceusdm({'enableRateLimit': True})
    spot = ccxt.binance({'enableRateLimit': True})
    log = pd.read_csv(os.path.join(ROOT, 'live_trading', 'state', 'ws_signal_debug_log.csv'), parse_dates=['logged_at'])
    log = log[log.logged_at >= '2026-09-28'].copy()
    log['hour'] = log.logged_at.dt.floor('h')
    log = log.sort_values('logged_at').drop_duplicates(['symbol', 'hour'])   # first detection per coin-hour
    atr = {}
    for s in log.symbol.unique():
        o = ex.fetch_ohlcv(s.replace('/USDT', '/USDT:USDT'), '1h', since=int(pd.Timestamp('2026-09-25').timestamp() * 1000), limit=1500)
        h = pd.DataFrame(o, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        h['timestamp'] = pd.to_datetime(h.timestamp, unit='ms')
        h['atr'] = compute_atr(h)
        atr[s] = h.set_index('timestamp')['atr']
    out = []
    for r in log.itertuples():
        a = atr[r.symbol].get(r.hour - pd.Timedelta(hours=1), np.nan)   # last closed bar, as the live setup uses
        if np.isnan(a):
            continue
        # Futures tick history is only served for the last 2 days, so the price at the detection
        # second comes from SPOT 1-second klines, rescaled to the perp by the ratio of the two
        # markets' 1-minute closes for that same minute (the basis is stable over a minute and
        # tiny next to R, which is 2 ATR ~ 2-3% of price).
        sec = int(r.logged_at.floor('s').tz_localize('UTC').timestamp() * 1000)
        mn = int(r.logged_at.floor('min').tz_localize('UTC').timestamp() * 1000)
        try:
            s1 = spot.fetch_ohlcv(r.symbol, '1s', since=sec, limit=5)
            sm = spot.fetch_ohlcv(r.symbol, '1m', since=mn, limit=1)
            m = ex.fetch_ohlcv(r.symbol.replace('/USDT', '/USDT:USDT'), '1m', since=mn, limit=1)
        except Exception as e:  # noqa: BLE001
            print(f'  {r.symbol} {r.logged_at}: {e}')
            continue
        if len(s1) < 5 or not sm or not m or sm[0][0] != mn or m[0][0] != mn or s1[0][0] != sec:
            continue
        sgn = 1 if r.direction == 'long' else -1
        basis = m[0][4] / sm[0][4]
        px = s1[1][4] * basis      # close of the second after the detection second: 1-2 s later
        px3 = s1[3][4] * basis     # 3-4 s later (the decision log shows 2-8 s from signal to order)
        ru = SL_ATR_MULT * a
        out.append(dict(symbol=r.symbol, logged_at=r.logged_at, direction=r.direction, thr=r.entry_price, market=px,
                        minutes_elapsed=r.minutes_elapsed, r_pct=100 * ru / r.entry_price,
                        slip_R=sgn * (px - r.entry_price) / ru, slip3_R=sgn * (px3 - r.entry_price) / ru,
                        slip_pct=100 * sgn * (px - r.entry_price) / r.entry_price,
                        close_slip_R=sgn * (m[0][4] - r.entry_price) / ru,
                        in_bar=bool(m[0][3] <= r.entry_price <= m[0][2])))
    x = pd.DataFrame(out)
    x.to_csv(os.path.join(ROOT, 'scripts', 'audit_v7_live_slippage.csv'), index=False)
    q = x.slip_R.quantile([.1, .25, .5, .75, .9])
    print(f'\n=== LIVE detections since 2026-09-28 (n={len(x)} coin-hours) ===')
    print(f'  market price 1 s after detection vs threshold price, in R: mean {x.slip_R.mean():+.3f}, median {q[.5]:+.3f}, '
          f'p10 {q[.1]:+.3f}, p25 {q[.25]:+.3f}, p75 {q[.75]:+.3f}, p90 {q[.9]:+.3f}')
    t = x.slip_R.mean() / (x.slip_R.std(ddof=1) / np.sqrt(len(x)))
    print(f'  (t of the mean = {t:+.1f}; 3-4 s after detection: mean {x.slip3_R.mean():+.3f}R, median {x.slip3_R.median():+.3f}R)')
    print(f'  same in % of price: mean {x.slip_pct.mean():+.3f}%, median {x.slip_pct.median():+.3f}%; '
          f'1R = {x.r_pct.mean():.2f}% of price on average')
    print(f'  threshold price inside the detection minute\'s traded range: {100 * x.in_bar.mean():.1f}%')
    print(f'  share with market worse than the threshold price: {100 * (x.slip_R > 0).mean():.1f}%; '
          f'worse by > 0.25R: {100 * (x.slip_R > 0.25).mean():.1f}%; by > 0.5R: {100 * (x.slip_R > 0.5).mean():.1f}%')
    print(f'  signal-minute close vs threshold (rule B on the same signals), in R: mean {x.close_slip_R.mean():+.3f}, '
          f'median {x.close_slip_R.median():+.3f}')
    early = x.minutes_elapsed < 1
    print(f'  detections in the first minute of the hour: {100 * early.mean():.1f}% '
          f'(mean slip {x[early].slip_R.mean():+.3f}R; others {x[~early].slip_R.mean():+.3f}R)')
    print(x.groupby('symbol').slip_R.agg(['count', 'mean', 'median']).round(3).to_string())


def load_1m_2026(symbol, ex):
    """1-minute bars from 2025-12-01: dev cache tail + a local top-up cache, extended to now."""
    cache = os.path.join(ROOT, 'data', 'backtest_cache', symbol.replace('/', '_') + '_1m_2026topup.csv')
    base = load_1m_dev(symbol)
    base = base[base['timestamp'] >= '2025-12-01']
    if os.path.exists(cache):
        base = pd.concat([base, pd.read_csv(cache, parse_dates=['timestamp'])], ignore_index=True)
    since = int((base['timestamp'].max() + pd.Timedelta(minutes=1)).tz_localize('UTC').timestamp() * 1000)
    rows = []
    while True:
        b = ex.fetch_ohlcv(symbol, '1m', since=since, limit=1000)
        if not b:
            break
        rows += b
        if len(b) < 1000:      # the exchange returns at most 1000 per request; a short batch = caught up
            break
        since = b[-1][0] + 1
    if rows:
        f = pd.DataFrame(rows, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        f['timestamp'] = pd.to_datetime(f['timestamp'], unit='ms')
        base = pd.concat([base, f], ignore_index=True)
    base = base.drop_duplicates('timestamp').sort_values('timestamp').reset_index(drop=True)
    base = base[base['timestamp'] < pd.Timestamp.now('UTC').tz_localize(None).floor('min')]
    base[base['timestamp'] >= '2026-01-01'].to_csv(cache, index=False)
    return base.reset_index(drop=True)


def y2026():
    """Same three fill rules on 2026, with holdout_v7_quarterly.py's conventions (cutoffs calibrated on
    the 2026 trigger population, cooldown walked from 2025-12-01, only complete 7-day windows)."""
    import ccxt
    from holdout_v3_anticipatory_entry import load_1h_continuous, holdout_cutoffs
    ex = ccxt.binance({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
    rows = []
    for s in SYMBOLS:
        df = indicators(load_1h_continuous(s))
        cutoff, cutoff_causal, _ = holdout_cutoffs(df, s)
        dfm = load_1m_2026(s, ex)
        x = simulate(s, df, dfm, (cutoff, cutoff_causal), walk_from='2025-12-01', count_from='2026-01-01', strict=True)
        rows += x
        print(f'  {s}: {len(x)} entries (1m data through {dfm.timestamp.iloc[-1]})', flush=True)
    d = pd.DataFrame(rows)
    d['risk'] = 0.01 + d.groupby('symbol')['adx'].rank(pct=True).fillna(0.5) * 0.02
    d.to_csv(OUT.replace('.csv', '_2026.csv'), index=False)
    print(f'\n=== 2026 to date, 5 coins, identical signals, three fill rules (n={len(d)}) ===')
    summarise(d, 'R_A', 'A threshold price (orig)')
    summarise(d, 'R_B', 'B signal-minute close')
    summarise(d, 'R_C', 'C stop if armed, else B')
    q = d.groupby(d.hour.dt.to_period('Q'))[['R_A', 'R_B', 'R_C']].mean().round(3)
    q.columns = ['A', 'B', 'C']
    q['n'] = d.groupby(d.hour.dt.to_period('Q')).size()
    q['sumA@2%'] = (2 * d.groupby(d.hour.dt.to_period('Q')).R_A.sum()).round(1)
    q['sumB@2%'] = (2 * d.groupby(d.hour.dt.to_period('Q')).R_B.sum()).round(1)
    print('\n=== mean R by quarter ===')
    print(q.to_string())
    print(f'\n  armed share {100 * d.armed.mean():.1f}%, gap booked->minute close mean {d.slip_close_R.mean():+.3f}R')
    f = d[d.hour >= '2026-10-01']
    if len(f):
        print(f'  since 2026-10-01 (forward period): n={len(f)}  A {f.R_A.mean():+.3f}R  B {f.R_B.mean():+.3f}R  C {f.R_C.mean():+.3f}R')


def classic():
    """v1 / locked spec: RSI cross on the CLOSED 1H bar, entry at that close (a price that exists),
    per-coin top-tercile volume. Published cutoff = tercile of the whole dev population (in-sample);
    the causal column uses only earlier triggers of the same coin (expanding, min 30)."""
    from dev_momentum_continuation import build_trigger_dataset
    t = build_trigger_dataset().sort_values('timestamp').reset_index(drop=True)
    t['R'] = t.equity_pnl_pct / 2.0
    t['cut_pub'] = t.groupby('symbol').vol_ratio.transform(lambda x: x.quantile(2 / 3))
    t['cut_causal'] = t.groupby('symbol').vol_ratio.transform(lambda x: x.expanding(min_periods=30).quantile(2 / 3).shift(1))
    pub, cau = t[t.vol_ratio >= t.cut_pub], t[t.vol_ratio >= t.cut_causal]
    print('\n=== v1 classic (entry at 1H close), dev window 2020-2025 ===')
    for lab, g in (('all RSI crosses, no volume filter', t), ('top tercile, published cutoff', pub), ('top tercile, causal cutoff', cau)):
        r = g.R
        tt = r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))
        print(f'  {lab:34s} n={len(r):5d}  win={100 * (r > 0).mean():5.1f}%  meanR={r.mean():+.3f}  t={tt:+5.1f}  '
              f'PF={r[r > 0].sum() / -r[r <= 0].sum():4.2f}  sum@2%={2 * r.sum():+7.1f}%')
    y = pd.concat([pub.groupby(pub.timestamp.dt.year).R.agg(['size', 'mean']),
                   cau.groupby(cau.timestamp.dt.year).R.agg(['size', 'mean']),
                   t.groupby(t.timestamp.dt.year).R.agg(['size', 'mean'])], axis=1).round(3)
    y.columns = ['n_pub', 'R_pub', 'n_causal', 'R_causal', 'n_all', 'R_all']
    print(y.to_string())


if __name__ == '__main__':
    if '--live' in ARGS:
        live()
    elif '--2026' in ARGS:
        y2026()
    elif '--classic' in ARGS:
        classic()
    else:
        dev()
