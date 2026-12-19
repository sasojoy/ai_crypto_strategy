"""
Hourly volume-burst scanner (P6, RESEARCH_FINDINGS.md 2026-11-08).

Runs the pre-registered S1 system live on public data and NOTIFIES ONLY
when S1 is true; everything else is logged silently as the forward sample.
  event : last closed 1H bar, volume / 20-bar mean > the coin's frozen cutoff
          (scripts/forward_frozen_cutoffs.json), direction = sign(close-open)
  F1    : BTC funding 30-day annualised (last 90 settlements) > 10%
  F2    : coin's 7-day mean funding percentile among the 50 research coins
          < 0.8 for longs / > 0.2 for shorts
  S1    : event & F1 & F2  -> Telegram, with SL 2x / TP 4x ATR(14) frame
Dev result (prereg_vol_burst_scanner.py): S1 n=12,134, +0.054R/trade,
t=4.1, both periods and both coin sets > 0. S1 has NO 2026 sample (funding
never exceeded 10% in 2026) -- this log IS its out-of-sample test.
S2 (event & F2 without the regime filter) FAILED dev and is -0.08R in 2026,
so nothing is sent while the regime is off.

Files: data/forward/vol_burst_signals.csv (all events with flags),
       data/forward/vol_burst_last_run.txt (heartbeat for watchdog.py).
--report evaluates logged signals' outcomes (SL/TP/168h) and prints S1 vs
all-event mean R so far.
"""
import csv
import os
import sys
from datetime import datetime, timezone

import ccxt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
from fetch_holdout_2026 import coins  # noqa: E402
import src.tasklog  # noqa: E402,F401  (pythonw: stdout/stderr -> logs/tasks/)
from src.notifier import send_telegram_msg  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(ROOT, 'scripts')
OUT = os.path.join(ROOT, 'data', 'forward')
LOG = os.path.join(OUT, 'vol_burst_signals.csv')
HEART = os.path.join(OUT, 'vol_burst_last_run.txt')
GATE, MAX_HOLD, COST = 0.10, 168, 0.0014
COLS = ['bar_time', 'coin', 'direction', 'vol_ratio', 'cutoff', 'ann30', 'F1', 'pct', 'F2', 'S1', 'price', 'atr', 'sl', 'tp', 'logged_utc']


def ex_public():
    ex = ccxt.binanceusdm({'enableRateLimit': True})
    ex.load_markets()
    return ex


def tradable(ex, bases):
    return [b for b in bases if f'{b}/USDT:USDT' in ex.markets and ex.markets[f'{b}/USDT:USDT'].get('active', True)]


# --- 2026-11-23: backfill after an outage ----------------------------------
# The scanner used to look at the last closed bar only, so every hour the
# machine was off (2026-11-10..14: ~70 h) left a permanent hole in the
# out-of-sample log. It now evaluates every closed bar since the previous
# heartbeat with the SAME event definition, and computes F1/F2 from the
# funding settlements that existed when that bar closed (as-of), which is
# what an on-time run would have seen. Nothing about the rule changes.
# A backfilled row is recognisable by logged_utc - bar_time > BACKFILL_LAG_H
# (an on-time row is logged ~1h06 after its bar opens); report() splits on it.
# Telegram is sent only for the latest bar -- a late S1 is not actionable.
# `--since YYYY-MM-DD` forces a start time (one-off repair of old holes).
MAX_BARS = 1500          # Binance kline limit per request
ASOF_SLACK = pd.Timedelta(minutes=10)
BACKFILL_LAG_H = 2


def funding_history(ex, sym, n):
    """[(timestamp, rate)] of the most recent n settlements, oldest first."""
    h = ex.fetch_funding_rate_history(sym, limit=min(n, 1000))
    return sorted((pd.Timestamp(int(x['timestamp']), unit='ms', tz='UTC'), float(x['fundingRate'])) for x in h)


def asof_mean(hist, t_close, n):
    """Mean of the last n settlements at or before the bar's close."""
    r = [v for ts, v in hist if ts <= t_close + ASOF_SLACK][-n:]
    return float(np.mean(r)) if r else np.nan


def closed_bars(ex, b, n):
    o = ex.fetch_ohlcv(f'{b}/USDT:USDT', '1h', limit=n)
    df = pd.DataFrame(o, columns=['ts', 'open', 'high', 'low', 'close', 'volume']).iloc[:-1].copy()
    pc = df['close'].shift(1)
    tr = pd.concat([df['high'] - df['low'], (df['high'] - pc).abs(), (df['low'] - pc).abs()], axis=1).max(axis=1)
    df['atr'] = tr.rolling(14).mean()
    df['vr'] = df['volume'] / df['volume'].rolling(20).mean()
    df['t'] = pd.to_datetime(df['ts'], unit='ms', utc=True)
    return df


def scan_start():
    """First bar (open time) to evaluate, or None = latest closed bar only."""
    for i, a in enumerate(ARGS):
        if a == '--since' and i + 1 < len(ARGS):
            return pd.Timestamp(ARGS[i + 1], tz='UTC')
    try:
        with open(HEART) as fh:
            last = pd.Timestamp(fh.read().strip())
        # the run at `last` handled the bar that opened one hour before floor(last);
        # start one bar earlier still, so a coin whose fetch failed then gets a retry
        return last.floor('h') - pd.Timedelta(hours=1)
    except (OSError, ValueError):
        return None


def already_logged():
    if not os.path.exists(LOG):
        return set()
    d = pd.read_csv(LOG, usecols=['bar_time', 'coin'])
    return set(zip(d.bar_time, d.coin))


def scan():
    os.makedirs(OUT, exist_ok=True)
    ex = ex_public()
    import json
    with open(os.path.join(S, 'forward_frozen_cutoffs.json')) as fh:
        cut = json.load(fh)
    bases = [b for b in tradable(ex, coins()) if b in cut]
    now = pd.Timestamp.now(tz='UTC')
    latest = now.floor('h') - pd.Timedelta(hours=1)          # open time of the last closed bar
    start = scan_start()
    start = latest if start is None else min(start, latest)
    span = int((latest - start) / pd.Timedelta(hours=1)) + 1  # bars to evaluate per coin
    if span + 40 > MAX_BARS:
        print(f'gap of {span} bars exceeds one request; only the last {MAX_BARS - 40} are evaluated')
        start = latest - pd.Timedelta(hours=MAX_BARS - 41)
    n_bars = min(MAX_BARS, max(60, span + 40))
    extra = span + 3                                           # settlements that may fall inside the span
    btc = funding_history(ex, 'BTC/USDT:USDT', 90 + extra)
    fund = {}
    for b in bases:
        try:
            fund[b] = funding_history(ex, f'{b}/USDT:USDT', 21 + extra)
        except Exception:  # noqa: BLE001
            pass
    regime = {}

    def flags_at(t):
        """(ann30, percentile Series) from the settlements known at this bar's close."""
        if t not in regime:
            tc = t + pd.Timedelta(hours=1)
            m = pd.Series({b: asof_mean(h, tc, 21) for b, h in fund.items()}).dropna()
            regime[t] = (asof_mean(btc, tc, 90) * 3 * 365, m.rank(pct=True))
        return regime[t]

    g = flags_at(latest)[0]
    f1 = g > GATE
    seen = already_logged()
    rows, alerts, n_back = [], [], 0
    for b in bases:
        try:
            df = closed_bars(ex, b, n_bars)
        except Exception as e:  # noqa: BLE001
            print(f'{b}: fetch failed {e}')
            continue
        for r in df[(df.t >= start) & (df.t <= latest)].itertuples():
            key = (r.t.strftime('%Y-%m-%d %H:%M'), b)
            if not (r.vr > cut[b]) or r.close == r.open or np.isnan(r.atr) or key in seen:
                continue
            c, a, vr = float(r.close), float(r.atr), float(r.vr)
            gb, pct = flags_at(r.t)
            fb = gb > GATE
            sgn = 1 if c > r.open else -1
            p = float(pct.get(b, np.nan))
            f2 = bool((p < 0.8) if sgn > 0 else (p > 0.2)) if not np.isnan(p) else False
            s1 = bool(fb and f2)
            sl, tp = c - sgn * 2 * a, c + sgn * 4 * a
            rows.append(dict(bar_time=key[0], coin=b, direction='long' if sgn > 0 else 'short', vol_ratio=round(vr, 3),
                             cutoff=round(cut[b], 3), ann30=round(gb, 4), F1=fb, pct=round(p, 3), F2=f2, S1=s1,
                             price=c, atr=a, sl=sl, tp=tp, logged_utc=now.strftime('%Y-%m-%d %H:%M')))
            if r.t < latest:
                n_back += 1
            elif s1:
                alerts.append(f'{b} {"多" if sgn > 0 else "空"} @ {c:.6g}  SL {sl:.6g}  TP {tp:.6g}  量比 {vr:.1f}  費率百分位 {p*100:.0f}')
    rows.sort(key=lambda x: x['bar_time'])
    new = not os.path.exists(LOG)
    with open(LOG, 'a', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(HEART, 'w') as fh:
        fh.write(datetime.now(timezone.utc).isoformat())
    print(f'ann30 {g*100:.1f}% gate {"ON" if f1 else "off"}; {len(bases)} coins; {len(rows)} new events '
          f'({n_back} backfilled from {span} bars since {start:%m-%d %H:%M}); {len(alerts)} S1 alerts')
    if alerts:
        msg = (f'📣 量能爆發 S1 訊號（BTC 費率年化 {g*100:.1f}% > 10%）\n' + '\n'.join(alerts) +
               '\n框架：SL 2×／TP 4×ATR、最長 7 天，抱到出場不干預。\n'
               '依據：開發區 12,134 筆 +0.054R（兩段、15/35 幣皆正）；2026 無樣本，這是它的首次實測。')
        send_telegram_msg(msg)


def report():
    if not os.path.exists(LOG):
        print('no signals logged yet')
        return
    d = pd.read_csv(LOG, parse_dates=['bar_time', 'logged_utc'])
    d['backfilled'] = (d.logged_utc - d.bar_time) > pd.Timedelta(hours=BACKFILL_LAG_H)
    ex = ex_public()
    out = []
    for b, g in d.groupby('coin'):
        since = int(pd.Timestamp(g.bar_time.min(), tz='UTC').timestamp() * 1000)
        o = ex.fetch_ohlcv(f'{b}/USDT:USDT', '1h', since=since, limit=1500)
        df = pd.DataFrame(o, columns=['ts', 'open', 'high', 'low', 'close', 'volume'])
        df['t'] = pd.to_datetime(df.ts, unit='ms')
        df = df.iloc[:-1]
        for r in g.itertuples():
            after = df[df.t > r.bar_time].head(MAX_HOLD)
            if len(after) == 0:
                continue
            sgn = 1 if r.direction == 'long' else -1
            px, status = None, 'OPEN'
            for x in after.itertuples():
                if (x.low <= r.sl) if sgn > 0 else (x.high >= r.sl):
                    px, status = r.sl, 'SL'
                    break
                if (x.high >= r.tp) if sgn > 0 else (x.low <= r.tp):
                    px, status = r.tp, 'TP'
                    break
            if status == 'OPEN' and len(after) >= MAX_HOLD:
                px, status = after.close.iloc[-1], 'TIME'
            if px is None:
                continue
            R = (sgn * (px - r.price) / r.price - COST) / (2 * r.atr / r.price)
            out.append(dict(coin=b, bar_time=r.bar_time, direction=r.direction, S1=r.S1, F1=r.F1, F2=r.F2, backfilled=r.backfilled, status=status, r=R))
    x = pd.DataFrame(out)
    if x.empty:
        print('no closed signals yet')
        return
    x.to_csv(os.path.join(OUT, 'vol_burst_forward_closed.csv'), index=False)
    for lab, m in (('all events', x.index == x.index), ('S1', x.S1), ('F2 only (regime off)', x.F2 & ~x.F1),
                   ('logged on time', ~x.backfilled), ('backfilled after outage', x.backfilled)):
        g = x[m]
        if len(g):
            print(f'{lab:22s} n={len(g):5d} meanR={g.r.mean():+.3f} win={(g.r>0).mean()*100:4.1f}%')
        else:
            print(f'{lab:22s} n=0')


if __name__ == '__main__':
    report() if '--report' in ARGS else scan()
