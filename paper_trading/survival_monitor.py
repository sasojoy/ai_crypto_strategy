"""
10-day survival challenge -- forward paper monitor (read-only, never places an order).

What it tracks
--------------
Round D of the survival research (scripts/survival/round_d, RESEARCH_FINDINGS.md "survival round D") found that its
fixed breeding procedure (breed on all earlier years, pick per signal family on the year before, keep the top 3) beat a
coin-flip-direction twin out of sample in 6 of 6 years (4x target: ~17-20% survival vs ~14-16%). The procedure was run
once more on 2018-01-01..2026-01-01 (breed) and 2026-01-01..2026-12-18 (select) and its picks were frozen in
survival_traders.json (scripts/survival/live/freeze.py). This monitor is the out-of-sample test of those frozen traders:

  * Every day at 00:00 UTC (08:00 Taipei) each frozen trader is dropped into a NEW 10-day challenge with 5,000 USDT.
    Survival traders (surv4x) must reach 20,000; EV traders (ev2x) aim for 10,000. Dying = equity < 50 or liquidation.
  * Market rules are the round D engine, unchanged (survival_engine.py): decisions at 15m closes, fills next bar,
    SL/TP fixed at entry and changed only at 15m closes, SL before TP inside a bar, 20x cap, taker/maker fees, slippage,
    1%-of-hourly-volume order cap, cross-margin liquidation at the bar's adverse extreme, funding.
  * Each run replays every open challenge from its start on the stored 15m bars up to the last closed bar. The
    traders are deterministic, so the replay is exactly what a live trader following the rules would have done.
  * When a challenge ends it is written once to state/survival_results.csv together with its coin-flip-direction twin
    (same entries, random direction, 10 seeds) -- the control the research used.

Data: Binance USDT-M futures public 15m klines + funding for the 50 research symbols, from 2025-01-01 (the signal
look-backs need >1 year of history; checked to reproduce the research signal arrays exactly). First run downloads the
history from data.binance.vision (monthly files), then keeps up to date from fapi.binance.com.

Run every 15 minutes at :01/:16/:31/:46 (see README "survival_monitor"). Telegram via src/notifier.py.
Own state files: state/survival_bars.npz, state/survival_state.json, state/survival_results.csv.

Options (testing only): --source vision (use only data.binance.vision daily files), --no-telegram, --state-dir DIR,
--asof "YYYY-MM-DD HH:MM" (pretend the clock is this UTC time), --first-start YYYY-MM-DD.
"""
import argparse, csv, io, json, os, sys, time, zipfile
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import survival_engine as eng
import survival_engine_k as eng_k   # round K/L traders (18 genes: + all-in endgame)
import survival_engine_m as eng_m   # round M/N traders (19 genes: + endgame coin)
from survival_signals import FAMS, compute as compute_signals

SYMS = ('BTCUSDT ETHUSDT BNBUSDT XRPUSDT ADAUSDT SOLUSDT DOGEUSDT DOTUSDT AVAXUSDT MATICUSDT LINKUSDT LTCUSDT BCHUSDT '
        'TRXUSDT ETCUSDT XLMUSDT EOSUSDT ATOMUSDT FILUSDT UNIUSDT NEARUSDT AAVEUSDT SANDUSDT MANAUSDT AXSUSDT FTMUSDT '
        'APEUSDT OPUSDT ARBUSDT SUIUSDT SEIUSDT TIAUSDT INJUSDT WIFUSDT 1000PEPEUSDT LUNAUSDT FTTUSDT SRMUSDT ICPUSDT '
        '1000SHIBUSDT TONUSDT XMRUSDT ZECUSDT DASHUSDT WLDUSDT ORDIUSDT ENAUSDT NEOUSDT ONTUSDT IOTAUSDT').split()
assert len(SYMS) == 50 and SYMS[0] == 'BTCUSDT'   # column order matters (BTC=0, BTC/ETH margin & slippage)
STEP = 15 * 60 * 1000
W0 = int(pd.Timestamp('2025-01-01', tz='UTC').value // 10**6)   # fixed grid origin: never moves, so replays are stable
FIRST_START = '2026-12-18'          # first challenge day (selection data ended 2026-12-18 00:00 UTC)
CONFMAP = [f for f in FAMS if f != 'random']
SLIP = np.array([0.0003 if s in ('BTCUSDT', 'ETHUSDT') else 0.001 for s in SYMS])
TWIN_SEEDS = 10
VISION = 'https://data.binance.vision/data/futures/um'
FAPI = 'https://fapi.binance.com/fapi/v1'


def utc(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


def taipei(ms):
    return (utc(ms) + timedelta(hours=8)).strftime('%m-%d %H:%M')


# ----------------------------------------------------------------------------------------------- data store
class Bars:
    """15m OHLCV(quote volume)+funding on a fixed grid starting at W0. float32 like the research data."""

    def __init__(self, path):
        self.path = path
        if os.path.exists(path):
            z = np.load(path)
            self.a = {k: z[k] for k in 'OHLCVF'}
            self.kl_last = z['kl_last'].astype(np.int64)   # last kline open time stored, per symbol (0 = none)
            self.fr_last = z['fr_last'].astype(np.int64)   # last funding time stored, per symbol
            self.boot = z['boot'].astype(bool)              # archive bootstrap done, per symbol
        else:
            self.a = {k: np.full((0, 50), np.nan, np.float32) for k in 'OHLCV'}
            self.a['F'] = np.zeros((0, 50), np.float32)
            self.kl_last = np.zeros(50, np.int64)
            self.fr_last = np.zeros(50, np.int64)
            self.boot = np.zeros(50, bool)

    @property
    def T(self):
        return self.a['C'].shape[0]

    def grow(self, T):
        if T <= self.T:
            return
        add = T - self.T
        for k in 'OHLCV':
            self.a[k] = np.vstack([self.a[k], np.full((add, 50), np.nan, np.float32)])
        self.a['F'] = np.vstack([self.a['F'], np.zeros((add, 50), np.float32)])

    def put_klines(self, j, rows):
        """rows: [open_ms, o, h, l, c, quote_vol]"""
        if not rows:
            return
        r = np.array(rows, dtype=np.float64)
        idx = ((r[:, 0].astype(np.int64) - W0) // STEP)
        ok = idx >= 0
        r, idx = r[ok], idx[ok]
        if len(idx) == 0:
            return
        self.grow(int(idx.max()) + 1)
        for c, k in enumerate('OHLC'):
            self.a[k][idx, j] = r[:, 1 + c]
        self.a['V'][idx, j] = r[:, 5]
        self.kl_last[j] = max(self.kl_last[j], int(r[:, 0].max()))

    def put_funding(self, j, rows):
        """rows: [funding_ms, rate]. Same convention as scripts/survival/build.py: added at the bar containing it."""
        for t, rate in rows:
            t = int(t)
            if t <= self.fr_last[j]:
                continue
            i = (t - W0) // STEP
            if i < 0:
                continue
            self.grow(i + 1)
            self.a['F'][i, j] += rate
            self.fr_last[j] = t

    def save(self):
        tmp = self.path + '.tmp.npz'
        np.savez(tmp, kl_last=self.kl_last, fr_last=self.fr_last, boot=self.boot, **self.a)
        os.replace(tmp, self.path)


def _zip_csv(content):
    z = zipfile.ZipFile(io.BytesIO(content))
    txt = z.read(z.namelist()[0]).decode()
    return [l.split(',') for l in txt.splitlines() if l and l[0].isdigit()]


def _get(url, params=None, tries=4):
    for a in range(tries):
        try:
            r = requests.get(url, params=params, timeout=20)
            if r.status_code in (404, 400):
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if a == tries - 1:
                raise
            time.sleep(2 * (a + 1))


def vision_klines(sym, period):
    """period 'YYYY-MM' (monthly) or 'YYYY-MM-DD' (daily)."""
    kind = 'monthly' if len(period) == 7 else 'daily'
    r = _get(f'{VISION}/{kind}/klines/{sym}/15m/{sym}-15m-{period}.zip')
    if r is None:
        return None
    out = []
    for p in _zip_csv(r.content):
        t = int(p[0]); t = t // 1000 if t > 1e14 else t
        out.append([t, float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[7])])
    return out


def vision_funding(sym, month):
    r = _get(f'{VISION}/monthly/fundingRate/{sym}/{sym}-fundingRate-{month}.zip')
    if r is None:
        return None
    out = []
    for p in _zip_csv(r.content):
        t = int(p[0]); t = t // 1000 if t > 1e14 else t
        out.append([t, float(p[2])])
    return out


def fapi_klines(sym, start_ms, end_ms):
    out = []
    while start_ms < end_ms:
        r = _get(f'{FAPI}/klines', dict(symbol=sym, interval='15m', startTime=start_ms, limit=1500))
        if r is None:
            break
        rows = r.json()
        if not rows:
            break
        for k in rows:
            if int(k[0]) + STEP <= end_ms:           # closed bars only
                out.append([int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[7])])
        nxt = int(rows[-1][0]) + STEP
        if nxt <= start_ms or len(rows) < 1500:
            break
        start_ms = nxt
        time.sleep(0.25)
    return out


def fapi_funding(sym, start_ms):
    out = []
    while True:
        r = _get(f'{FAPI}/fundingRate', dict(symbol=sym, startTime=start_ms, limit=1000))
        if r is None:
            break
        rows = r.json()
        out += [[int(x['fundingTime']), float(x['fundingRate'])] for x in rows]
        if len(rows) < 1000:
            break
        start_ms = int(rows[-1]['fundingTime']) + 1
        time.sleep(0.25)
    return out


def months_between(a_ms, b_ms):
    m = utc(a_ms).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    out = []
    while m < utc(b_ms):
        out.append(m.strftime('%Y-%m'))
        m = (m + timedelta(days=32)).replace(day=1)
    return out


def fetch_symbol(j, kl_last, fr_last, boot, end_ms, month_start, source):
    """Download what symbol j is missing. Returns ('k'|'f', rows) operations; nothing is written here (threads)."""
    s = SYMS[j]; ops = []
    if not boot:                                           # first run: whole months from the archive
        for m in months_between(W0, month_start):
            rows = vision_klines(s, m)
            if rows:
                ops.append(('k', [r for r in rows if r[0] + STEP <= end_ms])); kl_last = max(kl_last, rows[-1][0])
            rows = vision_funding(s, m)
            if rows:
                ops.append(('f', [r for r in rows if r[0] < end_ms])); fr_last = max(fr_last, rows[-1][0])
    nxt = kl_last + STEP if kl_last else month_start
    if nxt < end_ms:
        if source == 'vision':                             # testing: daily archive files
            d = utc(nxt).replace(hour=0, minute=0)
            while d < utc(end_ms):
                rows = vision_klines(s, d.strftime('%Y-%m-%d'))
                if rows:
                    ops.append(('k', [r for r in rows if r[0] >= nxt and r[0] + STEP <= end_ms]))
                d += timedelta(days=1)
        else:
            ops.append(('k', fapi_klines(s, nxt, end_ms)))
    if source != 'vision':
        ops.append(('f', [r for r in fapi_funding(s, fr_last + 1 if fr_last else month_start) if r[0] < end_ms]))
    return ops


def update_data(bars, now_ms, source, workers=8):
    """Bring every symbol up to the last closed bar before now_ms. Returns the list of symbols that failed."""
    from concurrent.futures import ThreadPoolExecutor
    end_ms = (now_ms - W0) // STEP * STEP + W0             # open time of the still-forming bar
    month_start = int(pd.Timestamp(utc(end_ms).strftime('%Y-%m-01'), tz='UTC').value // 10**6)
    failed = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {j: ex.submit(fetch_symbol, j, int(bars.kl_last[j]), int(bars.fr_last[j]), bool(bars.boot[j]),
                             end_ms, month_start, source) for j in range(50)}
        for j, f in futs.items():
            try:
                ops = f.result()
            except Exception as e:                         # one symbol failing must not stop the others
                failed.append(f'{SYMS[j]}: {e}')
                continue
            for kind, rows in ops:
                (bars.put_klines if kind == 'k' else bars.put_funding)(j, rows)
            bars.boot[j] = True
    bars.grow((end_ms - W0) // STEP)
    return failed


def arrays(bars, T, source):
    """Float64 arrays for the engine over bars [0, T). In vision-only (test) mode funding after the archive's last
    record is the research's synthetic 0.01% per 8h, same as scripts/survival/build.py did for December 2026."""
    D = {k: bars.a[k][:T] for k in 'OHLCVF'}
    if source == 'vision':
        F = D['F'].copy(); t = np.arange(T)
        hrs = ((W0 // STEP + t) * 15) % (8 * 60) == 0
        for j in range(50):
            m = hrs & ((t * STEP + W0) > bars.fr_last[j]) & np.isfinite(D['C'][:, j])
            F[m, j] = 0.0001
        D['F'] = F
    A = {k: D[k].astype(np.float64) for k in 'OHLCF'}
    S = compute_signals(D)
    A['V1h'] = S['v1h'].astype(np.float64)
    A['elig'] = S['elig']; A['sigd'] = S['sigd'].astype(np.float64); A['trend'] = S['trend']
    A['SIG'] = {f: S[f].astype(np.float32) for f in FAMS if f != 'random'}
    A['CONF'] = {f: S['conf_' + f] for f in CONFMAP}
    return A


def replay(A, g, start, target, kmax, seed=12345, universe=None):
    g = np.asarray(g, np.int64)
    f = FAMS[g[0]]
    S = A['SIG'][f] if f != 'random' else A['SIG']['brk4h']
    Cf = A['CONF'][CONFMAP[g[12] - 1]] if g[12] > 0 else A['CONF']['brk4h']
    e = eng_m if len(g) > 18 else eng_k if len(g) > 17 else eng
    E = A['elig']
    if universe:                                  # e.g. round P traders: BTC/ETH only
        E = E & np.array([s in universe for s in SYMS])[None, :]
    return e.sim(int(start), g, float(target), A['O'], A['H'], A['L'], A['C'], A['V1h'], A['F'], S, Cf,
                   E, A['sigd'], A['trend'], SLIP, int(seed), int(kmax))


STATUS = {1: 'SURVIVED', 0: 'TIME_UP', -1: 'BUST', -2: 'LIQUIDATED', 2: 'RUNNING'}


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', choices=['fapi', 'vision'], default='fapi')
    ap.add_argument('--no-telegram', action='store_true')
    ap.add_argument('--state-dir', default=os.path.join(HERE, 'state'))
    ap.add_argument('--asof')
    ap.add_argument('--first-start', default=FIRST_START)
    args = ap.parse_args()
    os.makedirs(args.state_dir, exist_ok=True)
    send = (lambda m: print(m)) if args.no_telegram else _telegram
    now_ms = int(pd.Timestamp(args.asof, tz='UTC').value // 10**6) if args.asof else int(time.time() * 1000)

    traders = json.load(open(os.path.join(HERE, 'survival_traders.json'), encoding='utf-8'))['traders']
    st_path = os.path.join(args.state_dir, 'survival_state.json')
    state = json.load(open(st_path, encoding='utf-8')) if os.path.exists(st_path) else {'challenges': [], 'last_summary_day': None}
    res_path = os.path.join(args.state_dir, 'survival_results.csv')

    bars = Bars(os.path.join(args.state_dir, 'survival_bars.npz'))
    t0 = time.time()
    failed = update_data(bars, now_ms, args.source)
    bars.save()
    # evaluate only up to the last bar every listed coin with recent data has (a late fetch must not look like a gap)
    T = bars.T
    recent = [j for j in range(50) if bars.kl_last[j] >= W0 + (T - 192) * STEP]
    if recent:
        T = min(T, min(int((bars.kl_last[j] - W0) // STEP) + 1 for j in recent))
    last_close_ms = W0 + T * STEP
    print(f'data to {utc(last_close_ms):%Y-%m-%d %H:%M} UTC, {len(recent)} live symbols, {time.time() - t0:.0f}s')
    if failed:
        print('fetch failures:', failed)

    # schedule new challenges: one per trader per UTC day; start bar = the 23:45 bar of the previous day, so the first
    # decision is at the close of the 00:00 bar and the challenge ends at 00:00 UTC ten days later.
    have = {(c['trader'], c['day']) for c in state['challenges']}
    day = pd.Timestamp(args.first_start, tz='UTC')
    new = []
    while int(day.value // 10**6) + STEP <= last_close_ms:   # at least the first bar has closed
        dms = int(day.value // 10**6)
        for tr in traders:
            if (tr['id'], day.strftime('%Y-%m-%d')) not in have:
                c = dict(trader=tr['id'], day=day.strftime('%Y-%m-%d'), start_bar=(dms - W0) // STEP - 1,
                         status='RUNNING', equity=5000.0, trades=0, bars=0)
                state['challenges'].append(c); new.append(c)
        day += pd.Timedelta(days=1)

    open_ch = [c for c in state['challenges'] if c['status'] == 'RUNNING']
    unlogged = [c for c in state['challenges'] if c['status'] != 'RUNNING' and not c.get('logged')]
    if not open_ch and not unlogged:
        json.dump(state, open(st_path, 'w', encoding='utf-8'), indent=1)
        print('Run complete (no open challenge)')
        return
    A = arrays(bars, T, args.source)
    byid = {t['id']: t for t in traders}
    finished = []
    for c in open_ch:
        tr = byid[c['trader']]
        kmax = T - 1 - c['start_bar']
        out = replay(A, tr['g'], c['start_bar'], tr['target'], kmax, universe=tr.get('universe'))
        stt, eq, k, ntr = int(out[0]), float(out[1]), int(out[2]), int(out[3])
        c.update(equity=round(eq, 2), trades=ntr, bars=k)
        pos = []
        for i in range(3):
            if out[4][i] >= 0 and stt == 2:
                j = int(out[4][i])
                pos.append(dict(sym=SYMS[j], side='L' if out[5][i] > 0 else 'S', entry=float(out[6][i]),
                                sl=float(out[7][i]), tp=float(out[8][i])))
        c['open_positions'] = pos
        if stt != 2:
            c['status'] = STATUS[stt]
            c['end_ms'] = W0 + (c['start_bar'] + min(k + 1, eng.BARS) + 1) * STEP   # close of the last bar played
            c['logged'] = False
            finished.append(c)

    if finished:
        msg = ['【十天生存挑戰】梯次結束（模擬盤，沒有下任何單）']
        for c in finished:
            tr = byid[c['trader']]
            icon = {'SURVIVED': '🏆', 'TIME_UP': '⌛', 'BUST': '💀', 'LIQUIDATED': '💀'}[c['status']]
            eq = c['equity'] if c['status'] in ('SURVIVED', 'TIME_UP') else 0
            msg.append(f"{icon} {tr['name']}｜{c['day']} 梯：{c['status']}，結束資金 {eq:,.0f}（目標 {tr['target']:,.0f}），"
                       f"{c['trades']} 筆，台北 {taipei(c['end_ms'])} 結束")
        send('\n'.join(msg))

    # once the full 10 days have passed, run the coin-flip-direction twin (the research control: same trader,
    # direction by coin flip, 10 seeds) and write the challenge to the results log, once.
    logged = []
    for c in [c for c in state['challenges'] if c['status'] != 'RUNNING' and not c.get('logged')]:
        if T - 1 - c['start_bar'] < eng.BARS:
            continue
        tr = byid[c['trader']]
        fg = np.array(tr['g'], np.int64); fg[11] = 1
        tw = [replay(A, fg, c['start_bar'], tr['target'], eng.BARS, seed=c['start_bar'] * 17 + s * 104729,
                     universe=tr.get('universe'))
              for s in range(TWIN_SEEDS)]
        c['twin_survival'] = float(np.mean([int(o[0]) == 1 for o in tw]))
        c['twin_equity'] = float(np.mean([0.0 if int(o[0]) < 0 else float(o[1]) for o in tw]))
        c['logged'] = True
        logged.append(c)
    new_file = not os.path.exists(res_path)
    with open(res_path, 'a', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(['day', 'trader', 'objective', 'family', 'target', 'status', 'end_equity', 'trades',
                        'bars_used', 'ended_utc', 'twin_survival_rate', 'twin_mean_equity'])
        for c in logged:
            tr = byid[c['trader']]
            w.writerow([c['day'], c['trader'], tr['objective'], tr['family'], tr['target'], c['status'],
                        c['equity'] if c['status'] in ('SURVIVED', 'TIME_UP') else 0.0, c['trades'], c['bars'],
                        utc(c['end_ms']).strftime('%Y-%m-%d %H:%M'), c['twin_survival'], round(c['twin_equity'], 2)])

    # daily summary on the first run after 00:00 UTC
    today = utc(last_close_ms).strftime('%Y-%m-%d')
    if state.get('last_summary_day') != today and utc(last_close_ms).hour < 6:
        state['last_summary_day'] = today
        send(summary(state, traders))

    json.dump(state, open(st_path, 'w', encoding='utf-8'), indent=1)
    print(f'{len(open_ch)} challenges replayed, {len(finished)} finished, {len(logged)} logged, {len(new)} new. Run complete')


def summary(state, traders):
    lines = ['📊【十天生存挑戰 每日總結】（模擬盤，不下單）']
    for tr in traders:
        cs = [c for c in state['challenges'] if c['trader'] == tr['id']]
        done = [c for c in cs if c.get('logged')]
        run = [c for c in cs if c['status'] == 'RUNNING']
        if done:
            surv = np.mean([c['status'] == 'SURVIVED' for c in done])
            eq = np.mean([c['equity'] if c['status'] in ('SURVIVED', 'TIME_UP') else 0.0 for c in done])
            tw = np.mean([c['twin_survival'] for c in done])
            twe = np.mean([c['twin_equity'] for c in done])
            lines.append(f"{tr['name']}：完成 {len(done)} 梯，存活 {surv:.0%}（對照組 {tw:.0%}），"
                         f"平均結束資金 {eq:,.0f}（對照組 {twe:,.0f}）")
        else:
            lines.append(f"{tr['name']}：還沒有滿十天的梯次")
        if run:
            eqs = ', '.join(f"{c['day'][5:]}:{c['equity']:,.0f}" for c in run[-10:])
            lines.append(f"  進行中 {len(run)} 梯（開始日:目前資金）{eqs}")
    return '\n'.join(lines)


def _telegram(msg):
    try:
        from src.notifier import send_telegram_msg
        send_telegram_msg(msg)
    except Exception as e:
        print('telegram failed:', e)
        print(msg)


if __name__ == '__main__':
    main()
