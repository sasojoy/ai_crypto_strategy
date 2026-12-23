"""
備案 C：散戶多空比擁擠 → 做空 5 天（E2S）的每日監控與前向紀錄。唯讀、不下單。

規則（凍結，和 scripts/prereg_positioning.py 的 H_E2 空側、scripts/active_checks_20261223/g2.py 相同）：
  每個幣每天取「全體帳戶多空比」當天最後一筆（UTC 23:55），取對數，對自己過去 90 天（至少 60 天，含當天）算 z。
  日收盤（UTC 00:00，台北 08:00）z > 1 = 散戶擠著做多 → 記一筆做空，抱 5 天；同一幣持倉中不重進。
  每筆淨報酬 = −ln(出場價／進場價) + 持倉期間收到的資金費 − 0.14%。

證據與限制（2026-12-23，見 README「備案補查」）：
  48 個沒看過的幣 2022-01～2026-11：每筆 +1.39%，但其中約 0.75% 是「這幾年任何一天空山寨都賺」。
  優勢來自「挑對時間」（訊號多的日子之後整個山寨偏弱），不是「挑對幣」（同期比其他幣只多 0.035%）。
  所有幣一起平移訊號日的安慰劑：實際比安慰劑多 0.68%，p 0.011；逐年 2022、2023 明顯，2024～2026 各年單獨都不顯著。
所以前向看的指標是「超額」= 訊號單的每筆平均 − 同一段期間幣池任意一天做空 5 天的平均。

判定線（2026-12-23 訂，之後不改）：安慰劑在 4.83 年的標準差是 0.327%，照根號時間換算到各判定日。
  停損線 = 真有 +0.68% 超額時的 5% 分位；確認線 = 沒有擇時本事時的 95% 分位。只在第 91、182、365 天判定。
  就算是真的，一年後超過確認線的機率也只有約 24%：這個追蹤主要用來抓「明顯不行」。

前向紀錄從 2026-12-01 起（回測資料到 11-30；12-01～12-22 是規則凍結後才第一次讀的資料，補算；之後每天即時）。
幣池：養蠱 50 幣 + 另外 48 幣裡目前還在交易的。資料：幣安公開 API（多空比 5 分鐘、日 K、資金費）；API 的多空比只留 30 天，
更早的從 data.binance.vision 每日 metrics 檔補。狀態在 state/crowd_short.json、state/crowd_short_trades.csv。

  ..\\venv\\Scripts\\pythonw.exe crowd_short_monitor.py           # 排程用：每天 UTC 00:10 之後跑一次（重複跑沒關係）
  ..\\venv\\Scripts\\python.exe -X utf8 crowd_short_monitor.py --no-telegram
"""
import csv, io, json, math, os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import src.tasklog  # noqa: F401  (pythonw: stdout/stderr -> logs/tasks/)
import numpy as np
import pandas as pd
import requests

from survival_monitor import SYMS

OTHER48 = ('ALGOUSDT GTCUSDT GALAUSDT HBARUSDT EGLDUSDT CHZUSDT CRVUSDT VETUSDT ZENUSDT 1000XECUSDT IOTXUSDT COMPUSDT '
           'KAVAUSDT ARUSDT C98USDT RUNEUSDT ZILUSDT TRBUSDT ONEUSDT BATUSDT OGNUSDT ENSUSDT BTCDOMUSDT RLCUSDT CELOUSDT '
           'LPTUSDT SUSHIUSDT THETAUSDT DYDXUSDT SKLUSDT 1INCHUSDT RVNUSDT GRTUSDT XTZUSDT SNXUSDT PEOPLEUSDT IOSTUSDT '
           'RSRUSDT HOTUSDT QTUMUSDT COTIUSDT BANDUSDT YFIUSDT ROSEUSDT MASKUSDT ALICEUSDT ENJUSDT CTSIUSDT').split()
POOL = list(SYMS) + OTHER48
FIRST_DAY = '2026-12-01'       # 第一個可以進場的日收盤（UTC 日期）；寫死，不要改
LIVE_DAY = '2026-12-23'        # 這天起是即時記錄，之前是補算
HOLD, ZCUT, WIN, MINWIN, COST = 5, 1.0, 90, 60, 0.0014
EDGE, SD_YEARS, SD = 0.0068, 4.83, 0.00327      # 回測超額、安慰劑的年數與標準差（g4.py）
CHECK = (91, 182, 365)
STATE = os.path.join(HERE, 'state')
OUT = os.path.join(STATE, 'crowd_short.json')
CSV = os.path.join(STATE, 'crowd_short_trades.csv')
FAPI = 'https://fapi.binance.com'
VISION = 'https://data.binance.vision/data/futures/um/daily/metrics/{s}/{s}-metrics-{d}.zip'
DAY = 86400_000
S = requests.Session()
S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=3))


def ms(day):
    return int(pd.Timestamp(day, tz='UTC').value // 10**6)


def dstr(t):
    return pd.Timestamp(t, unit='ms').strftime('%Y-%m-%d')


def get(url, **params):
    r = S.get(url, params=params, timeout=30)
    if r.status_code in (400, 404):
        return None
    r.raise_for_status()
    return r


def ratio_api(sym, day):
    """當天最後一筆（23:55）全體帳戶多空比；API 只留約 30 天。"""
    r = get(FAPI + '/futures/data/globalLongShortAccountRatio', symbol=sym, period='5m', limit=1, endTime=ms(day) + DAY - 1)
    rows = r.json() if r is not None else []
    if rows and ms(day) <= int(rows[-1]['timestamp']) < ms(day) + DAY:
        return float(rows[-1]['longShortRatio'])
    return None


def ratio_vision(sym, day):
    r = get(VISION.format(s=sym, d=day))
    if r is None:
        return None
    x = pd.read_csv(zipfile.ZipFile(io.BytesIO(r.content)).open(f'{sym}-metrics-{day}.csv'))
    v = float(x['count_long_short_ratio'].iloc[-1])
    return v if v > 0 else None


def ratio(a):
    sym, day, old = a
    try:
        v = None if old else ratio_api(sym, day)
        return sym, day, v if v is not None else ratio_vision(sym, day)
    except Exception as e:
        print('ratio failed', sym, day, type(e).__name__)
        return sym, day, None


def klines(sym):
    r = get(FAPI + '/fapi/v1/klines', symbol=sym, interval='1d', limit=200)
    return sym, {dstr(k[0]): float(k[4]) for k in (r.json() if r is not None else [])}


def funding(a):
    sym, start = a
    out = []
    while True:
        r = get(FAPI + '/fapi/v1/fundingRate', symbol=sym, startTime=start, limit=1000)
        rows = r.json() if r is not None else []
        out += [[int(x['fundingTime']), float(x['fundingRate'])] for x in rows]
        if len(rows) < 1000:
            return sym, out
        start = int(rows[-1]['fundingTime']) + 1


def load():
    try:
        return json.load(open(OUT, encoding='utf-8'))
    except (OSError, ValueError):
        return dict(ratio={}, trades=[], done=None, funding={}, bench={})


def save(st):
    os.makedirs(STATE, exist_ok=True)
    with open(OUT + '.tmp', 'w', encoding='utf-8') as fh:
        json.dump(st, fh, ensure_ascii=False)
    os.replace(OUT + '.tmp', OUT)
    rows = st['trades']
    if rows:
        with open(CSV + '.tmp', 'w', encoding='utf-8-sig', newline='') as fh:
            w = csv.DictWriter(fh, ['coin', 'entry_day', 'exit_day', 'z', 'ratio', 'entry', 'exit', 'net', 'live'])
            w.writeheader()
            w.writerows({k: r.get(k) for k in w.fieldnames} for r in rows)
        os.replace(CSV + '.tmp', CSV)


def short_net(px, fund, sym, d0, d1):
    """在 d0 日收盤做空、d1 日收盤平倉的淨報酬；缺價回傳 None。"""
    a, b = px.get(sym, {}).get(d0), px.get(sym, {}).get(d1)
    if not a or not b:
        return None
    lo, hi = ms(d0) + DAY, ms(d1) + DAY                      # 日收盤 = 隔天 00:00；那一刻的結算算在前一段
    f = sum(r for t, r in fund.get(sym, []) if lo < t <= hi)
    return -math.log(b / a) + f - COST


def update(now_ms=None):
    """補資料、處理到最後一個已收盤的 UTC 日。回傳 (狀態, 這次新處理的日子)。"""
    now_ms = now_ms or int(time.time() * 1000)
    last = dstr(now_ms // DAY * DAY - DAY)                   # 最後一個已收盤的 UTC 日
    st = load()
    live = {s['symbol'] for s in get(FAPI + '/fapi/v1/exchangeInfo').json()['symbols'] if s['status'] == 'TRADING'}
    pool = [s for s in POOL if s in live]
    days = [d.strftime('%Y-%m-%d') for d in pd.date_range(pd.Timestamp(FIRST_DAY) - pd.Timedelta(days=WIN + 5), last)]
    need = [(s, d, ms(d) < now_ms - 27 * DAY) for s in pool for d in days if d not in st['ratio'].get(s, {})]
    with ThreadPoolExecutor(12) as ex:
        for s, d, v in ex.map(ratio, need):
            st['ratio'].setdefault(s, {})[d] = v             # None 也記下，避免每次重抓；只有最近 3 天會重試
        px = dict(ex.map(klines, pool))
        for s, rows in ex.map(funding, [(s, max([t for t, _ in st['funding'].get(s, [])] + [ms(FIRST_DAY)]) + 1) for s in pool]):
            st['funding'][s] = st['funding'].get(s, []) + rows
    for s in pool:                                           # 最近 3 天缺的值下次重試
        for d in days[-3:]:
            if st['ratio'][s].get(d) is None:
                st['ratio'][s].pop(d, None)
    R = pd.DataFrame({s: pd.Series(st['ratio'][s], dtype=float) for s in pool}).reindex(days)
    L = np.log(R.where(R > 0))
    Z = (L - L.rolling(WIN, min_periods=MINWIN).mean()) / L.rolling(WIN, min_periods=MINWIN).std()
    todo = [d for d in days if d >= FIRST_DAY and (st['done'] is None or d > st['done'])]
    for d in todo:
        busy = {t['coin'] for t in st['trades'] if t['exit_day'] > d}
        for s in pool:
            z = Z.at[d, s]
            if np.isfinite(z) and z > ZCUT and s not in busy and px.get(s, {}).get(d):
                st['trades'].append(dict(coin=s, entry_day=d, exit_day=(pd.Timestamp(d) + pd.Timedelta(days=HOLD)).strftime('%Y-%m-%d'),
                                         z=round(float(z), 2), ratio=float(R.at[d, s]), entry=px[s][d], exit=None, net=None, live=d >= LIVE_DAY))
        st['done'] = d
    for t in st['trades']:
        if t['net'] is None and t['exit_day'] <= last:
            n = short_net(px, st['funding'], t['coin'], t['entry_day'], t['exit_day'])
            if n is not None:
                t.update(exit=px[t['coin']][t['exit_day']], net=round(n, 6))
    for d in days:                                           # 對照：幣池每個幣在 d 日做空 5 天的平均
        e = (pd.Timestamp(d) + pd.Timedelta(days=HOLD)).strftime('%Y-%m-%d')
        if d >= FIRST_DAY and e <= last and d not in st['bench']:
            v = [x for x in (short_net(px, st['funding'], s, d, e) for s in pool) if x is not None]
            if len(v) >= 20:
                st['bench'][d] = round(float(np.mean(v)), 6)
    st['last'], st['pool'] = last, len(pool)
    save(st)
    return st, todo


def lines(days):
    sd = SD * math.sqrt(SD_YEARS * 365 / max(days, 1))
    return EDGE - 1.645 * sd, 1.645 * sd


def stats(st):
    done = [t for t in st['trades'] if t['net'] is not None]
    b = list(st['bench'].values())
    net = float(np.mean([t['net'] for t in done])) if done else None
    bench = float(np.mean(b)) if b else None
    return dict(n=len(done), wins=sum(t['net'] > 0 for t in done), net=net, bench=bench,
                excess=None if net is None or bench is None else net - bench,
                days=(ms(st['last']) - ms(FIRST_DAY)) // DAY + 1, open=[t for t in st['trades'] if t['net'] is None])


def text(st):
    if not st or not st.get('last'):
        return '備案 C 還沒有資料。'
    s = stats(st)
    L = [f"備案 C：散戶多空比擁擠 → 做空 5 天（紀錄用，不下單）", f"資料到 UTC {st['last']} 收盤，幣池 {st['pool']} 個幣，{FIRST_DAY} 起第 {s['days']} 天"]
    if s['n']:
        L.append(f"已結束 {s['n']} 筆、賺 {s['wins']} 筆，每筆平均 {s['net'] * 100:+.2f}%")
        if s['excess'] is not None:
            lo, hi = lines(s['days'])
            pos = '跌破停損線' if s['excess'] < lo else '超過確認線' if s['excess'] > hi else '兩線之間'
            L.append(f"同期任意一天做空的平均 {s['bench'] * 100:+.2f}% → 超額 {s['excess'] * 100:+.2f}%")
            L.append(f"判定線（第 {s['days']} 天）：停損 {lo * 100:+.2f}%／確認 {hi * 100:+.2f}% → {pos}")
    else:
        L.append('還沒有結束的單。')
    nxt = next((c for c in CHECK if c > s['days']), None)
    if nxt:
        L.append(f"下次正式判定：{(pd.Timestamp(FIRST_DAY) + pd.Timedelta(days=nxt)).strftime('%Y-%m-%d')}（第 {nxt} 天）；其他時候只看位置。")
    if s['open']:
        L.append(f"進行中 {len(s['open'])} 筆（幣 進場日→出場日 進場價 z）：")
        L += [f"・{t['coin'][:-4]} {t['entry_day'][5:]}→{t['exit_day'][5:]} {t['entry']:g} z{t['z']:+.1f}" for t in sorted(s['open'], key=lambda t: t['exit_day'])[:40]]
    return '\n'.join(L)


def daily_msg(st, day):
    new = [t for t in st['trades'] if t['entry_day'] == day]
    closed = [t for t in st['trades'] if t['exit_day'] == day and t['net'] is not None]
    if not new and not closed:
        return None
    L = [f"📉 備案 C 多空比擁擠（UTC {day} 收盤；紀錄用，不下單）"]
    if new:
        L.append(f"新訊號 {len(new)} 個（散戶多空比高於自己 90 天平均 1 個標準差以上），記做空、{new[0]['exit_day'][5:]} 收盤出場：")
        L += [f"・{t['coin'][:-4]}　多空比 {t['ratio']:.2f}（z {t['z']:+.1f}）　進場參考價 {t['entry']:g}" for t in sorted(new, key=lambda t: -t['z'])]
    if closed:
        L.append(f"今天到期 {len(closed)} 筆，平均 {np.mean([t['net'] for t in closed]) * 100:+.2f}%：" + '、'.join(f"{t['coin'][:-4]} {t['net'] * 100:+.1f}%" for t in closed))
    s = stats(st)
    if s['n'] and s['excess'] is not None:
        L.append(f"累計 {s['n']} 筆，每筆 {s['net'] * 100:+.2f}%，超額 {s['excess'] * 100:+.2f}%。傳 /crowd 看全部。")
    return '\n'.join(L)


def main():
    st, todo = update()
    print(f"data to {st['last']}, pool {st['pool']}, processed {len(todo)} day(s), trades {len(st['trades'])}")
    msg = daily_msg(st, st['last']) if todo and todo[-1] == st['last'] else None
    if msg and '--no-telegram' not in sys.argv:
        try:
            from src.notifier import send_telegram_msg
            send_telegram_msg(msg)
        except Exception as e:
            print('telegram failed:', type(e).__name__)
    elif msg:
        print(msg)
    if '--no-telegram' in sys.argv:
        print(text(st))


if __name__ == '__main__':
    main()
