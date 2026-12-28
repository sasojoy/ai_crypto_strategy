"""
備案 B：橫截面資金費率套息（K1）的每週紙上追蹤。唯讀、不下單。

規則（凍結，和 scripts/active_checks_20261223/h1.py 的 k1d、k2.py 的 158 幣相同）：
  每週日的日收盤（UTC 週一 00:00，台北週一 08:00）換倉。
  分數 = 每個幣過去 7 個 UTC 日（含週日）的「每日資金費合計」平均，至少要有 5 天資料。
  做多分數最低的 20%、做空分數最高的 20%，兩邊各佔 0.5、幣與幣等權；抱到下個週日收盤。
  每週淨報酬 = 權重 × 價格報酬 − 權重 × 持倉期間的資金費 − 0.07% × 權重變動量。
幣池：養蠱 50 幣 + other48 + third60，共 158 個，只用目前還在交易的。

和回測的兩個差別（都是讓紙上紀錄更接近真實）：
  1. 資金費算「進場之後到出場那一刻」的結算（進場瞬間那次不算、出場瞬間那次算）；回測是照日曆日加總，剛好錯開一次結算。
  2. 回測事後知道哪個幣週內下市而不選它；這裡不知道，持有中的幣沒價格時用最後一個日收盤結算。
  3. 很多幣的費率長期貼在預設值（每 8 小時 0.01%），分數完全相同；回測在同分時的先後是程式排序的偶然結果，
     這裡固定照幣池順序。同分的幣誰進誰不進在統計上沒有差別。

證據與限制（2026-12-24，README「備案補查」）：158 幣 2020-02～2026-11 Sharpe 1.60（2024 起 1.32），最大回撤 34%（2024 起 23%），
  最差一週 −12%；逐年淨 2022、2023、2024 約 0。每邊約 30 個小幣，成本假設每邊 0.07%，真實成交沒驗過。

判定線（2026-12-29 訂，之後不改）：用回測 2024 起的水準（每週平均 +0.415%、標準差 2.269%，151 週，週與週幾乎不相關）。
  停損線 = 真有這個優勢時累計報酬的 5% 分位；確認線 = 完全沒優勢時的 95% 分位。只在第 13、26、52 週結束時判定。
  就算是真的，一年後超過確認線的機率也只有約 37%：這個追蹤主要用來抓「明顯不行」。

前向紀錄從 2026-11-29（週日）收盤那次換倉開始（回測資料到 11-30）；到 2026-12-27 那次為止是補算，之後即時。
狀態在 state/carry.json、state/carry_weeks.csv。

  ..\\venv\\Scripts\\pythonw.exe carry_monitor.py                 # 排程用：每天 UTC 00:20 之後跑一次（重複跑沒關係）
  ..\\venv\\Scripts\\python.exe -X utf8 carry_monitor.py --no-telegram
"""
import csv, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import src.tasklog  # noqa: F401  (pythonw: stdout/stderr -> logs/tasks/)
import pandas as pd
import requests

from survival_monitor import SYMS
from crowd_short_monitor import OTHER48

THIRD60 = ('1000BONKUSDT 1000FLOKIUSDT 1000LUNCUSDT ACEUSDT AEVOUSDT API3USDT APTUSDT ARKMUSDT ARKUSDT AXLUSDT BEAMXUSDT '
           'BIGTIMEUSDT BLURUSDT BOMEUSDT BSVUSDT CAKEUSDT CFXUSDT CKBUSDT CYBERUSDT DYMUSDT ETHFIUSDT FETUSDT IMXUSDT IOUSDT '
           'JASMYUSDT JTOUSDT JUPUSDT KASUSDT LDOUSDT LISTAUSDT LSKUSDT LUNA2USDT MAGICUSDT MEMEUSDT MINAUSDT NMRUSDT NOTUSDT '
           'ONDOUSDT PENDLEUSDT PIXELUSDT PORTALUSDT PYTHUSDT QNTUSDT REZUSDT SPELLUSDT SSVUSDT STRKUSDT STXUSDT TAOUSDT '
           'TNSRUSDT TURBOUSDT TWTUSDT UMAUSDT USDCUSDT WOOUSDT WUSDT XVGUSDT ZETAUSDT ZKUSDT ZROUSDT').split()
POOL = list(SYMS) + OTHER48 + THIRD60
FIRST = '2026-11-29'           # 第一次換倉的週日（UTC 日期）；寫死，不要改
LIVE = '2027-01-03'            # 這個週日起的換倉是即時記錄，之前是補算
FRAC, FEE, MINDAYS = 0.2, 0.0007, 5
MU, SD = 0.00415, 0.02269      # 回測 2024 起的每週淨報酬平均與標準差（158 幣）
CHECK = (13, 26, 52)
STATE = os.path.join(HERE, 'state')
OUT = os.path.join(STATE, 'carry.json')
CSV = os.path.join(STATE, 'carry_weeks.csv')
FAPI = 'https://fapi.binance.com'
DAY = 86400_000
S = requests.Session()
S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=3))


def ms(day):
    return int(pd.Timestamp(day, tz='UTC').value // 10**6)


def dstr(t):
    return pd.Timestamp(t, unit='ms').strftime('%Y-%m-%d')


def plus(day, n):
    return (pd.Timestamp(day) + pd.Timedelta(days=n)).strftime('%Y-%m-%d')


def get(url, **params):
    r = S.get(url, params=params, timeout=30)
    if r.status_code in (400, 404):
        return None
    r.raise_for_status()
    return r


def klines(a):
    sym, start = a
    r = get(FAPI + '/fapi/v1/klines', symbol=sym, interval='1d', startTime=start, limit=1500)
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


def fetch(pool, start_day):
    """日收盤 {幣: {日: 價}} 與資金費 {幣: [[時間, 費率]]}，從 start_day 起。"""
    with ThreadPoolExecutor(12) as ex:
        px = dict(ex.map(klines, [(s, ms(start_day)) for s in pool]))
        fund = dict(ex.map(funding, [(s, ms(start_day)) for s in pool]))
    return px, fund


def fsum(fund, sym, lo, hi, calendar=False):
    """資金費合計。calendar=False：lo < t <= hi（實際拿得到的）；True：lo <= t < hi（回測的日曆日算法）。
    結算時間戳常晚幾毫秒，先四捨五入到秒再比。"""
    tot = 0.0
    for t, r in fund.get(sym, ()):
        t = round(t / 1000) * 1000
        if (lo <= t < hi) if calendar else (lo < t <= hi):
            tot += r
    return tot


def score(px, fund, pool, s):
    """週日 s 的分數：過去 7 個 UTC 日的每日資金費合計平均；有價格的日子才算有資料，至少 5 天。"""
    out = {}
    for c in pool:
        p = px.get(c, {})
        if not p.get(s):
            continue
        days = [d for d in (plus(s, -i) for i in range(7)) if p.get(d)]
        if len(days) >= MINDAYS:
            out[c] = sum(fsum(fund, c, ms(d), ms(d) + DAY, True) for d in days) / len(days)
    return out


def pick(sc):
    """回傳 (做多清單, 做空清單)；不足每邊 2 個回傳 None。"""
    order = sorted(sc, key=lambda c: round(sc[c], 9))        # 穩定排序：分數相同時照幣池順序
    n = int(round(len(order) * FRAC))
    return (order[:n], order[-n:]) if n >= 2 else None


def weights(w):
    out = {c: 0.5 / len(w['long']) for c in w['long']}
    out.update({c: -0.5 / len(w['short']) for c in w['short']})
    return out


def last_px(p, day):
    """day 當天的日收盤；沒有就用之前最後一個（下市）。"""
    if p.get(day):
        return p[day]
    prev = [d for d in p if d <= day and p[d]]
    return p[max(prev)] if prev else None


def pnl(px, fund, w, s, e, calendar=False):
    """權重 w 從 s 日收盤抱到 e 日收盤：回傳 (價格, 資金費, 多方價格, 空方價格)。"""
    price = fnd = lg = sh = 0.0
    lo, hi = (ms(s) + DAY, ms(e) + DAY)
    for c, x in w.items():
        a, b = px.get(c, {}).get(s), last_px(px.get(c, {}), e)
        r = (b / a - 1) if a and b else 0.0
        price += x * r
        lg += x * r if x > 0 else 0.0
        sh += x * r if x < 0 else 0.0
        fnd -= x * fsum(fund, c, lo, hi, calendar)
    return price, fnd, lg, sh


def turnover(w, wold):
    return sum(abs(w.get(c, 0.0) - wold.get(c, 0.0)) for c in set(w) | set(wold))


def run(px, fund, pool, sundays, last, calendar=False, old=None):
    """對每個週日換倉並結算已結束的週。old = 之前已定案的週（不重選幣）。回傳週清單。"""
    weeks, wold = [], {}
    old = {w['start']: w for w in (old or [])}
    for s in sundays:
        w = old.get(s)
        if w is None:
            p = pick(score(px, fund, pool, s))
            if p is None:
                continue
            w = dict(start=s, end=plus(s, 7), long=p[0], short=p[1], live=s >= LIVE, done=False)
        wt = weights(w)
        if not w['done']:
            e = min(w['end'], last)
            price, fnd, lg, sh = pnl(px, fund, wt, s, e, calendar)
            turn = turnover(wt, wold)
            w.update(price=round(price, 6), fund=round(fnd, 6), cost=round(-FEE * turn, 6), turn=round(turn, 4),
                     longret=round(lg, 6), shortret=round(sh, 6), to=e, done=w['end'] <= last)
            w['net'] = round(w['price'] + w['fund'] + w['cost'], 6)
        weeks.append(w)
        wold = wt
    return weeks


def load():
    try:
        return json.load(open(OUT, encoding='utf-8'))
    except (OSError, ValueError):
        return dict(weeks=[], last=None)


def save(st):
    os.makedirs(STATE, exist_ok=True)
    with open(OUT + '.tmp', 'w', encoding='utf-8') as fh:
        json.dump(st, fh, ensure_ascii=False)
    os.replace(OUT + '.tmp', OUT)
    cols = ['start', 'end', 'to', 'done', 'live', 'net', 'price', 'fund', 'cost', 'turn', 'longret', 'shortret', 'long', 'short']
    with open(CSV + '.tmp', 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        for r in st['weeks']:
            w.writerow({k: ' '.join(c[:-4] for c in r[k]) if k in ('long', 'short') else r.get(k) for k in cols})
    os.replace(CSV + '.tmp', CSV)


def update(now_ms=None):
    """補資料、處理到最後一個已收盤的 UTC 日。回傳 (狀態, 這次新換倉的週日清單)。"""
    now_ms = now_ms or int(time.time() * 1000)
    last = dstr(now_ms // DAY * DAY - DAY)
    st = load()
    live = {s['symbol'] for s in get(FAPI + '/fapi/v1/exchangeInfo').json()['symbols'] if s['status'] == 'TRADING'}
    pool = [s for s in POOL if s in live]
    held = {c for w in st['weeks'] if not w['done'] for c in w['long'] + w['short']}
    px, fund = fetch(sorted(set(pool) | held), plus(FIRST, -8))
    sundays = [d.strftime('%Y-%m-%d') for d in pd.date_range(FIRST, last, freq='7D')]
    known = {w['start'] for w in st['weeks']}
    st['weeks'] = run(px, fund, pool, sundays, last, old=st['weeks'])
    st['last'], st['pool'] = last, len(pool)
    save(st)
    return st, [w['start'] for w in st['weeks'] if w['start'] not in known]


def lines(n):
    return MU * n - 1.645 * SD * math.sqrt(n), 1.645 * SD * math.sqrt(n)


def stats(st):
    done = [w for w in st['weeks'] if w['done']]
    cur = next((w for w in st['weeks'] if not w['done']), None)
    eq = peak = 1.0
    dd = 0.0
    for w in done:
        eq *= 1 + w['net']
        peak = max(peak, eq)
        dd = max(dd, 1 - eq / peak)
    return dict(n=len(done), total=sum(w['net'] for w in done), price=sum(w['price'] for w in done), fund=sum(w['fund'] for w in done),
                cost=sum(w['cost'] for w in done), wins=sum(w['net'] > 0 for w in done), worst=min((w['net'] for w in done), default=None),
                dd=dd, cur=cur, last=done[-1] if done else None)


def names(cs):
    return '、'.join(c[:-4] for c in cs)


def text(st):
    if not st or not st.get('last'):
        return '備案 B 還沒有資料。'
    s = stats(st)
    L = ['備案 B：資金費率套息，每週換倉（紀錄用，不下單）', f"資料到 UTC {st['last']} 收盤，幣池 {st['pool']} 個幣，{FIRST} 起"]
    if s['n']:
        lo, hi = lines(s['n'])
        pos = '跌破停損線' if s['total'] < lo else '超過確認線' if s['total'] > hi else '兩線之間'
        L.append(f"已結束 {s['n']} 週、賺 {s['wins']} 週，累計 {s['total'] * 100:+.2f}%"
                 f"（價差 {s['price'] * 100:+.2f}、資金費 {s['fund'] * 100:+.2f}、成本 {s['cost'] * 100:+.2f}）")
        L.append(f"最差一週 {s['worst'] * 100:+.2f}%，最大回撤 {s['dd'] * 100:.1f}%；回測水準每週 {MU * 100:+.2f}%")
        L.append(f"判定線（第 {s['n']} 週）：停損 {lo * 100:+.1f}%／確認 {hi * 100:+.1f}% → {pos}")
        L.append('各週淨報酬%：' + ' '.join(f"{w['net'] * 100:+.1f}" for w in st['weeks'] if w['done'])[-400:])
    else:
        L.append('還沒有結束的週。')
    nxt = next((c for c in CHECK if c > s['n']), None)
    if nxt:
        L.append(f"下次正式判定：{plus(FIRST, nxt * 7)} 收盤（第 {nxt} 週結束）；其他時候只看位置。")
    c = s['cur']
    if c:
        L.append(f"這週（{c['start'][5:]} 收盤進、{c['end'][5:]} 收盤出），到 {c['to'][5:]} 暫計 {c['net'] * 100:+.2f}%"
                 f"（價差 {c['price'] * 100:+.2f}、資金費 {c['fund'] * 100:+.2f}、成本 {c['cost'] * 100:+.2f}）")
        L.append(f"做多 {len(c['long'])} 個（費率最低）：{names(c['long'])}")
        L.append(f"做空 {len(c['short'])} 個（費率最高）：{names(c['short'])}")
    return '\n'.join(L)


def weekly_msg(st, start):
    cur = next((w for w in st['weeks'] if w['start'] == start), None)
    if cur is None:
        return None
    s = stats(st)
    L = [f"🔁 備案 B 資金費率套息：每週換倉（UTC {start} 收盤；紀錄用，不下單）"]
    if s['last']:
        w = s['last']
        L.append(f"上週 {w['net'] * 100:+.2f}%（價差 {w['price'] * 100:+.2f}、資金費 {w['fund'] * 100:+.2f}、成本 {w['cost'] * 100:+.2f}）")
        lo, hi = lines(s['n'])
        pos = '跌破停損線' if s['total'] < lo else '超過確認線' if s['total'] > hi else '兩線之間'
        L.append(f"累計 {s['n']} 週 {s['total'] * 100:+.2f}%；判定線 停損 {lo * 100:+.1f}%／確認 {hi * 100:+.1f}% → {pos}")
    L.append(f"這週做多 {len(cur['long'])} 個：{names(cur['long'])}")
    L.append(f"這週做空 {len(cur['short'])} 個：{names(cur['short'])}")
    L.append(f"換手 {cur['turn'] * 100:.0f}%。傳 /carry 看全部。")
    return '\n'.join(L)


def main():
    st, new = update()
    print(f"data to {st['last']}, pool {st['pool']}, weeks {len(st['weeks'])}, new {new}")
    msg = weekly_msg(st, new[-1]) if new and new[-1] == st['last'] else None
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
