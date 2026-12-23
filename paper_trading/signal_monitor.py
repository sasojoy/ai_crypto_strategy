"""
進場訊號的判斷與文字（唯讀，不下單）。常駐程式 signal_live.py 在每根 15 分 K 收盤時呼叫。

  * BTC、ETH：signal_rules.run_big 從頭重放到最新收盤，跟 signal_backtest.py 同一份程式。
    通知：新訊號（方向、限價、停損、停利、期限）→ 成交／沒成交取消 → 停損移動（每 0.5R 才通知）→ 出場。
  * 50 幣爆量順勢 S1：只在 BTC 費率 30 日年化 > 10% 時才會有訊號，每小時檢查一次；停損停利固定，不用管理。

第一次執行只記下現況、不補發舊訊號。收盤後超過 5 分鐘才算出來（電腦關機、斷線）的進場訊號不發，也不發它的後續。
手動：..\\venv\\Scripts\\python.exe -X utf8 signal_monitor.py   # 印出目前判斷，不發通知、不改狀態
"""
import json, os, time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

import signal_rules as R

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, 'state')
BARS = os.path.join(STATE, 'survival_bars.npz')
W0 = 1735689600000            # 2025-01-01 UTC
STEP = R.STEP_MS
COINS = ('BTC', 'ETH')
LATE_MS = 5 * 60 * 1000        # 收盤後超過 5 分鐘就不追：2025 年起的優勢到這裡幾乎沒了（signal_delay.py）
TREND_BARS = 2880              # 30 天；只標示、不影響訊號
TREND3_BARS = 288              # 3 天
DIR = {1: '做多', -1: '做空'}
WHY = {'SL': '碰到停損', 'TP': '到停利', 'TIME': '到期出場'}


def tw(ms):
    return (datetime.fromtimestamp(ms / 1000, tz=timezone.utc) + timedelta(hours=8)).strftime('%m/%d %H:%M')


def close_ms(i):
    return W0 + (int(i) + 1) * STEP


def fmt(x):
    return f'{x:,.0f}' if x >= 10000 else f'{x:,.2f}' if x >= 100 else f'{x:.5g}'


def stats():
    return json.load(open(os.path.join(HERE, 'signal_stats.json'), encoding='utf-8'))


def load_bars():
    from survival_monitor import SYMS
    with np.load(BARS) as z:                          # 讀完就關，不擋 survival_monitor 換檔
        D = {k: z[k] for k in 'OHLCVF'}
        last = z['kl_last'].astype(np.int64)
    T = min(D['C'].shape[0], int((last[:2].min() - W0) // STEP) + 1)   # BTC、ETH 都有的最後一根
    return {k: v[:T] for k, v in D.items()}, T, SYMS


# ------------------------------------------------------------------------------------------ 計算
def trend30(C, t):
    """第 t 根收盤比 30 天前漲跌多少；資料不夠回傳 None。"""
    r = C[t] / C[t - TREND_BARS] - 1 if t >= TREND_BARS else np.nan
    return float(r) if np.isfinite(r) else None


def trend3(C, t):
    """第 t 根之前 3 天（288 根收盤）回歸線的漲跌幅；資料不夠回傳 None。"""
    if t < TREND3_BARS:
        return None
    y = np.asarray(C[t - TREND3_BARS:t], dtype=float)
    if not np.isfinite(y).all():
        return None
    x = np.arange(TREND3_BARS) - (TREND3_BARS - 1) / 2
    return float((x * y).sum() / (x * x).sum() * TREND3_BARS / y.mean())


def plan(p, C):
    """一筆 BTC/ETH 訊號 → 可以直接照做的數字。C = 該幣的 15m 收盤價。"""
    b, d = R.BIG[p['rule']], p['d']
    return dict(key=f"{p['coin']}-{close_ms(p['t'])}", coin=p['coin'], rule=p['rule'], rname=b['name'], d=d, status=p['status'],
                trend30=trend30(C, p['t']), trend3=trend3(C, p['t']), signal_ms=close_ms(p['t']), expiry_ms=close_ms(p['expiry']), entry=p['lim'], sl=p['sl'], sl0=p['sl0'],
                tp=p['tp'], tp_r=b['tp'], dist=p['dist'], trail=b['trail'],
                fill_ms=close_ms(p['fill']) if 'fill' in p else None,
                time_ms=close_ms(p['fill'] + b['hold'] - 1) if 'fill' in p else None, hold_h=b['hold'] / 4,
                end_ms=close_ms(p['end']) if 'end' in p else None, why=p.get('why'), exit=p.get('exit'), R=p.get('R'))


def with_extra(D, extra):
    """BTC、ETH 兩欄接上還沒寫進檔案的 K 線。資金費率先當 0，等 survival_monitor 寫入後重算（不影響這兩個幣的進場判斷）。"""
    n = len(extra[COINS[0]])
    out = {k: D[k][:, :2] for k in 'OHLCVF'}
    if n:
        a = np.array([extra[c] for c in COINS], dtype=np.float64)      # 幣 × 根 × 欄
        for i, k in enumerate('OHLCV'):
            out[k] = np.vstack([out[k], a[:, :, i + 1].T.astype(np.float32)])
        out['F'] = np.vstack([out['F'], np.zeros((n, 2), np.float32)])
    return out, n


def compute(D=None, T=None, SYMS=None, extra=None):
    """extra: {幣: [[開盤時間, O, H, L, C, 成交額], ...]}，接在檔案最後一根之後的 K 線。"""
    if D is None:
        D, T, SYMS = load_bars()
    A, T50 = D, T                                      # 50 幣爆量只看檔案裡的資料
    if extra:
        D, n = with_extra(D, extra); T += n
    S = R.big_signals(D)
    trades = R.run_big(D, S=S)
    g = float(R.ann30(D['F'][:, 0])[-1])
    coins = {}
    for j, c in enumerate(COINS):
        C, H, L, V = (D[k][:, j].astype(float) for k in 'CHLV')
        hc = pd.Series(C[3::4]); dl = hc.diff()
        up = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); dn = (-dl.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        n = len(hc) * 4
        hv = pd.Series(V[:n].reshape(-1, 4).sum(1))
        mine = [p for p in trades if p['coin'] == c]
        cur = mine[-1] if mine and mine[-1]['status'] in ('PENDING', 'OPEN') else None
        done = [p for p in mine if p['status'] == 'CLOSED'][-5:]
        coins[c] = dict(price=C[-1], sigd=float(S['sigd'][-1, j]), hi4=H[-16:].max(), lo4=L[-16:].min(), hi1=H[-96:].max(), lo1=L[-96:].min(),
                        rsi=float((100 - 100 / (1 + up / dn)).iloc[-1]), vr=float((hv / hv.shift(1).rolling(20).mean()).iloc[-1]),
                        conf=int(S['conf_rsivol'][-1, j]), trend30=trend30(C, len(C) - 1), trend3=trend3(C, len(C) - 1),
                        cur=plan(cur, C) if cur else None, recent=[plan(p, C) for p in done])
    s1 = []
    if g > R.GATE:
        cj = json.load(open(os.path.join(os.path.dirname(HERE), 'scripts', 'forward_frozen_cutoffs.json')))
        ev = R.s1_events(A, np.array([cj.get(s.replace('USDT', ''), np.nan) for s in SYMS]))
        for i, j, d, a, vr in ev:
            if i == T50 // 4 - 1:
                px = float(A['C'][i * 4 + 3, j])
                s1.append(dict(key=f'S1-{SYMS[j]}-{close_ms(i * 4 + 3)}', coin=SYMS[j].replace('USDT', ''), d=d, entry=px,
                               sl=px - d * 2 * a, tp=px + d * 4 * a, vr=vr, signal_ms=close_ms(i * 4 + 3)))
    px = {c: D['C'][:, j].astype(float) for j, c in enumerate(COINS)}
    tail = [plan(p, px[p['coin']]) for p in trades if p['t'] > T - 1200]      # 夠涵蓋最長持倉 960 根
    return dict(last_ms=close_ms(T - 1), ann30=g, coins=coins, s1=s1, tail=tail)


# ------------------------------------------------------------------------------------------ 文字
def pct(a, b):
    return f'{(a / b - 1) * 100:+.2f}%'


def record_line(st=None):
    st = st or stats()
    q = json.load(open(os.path.join(HERE, 'signal_delay.json'), encoding='utf-8'))['lim +2m']
    a, r = q['all'], q['recent']
    return (f"過去成績（回測，收盤後 2 分鐘掛單，偏樂觀）：勝率 {a['win']:.0%}，平均每筆 {a['mean']:+.2f}R；2025 起只有 {r['mean']:+.2f}R。"
            f"曾連虧 {st['streak']} 筆。")


def trend_line(p):
    """順或逆 30 天趨勢。回測（收盤後 2 分鐘掛單）：順勢全期 +0.36R、2025 起 +0.28R；逆勢 -0.17R、-0.41R。"""
    r, s = p.get('trend30'), p.get('trend3')
    if r is None or s is None:
        return '趨勢：資料不夠，無法判斷'
    a, b = r * p['d'] >= 0, s * p['d'] >= 0       # 兩個都順 +0.47R（2025 起 +0.45R）；都逆 -0.33R（-0.57R）；一順一逆約 0（-0.3R）
    num = f"30 天 {r:+.1%}、3 天 {s:+.1%}"
    if a and b:
        return f"✔ 順 30 天也順 3 天趨勢（{num}）：回測中優勢集中在這類單"
    if not a and not b:
        return f"⚠ 逆 30 天也逆 3 天趨勢（{num}）：回測中這類單平均是虧的，可以考慮跳過（還沒用新資料證實）"
    return f"△ {'順 30 天、逆 3 天' if a else '逆 30 天、順 3 天'}趨勢（{num}）：回測中這類單沒有優勢（還沒用新資料證實）"


def order_lines(p):
    d = p['d']
    L = [f"進場：掛限價 {fmt(p['entry'])}（台北 {tw(p['expiry_ms'])[6:]} 前沒成交就取消，不要追）",
         f"最晚 {tw(p['signal_ms'] + LATE_MS)[6:]} 前掛好，超過就跳過這筆",
         f"停損：{fmt(p['sl'])}（{pct(p['sl'], p['entry'])}，這段距離 = 1R）",
         f"停利：{fmt(p['tp'])}（{pct(p['tp'], p['entry'])}，{p['tp_r']:g}R）",
         f"移動停損：獲利超過 1R 後，停損跟在最佳收盤價{'下' if d > 0 else '上'}方 {p['trail']}R，要移的時候我會通知",
         f"最長抱 {p['hold_h']:.0f} 小時"]
    return L


def msg_new(p):
    return '\n'.join([f"🔔【進場訊號】{p['coin']} {DIR[p['d']]}", f"原因：{p['rname']}，且 4 小時內有 RSI 極端＋爆量確認", trend_line(p), '', *order_lines(p), '',
                      '數量 = 這筆願意虧的金額 ÷ 停損距離。', record_line()])


def msg_early(p, close):
    return '\n'.join([f"👀【準備】{p['coin']} 可能{DIR[p['d']]}，{tw(close)[6:]} 收盤才確定", trend_line(p), '先打開交易所，還不要下單。暫定數字：',
                      f"進場 {fmt(p['entry'])}｜停損 {fmt(p['sl'])}｜停利 {fmt(p['tp'])}",
                      '收盤後會馬上通知成立或取消（過去約 84% 會成立）。'])


def need_text(c, m):
    """還缺什麼才會出訊號。"""
    out = []
    for d, hi4, hi1 in ((1, m['hi4'], m['hi1']), (-1, m['lo4'], m['lo1'])):
        ok = m['conf'] == d
        side = '漲破' if d > 0 else '跌破'
        out.append(f"・{DIR[d]}：15 分 K 收盤{side} {fmt(hi1)}（24 小時{'高' if d > 0 else '低'}點，{pct(hi1, m['price'])}）"
                   + (f"或 {fmt(hi4)}（4 小時，{pct(hi4, m['price'])}）" if hi4 != hi1 else '')
                   + ('，爆量確認已經有了' if ok else f"，並且要有 1 小時 RSI {'>70' if d > 0 else '<30'}＋量 >2 倍"))
    return out


def now_text(s, live=None):
    lag = (time.time() * 1000 - s['last_ms']) / 60000
    L = [f"現在能不能進場？（判斷到台北 {tw(s['last_ms'])} 收盤）"]
    if lag > 45:
        L.append(f'⚠ 資料落後 {lag:.0f} 分鐘，下面的判斷先不要用。')
    for c, m in s['coins'].items():
        px = (live or {}).get(c, m['price']); p = m['cur']
        L.append('')
        if p and p['status'] == 'PENDING':
            if time.time() * 1000 > p['signal_ms'] + LATE_MS:
                L.append(f"🟠 {c} {fmt(px)}：{tw(p['signal_ms'])[6:]} 出過{DIR[p['d']]}訊號，已超過 5 分鐘，還沒掛單的就跳過。已掛的 {fmt(p['entry'])} 留到 {tw(p['expiry_ms'])[6:]}")
            else:
                L += [f"🟢 {c} {fmt(px)}：可以{DIR[p['d']]}（{p['rname']}）", trend_line(p), *order_lines(p)]
        elif p:
            r = p['d'] * (px - p['entry']) / p['dist']
            L += [f"🟡 {c} {fmt(px)}：訊號{DIR[p['d']]}進行中，目前 {r:+.1f}R。沒跟到的不要現在追",
                  f"進場 {fmt(p['entry'])}（{tw(p['fill_ms'])}）｜停損現在在 {fmt(p['sl'])}｜停利 {fmt(p['tp'])}｜最晚 {tw(p['time_ms'])} 出場", trend_line(p)]
        else:
            L += [f"⚪ {c} {fmt(px)}：不進場，等訊號（1 小時 RSI {m['rsi']:.0f}，量 {m['vr']:.1f} 倍）",
                  *([f"30 天 {m['trend30']:+.1%}（順勢是{DIR[1 if m['trend30'] > 0 else -1]}）、3 天 {m['trend3']:+.1%}（順勢是{DIR[1 if m['trend3'] > 0 else -1]}）"]
                    if m.get('trend30') and m.get('trend3') else []), *need_text(c, m)]
    L.append('')
    if s['ann30'] > R.GATE:
        L.append(f"其他幣：BTC 費率年化 {s['ann30']:.1%} > 10%，爆量訊號啟用中"
                 + ('：' + '、'.join(f"{x['coin']} {DIR[x['d']]}" for x in s['s1']) if s['s1'] else '，這小時沒有訊號'))
    else:
        L.append(f"其他幣：不做。BTC 費率年化 {s['ann30']:.1%}，要 >10% 爆量訊號才有優勢，到時會自動啟用")
    L.append(record_line())
    return '\n'.join(L)


def frame_text(coin, d, entry, s=None):
    """使用者自己開的單：給停損停利。BTC/ETH 用突破規則的框架，其他幣用研究的 2×／4× ATR。"""
    coin = coin.upper().replace('USDT', '')
    head = f"{coin} {DIR[d]}，進場 {fmt(entry)}"
    if s and coin in s['coins']:
        b = R.BIG['PC']; m = s['coins'][coin]
        if abs(entry / m['price'] - 1) > 0.2:
            return f"{head}：跟現價 {fmt(m['price'])} 差超過 20%，請確認價格。"
        dist = b['slm'] * m['sigd'] * entry
        L = [head, f"停損：{fmt(entry - d * dist)}（{pct(entry - d * dist, entry)}，= 1R）", f"停利：{fmt(entry + d * b['tp'] * dist)}（{pct(entry + d * b['tp'] * dist, entry)}，{b['tp']:g}R）",
             f"獲利超過 1R 後：停損 = 進場後最佳 15 分收盤價 {'−' if d > 0 else '+'} {fmt(b['trail'] * dist)}，只往有利方向移", f"最長抱 {b['hold'] / 4:.0f} 小時"]
        p = m['cur']
        if not p or p['d'] != d:
            L.append('⚠ 目前沒有這個方向的訊號，這筆沒有回測優勢，上面只是控制風險的擺法。')
        return '\n'.join(L)
    try:
        r = requests.get('https://fapi.binance.com/fapi/v1/klines', params=dict(symbol=coin + 'USDT', interval='1h', limit=60), timeout=15)
        if r.status_code == 400:
            r = requests.get('https://fapi.binance.com/fapi/v1/klines', params=dict(symbol='1000' + coin + 'USDT', interval='1h', limit=60), timeout=15); coin = '1000' + coin; head = f"{coin} {DIR[d]}，進場 {fmt(entry)}"
        r.raise_for_status()
        k = np.array([[float(x) for x in row[1:5]] for row in r.json()[:-1]])
    except Exception:
        return f'查不到 {coin} 的幣安永續合約。'
    a = float(R.atr14(k[:, 1:2], k[:, 2:3], k[:, 3:4])[-1, 0])
    if abs(entry / k[-1, 3] - 1) > 0.2:
        return f"{head}：跟現價 {fmt(k[-1, 3])} 差超過 20%，請確認價格。"
    return '\n'.join([head, f"停損：{fmt(entry - d * 2 * a)}（{pct(entry - d * 2 * a, entry)}，2×ATR = 1R）",
                      f"停利：{fmt(entry + d * 4 * a)}（{pct(entry + d * 4 * a, entry)}，4×ATR = 2R）", '抱到停損或停利，最長 7 天，中途不移停損。',
                      '⚠ 這個幣目前沒有經過驗證的進場訊號，上面只是控制風險的擺法。'])


def live_prices():
    out = {}
    for c in COINS:
        try:
            out[c] = float(requests.get('https://fapi.binance.com/fapi/v1/ticker/price', params=dict(symbol=c + 'USDT'), timeout=8).json()['price'])
        except Exception:
            pass
    return out


# ------------------------------------------------------------------------------------------ 通知
def diff(s, seen, now_ms=None):
    """比對上次狀態，回傳要發的訊息；seen 就地更新。seen[key] = 'mute' 或 {status, sl}。"""
    now_ms = now_ms or time.time() * 1000
    first, out = not seen.get('_init'), []
    seen['_init'] = True
    for p in s['tail']:
        k, old = p['key'], seen.get(p['key'])
        if old == 'mute':
            continue
        if old is None:
            live = p['status'] in ('PENDING', 'OPEN') and now_ms < p['signal_ms'] + LATE_MS
            if first or not live:
                seen[k] = 'mute'
                continue
            out.append(msg_new(p)); old = seen[k] = dict(status='PENDING', sl=p['sl0'])
        tag = f"{p['coin']} {DIR[p['d']]}（{tw(p['signal_ms'])} 的訊號）"
        if old['status'] == 'PENDING' and p['status'] == 'EXPIRED':
            out.append(f'✖ {tag}沒成交，請取消掛單，不要追價。'); seen[k] = 'mute'
            continue
        if old['status'] == 'PENDING' and p['status'] in ('OPEN', 'CLOSED'):
            out.append(f"✅ {tag}價格已到 {fmt(p['entry'])}，視為進場。停損 {fmt(p['sl0'])}、停利 {fmt(p['tp'])} 請掛好，最晚 {tw(p['time_ms'])} 出場。")
            old['status'] = 'OPEN'
        if p['status'] == 'OPEN' and abs(p['sl'] - old['sl']) >= 0.5 * p['dist']:
            lock = p['d'] * (p['sl'] - p['entry']) / p['dist']
            out.append(f"🔧 {tag}停損移到 {fmt(p['sl'])}（{'鎖住' if lock > 0 else '最多虧'} {abs(lock):.1f}R）。停利不變 {fmt(p['tp'])}。")
            old['sl'] = p['sl']
        if p['status'] == 'CLOSED':
            out.append(f"🏁 {tag}{WHY[p['why']]}，約 {fmt(p['exit'])}，結果 {p['R']:+.2f}R。還有部位就出場、掛單一併取消。"); seen[k] = 'mute'
    new1 = [x for x in s['s1'] if x['key'] not in seen]
    for x in new1:
        seen[x['key']] = 'mute'
    new1 = [x for x in new1 if now_ms - x['signal_ms'] < 3.6e6]
    if new1 and not first:
        new1.sort(key=lambda x: -x['vr']); q = stats()['s1']
        out.append('\n'.join([f"🔔【進場訊號：爆量順勢】BTC 費率年化 {s['ann30']:.1%}，共 {len(new1)} 個"] +
                             [f"・{x['coin']} {DIR[x['d']]} 現價附近 {fmt(x['entry'])}｜停損 {fmt(x['sl'])}｜停利 {fmt(x['tp'])}｜量 {x['vr']:.1f} 倍" for x in new1[:12]] +
                             ['停損停利掛好就不動，最長 7 天。這些單會一起漲跌，不要每個都重壓。',
                              f"過去成績（2020～2025）：勝率 {q['win']:.0%}，平均每筆 {q['mean']:+.2f}R；2026 沒有樣本。"]))
    keep = {p['key'] for p in s['tail']} | {x['key'] for x in s['s1']} | {'_init'}
    for k in [k for k in seen if k not in keep]:
        del seen[k]
    return out


if __name__ == '__main__':
    t = time.time(); s = compute()
    print(now_text(s, live_prices())); print(f'\n[{time.time() - t:.1f}s]')
    for p in s['tail'][-8:]:
        print(tw(p['signal_ms']), p['coin'], DIR[p['d']], p['rule'], p['status'], fmt(p['entry']), fmt(p['sl']), p['why'], p['R'] and round(p['R'], 2))
