"""
開單前評估：自己隨時想開單時，先看「像現在這樣進場，歷史上結果如何」。唯讀、不下單、不是投資建議。

Telegram：  想多 BTC   想空 ETH   （也可以 /check 多 btc）
回覆四段：
  1. 現在的情境：趨勢（雙順／混合／雙逆）、1 小時 RSI（追／中性／接刀）、在 24 小時區間的位置。
  2. 歷史結果：同樣情境下每小時進場一次的平均 R、勝率、5 段時期裡幾段為正（advisor_stats.json，
     由 scripts/active_checks_20261223/q1.py 產生；BTC、ETH 2013～2026，扣手續費、滑價、資金費）。
  3. 如果還是要做：停損、停利、倉位大小怎麼算（和「多 BTC 45600」同一個框架）。
  4. 冷靜檢查：過去 24 小時問了幾次、自己記了幾筆單、其中幾筆已經碰到停損。

判讀規則（寫死）：順風 = 平均 R > 0、以日分群 t > 2、5 段時期至少 4 段為正；
                 逆風 = 平均 R < 0、t < −2、至多 1 段為正；其餘 = 沒有優勢。
自己記的單（「多 BTC 45600」）寫進 state/own_trades.json，只用來做冷靜檢查，不影響任何策略紀錄。
"""
import json, os, time

import numpy as np
import pandas as pd
import requests

import signal_monitor as sig
import signal_rules as R

HERE = os.path.dirname(os.path.abspath(__file__))
STATS = os.path.join(HERE, 'advisor_stats.json')
STATS_ALT = os.path.join(HERE, 'advisor_stats_alt.json')      # 96 個山寨幣 2020～2026（q2.py）
FAPI = 'https://fapi.binance.com/fapi/v1/klines'
PUMP = 0.30                    # 三天漲跌超過 30% = 暴漲／暴跌
LOG = os.path.join(sig.STATE, 'own_trades.json')
DAY = 86400
PERIODS = ('2013-16', '2017-19', '2020-22', '2023-24', '2025-26')


def classify(m, d, price=None):
    """m = signal state 裡一個幣的資料。回傳 (趨勢, RSI, 位置)；資料不夠回傳 None。"""
    price = price or m['price']
    if m.get('trend30') is None or m.get('trend3') is None or not m['hi1'] > m['lo1']:
        return None
    a, b = d * m['trend30'] > 0, d * m['trend3'] > 0
    al = '雙順' if a and b else '混合' if a or b else '雙逆'
    rz = d * (m['rsi'] - 50)
    rsi = '追' if rz > 20 else '接刀' if rz < -20 else '中性'
    pos = min(1.0, max(0.0, (price - m['lo1']) / (m['hi1'] - m['lo1'])))
    p = pos if d > 0 else 1 - pos
    loc = '貼近突破' if p > .8 else '區間另一頭' if p < .2 else '區間中段'
    return al, rsi, loc


def verdict(c):
    n = c.get('np', 5)             # 分幾段時期：BTC/ETH 5 段、山寨 3 段（山寨要全部同號）
    if c['F5'] > 0 and c['t'] > 2 and c['pos'] >= (4 if n == 5 else n):
        return '順風', '🟢'
    if c['F5'] < 0 and c['t'] < -2 and c['pos'] <= (1 if n == 5 else 0):
        return '逆風', '🔴'
    return '沒有優勢', '⚪'


RSI_TXT = {'追': '已經往這個方向過熱（追）', '接刀': '在反方向極端（接刀）', '中性': '中性'}
LOC_TXT = {'貼近突破': '貼近 24 小時{e}（快突破）', '區間中段': '24 小時區間中段', '區間另一頭': '在 24 小時區間的另一頭（離{e}很遠）'}


def alt_state(coin):
    """其他幣：抓幣安永續 15 分 K（約 31 天），算和 BTC/ETH 相同的欄位。查不到回傳 (None, None)。"""
    for sym in (coin + 'USDT', '1000' + coin + 'USDT'):
        try:
            r = requests.get(FAPI, params=dict(symbol=sym, interval='15m', limit=1500), timeout=15)
            if r.status_code == 400:
                continue
            r.raise_for_status()
            b = r.json()
            a = requests.get(FAPI, params=dict(symbol=sym, interval='15m', limit=1500, endTime=int(b[0][0]) - 1), timeout=15)
            a.raise_for_status()
            k = np.array([[float(x) for x in row[:5]] for row in a.json() + b[:-1]])      # 最後一根還沒收，不用
        except Exception:
            return None, None
        t, H, L, C = k[:, 0], k[:, 2], k[:, 3], k[:, 4]
        n = len(C)
        if n < 700:
            return sym[:-4], None
        lc = pd.Series(np.log(C))
        hc = pd.Series(C[(t // sig.STEP) % 4 == 3])                                       # 每小時最後一根 15 分 K 的收盤
        dl = hc.diff()
        up = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); dn = (-dl.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        m = dict(price=float(C[-1]), sigd=float(lc.diff().rolling(672, min_periods=400).std().iloc[-1] * 96 ** .5),
                 hi1=float(H[-96:].max()), lo1=float(L[-96:].min()), rsi=float((100 - 100 / (1 + up / dn)).iloc[-1]),
                 trend30=sig.trend30(C, n - 1), trend3=sig.trend3(C, n - 1), r3=float(C[-1] / C[-289] - 1), cur=None, days=n / 96)
        return sym[:-4], m
    return None, None


def load_log():
    try:
        return json.load(open(LOG, encoding='utf-8'))
    except (OSError, ValueError):
        return dict(checks=[], trades=[])


def save_log(g):
    os.makedirs(sig.STATE, exist_ok=True)
    with open(LOG + '.tmp', 'w', encoding='utf-8') as fh:
        json.dump(g, fh, ensure_ascii=False)
    os.replace(LOG + '.tmp', LOG)


def record_trade(coin, d, entry, s, now=None):
    """「多 BTC 45600」時記一筆；只記 BTC、ETH（有 K 線可以回看有沒有碰停損）。"""
    coin = coin.upper().replace('USDT', '')
    if not s or coin not in s['coins']:
        return
    m = s['coins'][coin]
    g = load_log()
    g['trades'].append(dict(ts=int(now or time.time()), coin=coin, d=d, entry=entry, dist=R.BIG['PC']['slm'] * m['sigd'] * entry))
    g['trades'] = g['trades'][-200:]
    save_log(g)


def stopped(tr, bars=None):
    """這筆自己記的單，進場後有沒有碰到原始停損（用 15 分 K 的高低點）。"""
    try:
        D, T, _ = bars or sig.load_bars()
        j = sig.COINS.index(tr['coin'])
        i0 = max(0, int((tr['ts'] * 1000 - sig.W0) // sig.STEP) + 1)
        if i0 >= T:
            return False
        sl = tr['entry'] - tr['d'] * tr['dist']
        return bool(np.nanmin(D['L'][i0:T, j]) <= sl) if tr['d'] > 0 else bool(np.nanmax(D['H'][i0:T, j]) >= sl)
    except Exception:
        return False


def calm(g, now, bars=None):
    """冷靜檢查的文字。"""
    ch = [c for c in g['checks'] if now - c['ts'] < DAY]
    tr = [t for t in g['trades'] if now - t['ts'] < DAY]
    hit = sum(stopped(t, bars) for t in tr)
    L = [f"過去 24 小時：問了 {len(ch)} 次（含這次）、記了 {len(tr)} 筆單" + (f"、其中 {hit} 筆已碰到停損" if tr else '')]
    if hit >= 2:
        L.append('⚠ 今天已經停損 2 筆以上。連虧之後最容易為了扳回而亂做，建議今天先停。')
    elif hit == 1:
        L.append('⚠ 今天已經停損 1 筆。確認這筆不是為了扳回上一筆。')
    if len(ch) >= 4:
        L.append('⚠ 一天內問了 4 次以上：一直想進場通常是手癢，不是機會變多。')
    return L


def text(coin, d, s, live=None, now=None, bars=None, log=True, alt=None):
    coin = coin.upper().replace('USDT', '')
    now = int(now or time.time())
    word = sig.DIR[d]
    big = bool(s) and coin in s['coins']
    if big:
        m = s['coins'][coin]
    else:
        if coin in sig.COINS:
            return '訊號還沒算好，一分鐘後再試。'
        coin2, m = alt if alt is not None else alt_state(coin)
        if coin2 is None:
            return f'查不到 {coin} 的幣安永續合約。'
        coin = coin2
        if m is None or m['trend30'] is None:
            return f"想{word} {coin}：上市不到 30 天，沒有足夠的 K 線判斷情境，也沒有可比的歷史。這種幣波動極大，數據幫不上忙。"
    price = (live or {}).get(coin) or m['price']
    k = classify(m, d, price)
    g = load_log()
    if log:
        g['checks'].append(dict(ts=now, coin=coin, d=d))
        g['checks'] = g['checks'][-500:]
        save_log(g)
    L = [f"🧭 想{word} {coin}（現價 {sig.fmt(price)}）"]
    if k is None:
        return '\n'.join(L + ['資料還不夠判斷情境，一分鐘後再試。'])
    al, rsi, loc = k
    e = '高點' if d > 0 else '低點'
    L += ['', '【現在的情境】',
          f"・趨勢：{al}（30 天 {m['trend30'] * 100:+.1f}%、3 天 {m['trend3'] * 100:+.1f}%）",
          f"・1 小時 RSI {m['rsi']:.0f}：{RSI_TXT[rsi]}",
          f"・位置：{LOC_TXT[loc].format(e=e)}（24 小時 {sig.fmt(m['lo1'])}～{sig.fmt(m['hi1'])}）"]
    try:
        tab = json.load(open(STATS if big else STATS_ALT, encoding='utf-8'))
    except (OSError, ValueError):
        tab = {}
    c, allc = tab.get(f'{al}/{rsi}/{loc}'), tab.get('全部')
    L += ['', '【歷史上像這樣進場】' if big else '【歷史上像這樣進場】（96 個山寨幣 2020～2026 合併，不是這個幣自己的紀錄）']
    pu = None if big else '暴漲' if m['r3'] > PUMP else '暴跌' if m['r3'] < -PUMP else None
    if pu:
        L.insert(-2, f"・三天{'漲' if m['r3'] > 0 else '跌'}了 {abs(m['r3']) * 100:.0f}%：{pu}")
    if c:
        v, icon = verdict(c)
        side = c['long'] if d > 0 else c['short']
        L += [f"{icon} {v}：平均每筆 {c['F5']:+.2f}R、賺錢的比例 {c['win']:.0%}（{c['n']:,} 次、{c['days']:,} 天）",
              f"・{c.get('np', 5)} 段時期裡 {c['pos']} 段為正；2025 年起 {c['r25']:+.2f}R；只看{word} {side:+.2f}R",
              f"・換出場方式：停利 10R 不移停損 {c['F10']:+.2f}R；停利 2R、最長一天 {c['F2']:+.2f}R（賺錢比例 {c['win2']:.0%}）"]
        L.append(f"・照這個比例，連續 5 筆都虧的機率約 {(1 - c['win']) ** 5:.0%}，要先能接受")
        if allc:
            L.append(f"・對照：不看情境、任何時間進場平均 {allc['F5']:+.2f}R")
        ko = classify(m, -d, price)
        oc = tab.get('/'.join(ko)) if ko else None
        if oc:
            L.append(f"・同一時間反過來{sig.DIR[-d]}：{verdict(oc)[1]} {verdict(oc)[0]}，平均 {oc['F5']:+.2f}R")
        if v == '逆風':
            L.append('→ 這種情境歷史上是穩定虧的，數據不支持現在進場。')
        elif v == '沒有優勢':
            L.append('→ 和丟硬幣差不多，扣掉成本後賺不到；進場的理由要來自別的地方。')
        else:
            L.append('→ 這種情境歷史上有優勢，但每筆結果差異很大，照下面的停損和倉位做才有意義。')
    else:
        L.append('這種情境歷史上太少見，沒有可用的統計。')
    pc = tab.get(f"pump/{pu}/{'多' if d > 0 else '空'}") if pu else None
    if pc:
        oc2 = tab.get(f"pump/{pu}/{'空' if d > 0 else '多'}")
        L.append(f"{verdict(pc)[1]} 只看「三天{pu}後{word}」：平均 {pc['F5']:+.2f}R、賺錢比例 {pc['win']:.0%}（{pc['n']:,} 次、{pc['days']:,} 天），"
                 f"3 段時期 {pc['pos']} 段為正" + (f"；反過來做 {oc2['F5']:+.2f}R" if oc2 else ''))
        L.append(f"⚠ {pu}中的幣一天的波動常是平常的好幾倍，下面的停損距離已經照最近 7 天的波動放大，倉位要跟著縮小。")
    if not big:
        L.append('（山寨幣的統計沒有通過任何事先登記的檢定，突破訊號在山寨上也沒有優勢；這張表主要用來看「哪些情境明顯不該做」。）')
    p = m.get('cur')
    if p and p['d'] == d:
        L.append('✅ 目前有同方向的突破訊號（見 /now）。')
    elif big:
        L.append('（目前沒有這個方向的突破訊號；正式訊號出現時會主動通知。）')
    dist = R.BIG['PC']['slm'] * m['sigd'] * price
    b = R.BIG['PC']
    L += ['', '【如果還是要做】',
          f"・停損 {sig.fmt(price - d * dist)}（{sig.pct(price - d * dist, price)}，= 1R）；停利 {sig.fmt(price + d * b['tp'] * dist)}（{b['tp']:g}R）",
          f"・獲利超過 1R 後，停損跟在最佳 15 分收盤價後 {sig.fmt(b['trail'] * dist)}，只往有利方向移；最長抱 {b['hold'] / 4:.0f} 小時",
          f"・倉位：先決定這筆最多虧多少錢，名目部位 = 那個金額 ÷ {dist / price * 100:.2f}%（例：最多虧 100，部位約 {100 / (dist / price):,.0f}）",
          f"・進場後傳「{'多' if d > 0 else '空'} {coin} 成交價」，會記下這筆並給確切的停損停利價" if big else
          '・進場後照上面的停損、停利距離（用成交價重算）掛好；先掛停損再做別的事',
          '', '【冷靜檢查】'] + calm(g, now, bars)
    return '\n'.join(L)
