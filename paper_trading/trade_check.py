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
自己記的單（「多 BTC 45600」，任何幣安永續）寫進 state/own_trades.json：planner 每分鐘照同一個框架（停利 5R、獲利後停損跟 2R、
最長 240 小時）重走一遍，停損移動 >= 0.25R、碰停損、到停利、到期時各通知一次；/pos 看現況，「平 BTC」標成自己平倉。
這些紀錄只用於提醒和冷靜檢查，不影響任何策略紀錄。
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


def wait_lines(tab, al, m, d):
    """不是順風時：這個方向要等到什麼條件，歷史上才是順風。"""
    good = [k.split('/') for k, c in tab.items() if k.count('/') == 2 and not k.startswith('pump') and verdict(c)[0] == '順風']
    if not good:
        return ['・山寨幣沒有任何一種情境歷史上是順風的，沒有「等到什麼條件就可以做」這回事。']
    mine = [g for g in good if g[0] == al]
    if not mine:
        bad = [n for n, x in (('30 天', m['trend30']), ('3 天', m['trend3'])) if d * x <= 0]
        return [f"・這個方向逆著{'、'.join(bad)}趨勢；歷史上順風的情境全部都是雙順，趨勢沒轉之前等不到。"]
    rng = m['hi1'] - m['lo1']
    lvl = m['lo1'] + 0.8 * rng if d > 0 else m['hi1'] - 0.8 * rng
    conds = []
    if any(g[1] == '追' for g in mine):
        conds.append(f"1 小時 RSI {'高於 70' if d > 0 else '低於 30'}")
    if any(g[2] == '貼近突破' and g[1] != '追' for g in mine):
        conds.append(f"價格{'漲到' if d > 0 else '跌到'} {sig.fmt(lvl)} {'以上' if d > 0 else '以下'}（貼近 24 小時{'高點' if d > 0 else '低點'}）")
    return ['・這個方向歷史上順風的條件：' + '，或 '.join(conds) + '。還沒到就是還沒到。'] if conds else []


def funding_line(coin, d, dist_pct, get=None):
    """最近 6 次資金費換算成每天，這個方向是付還是收、抱一天等於幾 R。抓不到回傳 None。"""
    try:
        rows = (get or (lambda sym: requests.get('https://fapi.binance.com/fapi/v1/fundingRate', params=dict(symbol=sym, limit=6), timeout=10).json()))(coin + 'USDT')
        ts = [int(r['fundingTime']) for r in rows]
        rate = float(np.mean([float(r['fundingRate']) for r in rows]))
        per_day = rate * 86400_000 / ((ts[-1] - ts[0]) / (len(ts) - 1))
    except Exception:
        return None
    cost = d * per_day                                  # 正 = 這個方向要付
    t = f"・資金費：最近每天約 {abs(per_day) * 100:.3f}%，{'做多付、做空收' if per_day > 0 else '做空付、做多收'}；這筆{'每天付' if cost > 0 else '每天收'}約 {abs(cost) / dist_pct:.2f}R"
    if cost / dist_pct > 0.15:
        t += '\n  ⚠ 資金費很貴：抱幾天就吃掉一大塊，只適合短抱。'
    return t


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


def own_text(coin, d, entry, s, now=None, alt=None):
    """「多 BTC 45600」：記下這筆、回停損停利。任何幣安永續；框架和開單前評估相同（1R = 0.5 × 日波動）。"""
    coin = coin.upper().replace('USDT', '')
    if s and coin in s['coins']:
        m = s['coins'][coin]
    else:
        coin2, m = alt if alt is not None else alt_state(coin)
        if coin2 is None:
            return f'查不到 {coin} 的幣安永續合約。'
        coin = coin2
        if m is None or not np.isfinite(m['sigd']):
            return f'{coin} 的 K 線太少，算不出波動；請自己先設好停損。'
    if abs(entry / m['price'] - 1) > 0.2:
        return f"{coin} {sig.DIR[d]}，進場 {sig.fmt(entry)}：跟現價 {sig.fmt(m['price'])} 差超過 20%，請確認價格。"
    b = R.BIG['PC']
    dist = b['slm'] * m['sigd'] * entry
    g = load_log()
    for t in g['trades']:
        if t.get('status') == 'OPEN' and t['coin'] == coin:
            t.update(status='REPLACED', end=int(now or time.time()))
    g['trades'].append(dict(ts=int(now or time.time()), coin=coin, d=d, entry=entry, dist=dist, status='OPEN', sl=entry - d * dist, told=entry - d * dist))
    g['trades'] = g['trades'][-200:]
    save_log(g)
    k = classify(m, d, entry)
    L = [f"📌 已記下：{coin} {sig.DIR[d]}，進場 {sig.fmt(entry)}",
         f"停損：{sig.fmt(entry - d * dist)}（{sig.pct(entry - d * dist, entry)}，= 1R）", f"停利：{sig.fmt(entry + d * b['tp'] * dist)}（{sig.pct(entry + d * b['tp'] * dist, entry)}，{b['tp']:g}R）",
         f"獲利超過 1R 後：停損 = 進場後最佳 15 分收盤價 {'−' if d > 0 else '+'} {sig.fmt(b['trail'] * dist)}，只往有利方向移", f"最長抱 {b['hold'] / 4:.0f} 小時",
         '之後停損該移、碰到停損或停利、到期，都會主動通知。傳 /pos 看目前狀況；自己先平倉了傳「平 ' + coin + '」。']
    if k:
        L.append(f"進場時的情境：{'／'.join(k)}（沒先問的話，傳「想{'多' if d > 0 else '空'} {coin}」看歷史結果）")
    return '\n'.join(L)


def replay(tr, k):
    """k = 進場後的已收盤 15 分 K [[開盤時間, O, H, L, C], ...]（不含進場那一根）。照框架走一遍，回傳目前狀態。"""
    b, d, e, q = R.BIG['PC'], tr['d'], tr['entry'], tr['dist']
    sl, tp, best = e - d * q, e + d * b['tp'] * q, e
    for n, (t, o, h, l, c) in enumerate(k, 1):
        if (l <= sl) if d > 0 else (h >= sl):
            px = min(sl, o) if d > 0 else max(sl, o)
            return dict(status='SL', exit=px, R=d * (px - e) / q, end=int(t // 1000), sl=sl)
        if (h >= tp) if d > 0 else (l <= tp):
            return dict(status='TP', exit=tp, R=b['tp'], end=int(t // 1000), sl=sl)
        best = max(best, c) if d > 0 else min(best, c)
        tr_ = best - d * b['trail'] * q
        sl = max(sl, tr_) if d > 0 else min(sl, tr_)
        if n >= b['hold']:
            return dict(status='TIME', exit=c, R=d * (c - e) / q, end=int(t // 1000), sl=sl)
    return dict(status='OPEN', sl=sl, last=k[-1][4] if len(k) else e, R=d * ((k[-1][4] if len(k) else e) - e) / q)


def bars_since(coin, ts):
    """進場那根之後、已收盤的 15 分 K。"""
    start = (ts * 1000 // sig.STEP + 1) * sig.STEP
    r = requests.get(FAPI, params=dict(symbol=coin + 'USDT', interval='15m', startTime=start, limit=1000), timeout=15)
    r.raise_for_status()
    return [[float(x) for x in row[:5]] for row in r.json()[:-1]]


def track(send=None, fetch=bars_since):
    """planner 每分鐘呼叫：更新自己記的單，停損移動夠多（>= 0.25R）或出場時通知一次。"""
    g = load_log()
    op = [t for t in g['trades'] if t.get('status') == 'OPEN']
    for t in op:
        try:
            r = replay(t, fetch(t['coin'], t['ts']))
        except Exception as ex:
            print('own trade update failed', t['coin'], type(ex).__name__)
            continue
        name = f"你的 {t['coin']} {'多' if t['d'] > 0 else '空'}單（進場 {sig.fmt(t['entry'])}）"
        msg = None
        if r['status'] != 'OPEN':
            t.update(r)
            msg = {'SL': f"🛑 {name}碰到停損 {sig.fmt(r['exit'])}，結果 {r['R']:+.1f}R。照計畫出場，不要改停損、不要加碼攤平。",
                   'TP': f"🎯 {name}到停利 {sig.fmt(r['exit'])}，結果 {r['R']:+.1f}R。",
                   'TIME': f"⏰ {name}抱滿 {R.BIG['PC']['hold'] / 4:.0f} 小時，照計畫以收盤價 {sig.fmt(r['exit'])} 出場，結果 {r['R']:+.1f}R。"}[r['status']]
        else:
            t.update(sl=r['sl'], R=r['R'], last=r['last'])
            if abs(r['sl'] - t['told']) >= 0.25 * t['dist']:
                lock = t['d'] * (r['sl'] - t['entry']) / t['dist']
                msg = f"🔧 {name}：停損移到 {sig.fmt(r['sl'])}（{'鎖住' if lock > 0 else '最多虧'} {abs(lock):.1f}R），目前 {r['R']:+.1f}R。"
                t['told'] = r['sl']
        if msg:
            (send or print)(msg)
    if op:
        save_log(g)


def close_text(coin, now=None):
    coin = coin.upper().replace('USDT', '')
    g = load_log()
    op = [t for t in g['trades'] if t.get('status') == 'OPEN' and t['coin'] in (coin, '1000' + coin)]
    if not op:
        return f'沒有記錄中的 {coin} 單。'
    for t in op:
        t.update(status='MANUAL', end=int(now or time.time()))
    save_log(g)
    return f"已把 {coin} 的單標成自己平倉（最後一次更新時 {op[-1].get('R', 0):+.1f}R），不再追蹤。"


def pos_text(now=None):
    now = int(now or time.time())
    g = load_log()
    op = [t for t in g['trades'] if t.get('status') == 'OPEN']
    L = ['自己記的單（照停利 5R、獲利後停損跟 2R 的框架追蹤；R 未扣手續費；唯讀）']
    for t in op:
        L.append(f"・{t['coin']} {'多' if t['d'] > 0 else '空'} 進場 {sig.fmt(t['entry'])}：目前 {t.get('R', 0):+.1f}R，停損 {sig.fmt(t['sl'])}，"
                 f"停利 {sig.fmt(t['entry'] + t['d'] * R.BIG['PC']['tp'] * t['dist'])}，已抱 {(now - t['ts']) / 3600:.0f} 小時")
    if not op:
        L.append('目前沒有進行中的單。')
    done = [t for t in g['trades'] if t.get('status') in ('SL', 'TP', 'TIME')]
    if done:
        rs = [t['R'] for t in done]
        L.append(f"已結束 {len(done)} 筆（照框架走完的）：合計 {sum(rs):+.1f}R、賺 {sum(r > 0 for r in rs)} 筆；最近：" +
                 '、'.join(f"{t['coin']} {t['R']:+.1f}R" for t in done[-5:]))
    return '\n'.join(L)


def calm(g, now, bars=None):
    """冷靜檢查的文字。"""
    ch = [c for c in g['checks'] if now - c['ts'] < DAY]
    tr = [t for t in g['trades'] if now - t['ts'] < DAY]
    hit = sum(t.get('status') == 'SL' and t.get('R', 0) < 0 for t in tr)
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
            if c['r25'] < c['F5'] / 2:
                L.append(f"  注意：2025 年起只有 {c['r25']:+.2f}R，比長期平均弱很多。")
        if v != '順風':
            L += wait_lines(tab, al, m, d)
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
          funding_line(coin, d, dist / price),
          f"・倉位：先決定這筆最多虧多少錢，名目部位 = 那個金額 ÷ {dist / price * 100:.2f}%（例：最多虧 100，部位約 {100 / (dist / price):,.0f}）",
          f"・進場後傳「{'多' if d > 0 else '空'} {coin} 成交價」，會記下這筆並給確切的停損停利價" if big else
          '・進場後照上面的停損、停利距離（用成交價重算）掛好；先掛停損再做別的事',
          '', '【冷靜檢查】'] + calm(g, now, bars)
    return '\n'.join(x for x in L if x is not None)
