"""
進場訊號規則（signal_monitor.py 即時判斷、signal_backtest.py 逐筆回測，共用同一份程式，保證兩邊一致）。

規則全部來自研究已凍結的東西，沒有為了這個工具重新調參數：
  S1  量能爆發掃描器 P6-S1（RESEARCH_FINDINGS.md 2026-11-08；scripts/prereg_vol_burst_scanner.py）
      1H 收盤量比 > 該幣凍結門檻，方向 = 該根 K 棒方向；BTC 費率 30 日年化 > 10%；不逆套息。
      SL 2×ATR、TP 4×ATR、最長 168 小時。唯一通過事先登記檢定、可以逐筆跟單的短線方向規則。
  PA/PC  大幣收益型 A/C（survival_traders.json 的 ev2x_P，只做 BTC、ETH）的進場、停損、停利、移動停損。
      省略加碼與全押收尾（那是挑戰賽的資金玩法，不是訊號）。
      大幣收益型 B（週線突破）不列：突破一週高低點必然也突破一天高低點，PC 一定同時成立。
"""
import numpy as np
import pandas as pd

STEP_MS = 15 * 60 * 1000
TAKER, MAKER = 0.0005, 0.0002
GATE = 0.10

# slm: 停損 = slm × 日波動；tp: R 倍數；hold: 15m 根數；be: 到 +1R 停損移到保本；trail: 停損跟在最佳收盤價後 trail×R；
# off: 掛單位置 = 訊號收盤價往有利方向退 off×停損距離；hours: UTC 進場時段
# PA 的原停利是「資金到目標」，開場時等於 5,030/(5,000×30%) = 3.35R，這裡固定用 3.35R。
BIG = {
    'PA': dict(name='4 小時突破', fam='brk4h', slm=0.75, tp=3.35, hold=96,  be=False, trail=2, off=0.0,  hours=None),
    'PC': dict(name='日線突破',   fam='brk1d', slm=0.50, tp=5.0,  hold=960, be=False, trail=2, off=0.0,  hours=None),
}
ORDER = ('PC', 'PA')          # 同一根多條規則成立時，取停利較遠的那條
S1 = dict(name='爆量順勢', sl_atr=2.0, tp_atr=4.0, hold=672)


def hourly(D, T):
    """15m 欄位陣列（格子從 00:00 UTC 起）→ 1H OHLC 與基礎幣成交量。T 取整到整點。"""
    n = T // 4
    r = lambda k: D[k][:n * 4].astype(float).reshape(n, 4, -1)
    O, H, L, C, V = r('O'), r('H'), r('L'), r('C'), r('V')
    with np.errstate(invalid='ignore', divide='ignore'):
        base = (V / ((H + L + C) / 3)).sum(1)      # 存的是 USDT 成交額，換回幣的數量（門檻是用幣量算的）
    return O[:, 0], H.max(1), L.min(1), C[:, 3], base


def atr14(h, l, c):
    pc = np.vstack([np.full((1, c.shape[1]), np.nan), c[:-1]])
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    return pd.DataFrame(tr).rolling(14).mean().values


def vol_ratio(v):
    return (pd.DataFrame(v) / pd.DataFrame(v).rolling(20).mean()).values


def ann30(F_btc):
    """每根 15m 收盤時已知的 BTC 費率 30 日年化。"""
    return pd.Series(F_btc.astype(float)).rolling(2880, min_periods=2880).sum().values * 365 / 30


def trade_coin(O, H, L, C, sigd, sig, conf, hours, slip, start=0, rng=None):
    """一個幣的完整流程，同時最多一筆：訊號 → 掛限價 4 根（1 小時）→ 持倉 → 出場。signal_monitor 與回測共用。
    sig: {規則: 訊號陣列}，conf: RSI＋爆量確認方向，hours: 每根收盤所屬的 UTC 小時。同一根多條規則成立時依 ORDER 取第一條。
    同一根先算停損；成交那根不算停利；停損只在 15m 收盤後移動。rng 給定時方向改成擲硬幣（對照組）。"""
    T, out, p = len(C), [], None
    any_sig = np.zeros(T, bool)
    for r in ORDER:
        any_sig |= (sig[r] != 0) & (np.sign(sig[r]) == conf)
    t = start
    while t < T:
        if p is None:
            if not any_sig[t]:
                nx = np.nonzero(any_sig[t:])[0]
                if len(nx) == 0:
                    break
                t += int(nx[0])
            for r in ORDER:
                s, b = sig[r][t], BIG[r]
                if s != 0 and np.sign(s) == conf[t] and (not b['hours'] or b['hours'][0] <= hours[t] < b['hours'][1]):
                    d = int(np.sign(s)) if rng is None else int(rng.choice([-1, 1]))
                    dist = b['slm'] * sigd[t] * C[t]
                    lim = C[t] - d * b['off'] * dist
                    p = dict(rule=r, d=d, t=t, lim=lim, dist=dist, sl=lim - d * dist, sl0=lim - d * dist,
                             tp=lim + d * b['tp'] * dist, expiry=t + 4, status='PENDING', moves=[])
                    out.append(p)
                    break
            t += 1
            continue
        b, d = BIG[p['rule']], p['d']
        if not np.isfinite(H[t]):
            t += 1
            continue
        just = False
        if p['status'] == 'PENDING':
            if (L[t] < p['lim']) if d > 0 else (H[t] > p['lim']):
                p.update(status='OPEN', fill=t, best=p['lim']); just = True
            elif t >= p['expiry']:
                p.update(status='EXPIRED', end=t); p = None
                t += 1
                continue
            else:
                t += 1
                continue
        e, px = p['lim'], None
        if (L[t] <= p['sl']) if d > 0 else (H[t] >= p['sl']):
            ref = p['sl'] if just else (min(p['sl'], O[t]) if d > 0 else max(p['sl'], O[t]))
            px, why, f2 = ref * (1 - d * slip), 'SL', TAKER
        elif not just and ((H[t] >= p['tp']) if d > 0 else (L[t] <= p['tp'])):
            px, why, f2 = p['tp'], 'TP', MAKER
        else:
            p['best'] = max(p['best'], C[t]) if d > 0 else min(p['best'], C[t])
            n = p['sl']
            if b['be'] and d * (C[t] - e) >= p['dist']:
                n = max(n, e * 1.001) if d > 0 else min(n, e * 0.999)
            tr = p['best'] - d * b['trail'] * p['dist']
            if d * (C[t] - tr) > 0:
                n = max(n, tr) if d > 0 else min(n, tr)
            if n != p['sl']:
                p['sl'] = n; p['moves'].append((t, n))
            if t - p['fill'] + 1 >= b['hold']:
                px, why, f2 = C[t] * (1 - d * slip), 'TIME', TAKER
        if px is not None:
            p.update(status='CLOSED', why=why, end=t, exit=px, R=(d * (px - e) - (MAKER * e + f2 * px)) / p['dist'])
            p = None
        t += 1
    return out


def big_signals(D):
    """BTC、ETH 欄位 → trade_coin 需要的陣列。"""
    from survival_signals import compute
    S = compute({k: D[k][:, :2] for k in 'OHLCVF'})
    return S


def run_big(D, start=0, rng=None, S=None, slip=0.0003):
    S = S or big_signals(D)
    hours = (np.arange(len(D['C'])) // 4) % 24
    A = {k: D[k][:, :2].astype(float) for k in 'OHLC'}
    out = []
    for j, b in enumerate(('BTC', 'ETH')):
        sig = {r: np.where(S['elig'][:, j], S[BIG[r]['fam']][:, j], 0) for r in BIG}
        for x in trade_coin(*[A[k][:, j] for k in 'OHLC'], S['sigd'][:, j].astype(float), sig, S['conf_rsivol'][:, j],
                            hours, slip, start, rng):
            x['coin'] = b
            if x['status'] == 'CLOSED':                       # 持倉期間的資金費
                f = D['F'][x['fill']:x['end'] + 1, j].astype(float).sum()
                x['R'] -= x['d'] * f * x['lim'] / x['dist']
            out.append(x)
    return out


def s1_events(D, cut):
    """cut: 長度 50 的門檻（nan = 沒有）。回傳最後一根已收盤 1H 與歷史上所有 S1：[(1H索引, 欄, 方向, ATR, 量比)]。"""
    o, h, l, c, v = hourly(D, len(D['C']))
    a, vr = atr14(h, l, c), vol_ratio(v)
    F = pd.DataFrame(D['F'].astype(float))
    f7 = (F.rolling(672).sum() / (F != 0).rolling(672).sum()).values[3::4][:len(c)]   # 7 日平均每次結算費率
    pct = pd.DataFrame(np.where(np.isfinite(c), f7, np.nan)).rank(axis=1, pct=True).values
    g = ann30(D['F'][:, 0])[3::4][:len(c)] > GATE
    d = np.sign(c - o)
    with np.errstate(invalid='ignore'):
        ev = (vr > cut) & (d != 0) & np.isfinite(a) & g[:, None] & np.where(d > 0, pct < 0.8, pct > 0.2) & np.isfinite(pct)
    out, last = [], {}
    for i, j in zip(*np.nonzero(ev)):
        if i - last.get(j, -99) > 8:
            out.append((int(i), int(j), int(d[i, j]), float(a[i, j]), float(vr[i, j]))); last[j] = i
    return out
