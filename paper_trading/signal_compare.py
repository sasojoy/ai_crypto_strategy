"""
背景對照（唯讀、不下單、不發通知）：三種做法各自從 START 空手開始記錄。
  5R   現行：停利 5R，停損跟在最佳收盤後 2R
  10R  對照：停利 10R，停損不移動（只改日線突破 PC；4 小時突破 PA 相同）
  順勢  出場同 5R，但跳過逆著 30 天漲跌方向的訊號（2026-12-23 加入，規則在 12/22 分析後就定好）
  雙順  出場同 5R，但 30 天和 3 天（回歸線斜率）都順才做（2026-12-23 加入；在這之前只有 12/23 06:00 兩筆訊號，都是雙逆，本來就會跳過）
  雙順10R  進場同雙順、出場同 10R（2026-12-24 加入：重測後 10R 的好處集中在雙順單，scripts/active_checks_20261223/m1.py；
          加入前 12/22 以來的訊號沒有一筆是雙順，所以沒有回頭補到任何單）
各自走完整流程（同一幣同時最多一筆），持倉長短不同、接到的訊號也不同，所以比「總 R」，不比每筆平均。

每次都從 state/survival_bars.npz 整段重算，沒有要保管的狀態：電腦關機幾天，開機後會補齊。
每筆有兩個結果：R0 = 收盤當下掛限價，R2 = 晚 2 分鐘掛（接近真人操作，判定用這個；1 分 K 重算）。
planner.py 在行情更新後呼叫 update()；結果在 state/signal_compare.json、state/signal_compare.csv。Telegram 傳 /compare 才會回。

  ..\\venv\\Scripts\\python.exe -X utf8 signal_compare.py            # 更新並印出目前結果
  ..\\venv\\Scripts\\python.exe -X utf8 signal_compare.py --history  # 用歷史估計差距的雜訊，不改任何檔案
"""
import contextlib, csv, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd

import signal_delay as DL
import signal_monitor as M
import signal_rules as R

START_MS = 1797940800000       # 2026-12-22 12:00 UTC（台北 20:00）；開始前就寫死，不要改
VARIANTS = {'5R': {}, '10R': dict(tp=10.0, trail=1e9), '順勢': {}, '雙順': {}, '雙順10R': dict(tp=10.0, trail=1e9)}     # trail 1e9 = 停損永遠不動
OUT = os.path.join(M.STATE, 'signal_compare.json')
CSV = os.path.join(M.STATE, 'signal_compare.csv')
ONEM = os.path.join(M.STATE, 'signal_compare_1m.json')

# 判定線（2026-12-23 訂，之後不改）。用 2025-01～2026-12 的每日 R 以週為區塊重抽 2 萬次：
#   停損線 = 策略維持 2025 年以來水準時，累計 R 的 5% 分位；跌破代表連那個水準都不如。
#   確認線 = 完全沒有優勢（同樣波動、平均歸零）時的 95% 分位；超過代表不太像運氣。
# 只在 CHECK 這三天判定（天天看、天天判會把誤判率灌大），其他時候只顯示位置。兩條線中間 = 還分不出來。
# 歷史是「收盤當下掛單」算的，這裡拿 R2（晚 2 分鐘）去比，略偏嚴格。
LINES = {'5R': {0: (0, 0), 30: (-12.4, 17.5), 91: (-20.9, 29.8), 182: (-27.7, 41.5), 365: (-32.6, 57.7)},
         '雙順': {0: (0, 0), 30: (-6.2, 13.8), 91: (-8.8, 23.8), 182: (-6.9, 32.5), 365: (1.6, 44.7)},
         # 2026-12-24 訂（scripts/active_checks_20261223/n1.py，同樣做法）。這組是看過重測結果才拼的，基準偏樂觀，所以停損線偏嚴。
         '雙順10R': {0: (0, 0), 30: (-7.6, 21.8), 91: (-10.7, 38.0), 182: (-5.0, 52.4), 365: (15.2, 72.7)}}
CHECK = (91, 182, 365)         # 2027-03-23、2027-06-22、2027-12-22


def lines(v, days):
    """(停損線, 確認線)；30 天內照根號時間縮放（雜訊隨根號時間長大），超過 365 天就停在 365 天的值。"""
    k = sorted(LINES[v])
    if days < 30:
        return tuple(LINES[v][30][i] * (max(days, 0) / 30) ** 0.5 for i in (0, 1))
    return tuple(float(np.interp(min(days, k[-1]), k, [LINES[v][d][i] for d in k])) for i in (0, 1))


def verdict(v, days, total):
    lo, hi = lines(v, days)
    return '跌破停損線' if total < lo else '超過確認線' if total > hi else '兩線之間'


@contextlib.contextmanager
def variant(name):
    old = R.BIG['PC']
    R.BIG['PC'] = {**old, **VARIANTS[name]}
    try:
        yield
    finally:
        R.BIG['PC'] = old


def with_trend(S, D, both=False):
    """把逆著 30 天漲跌方向的突破拿掉；both 時連逆 3 天回歸線斜率的也拿掉。資料不夠的不動。"""
    C = D['C'][:, :2].astype(float)
    r = np.full_like(C, np.nan)
    r[M.TREND_BARS:] = C[M.TREND_BARS:] / C[:-M.TREND_BARS] - 1
    n = M.TREND3_BARS
    x = np.arange(n) - (n - 1) / 2
    s = np.full_like(C, np.nan)                   # 與 signal_monitor.trend3 同號：第 t 根之前 n 根的斜率
    for j in range(2):
        s[n:, j] = np.convolve(C[:, j], x[::-1], 'valid')[:-1]
    out = dict(S)
    for f in {b['fam'] for b in R.BIG.values()}:
        v = S[f][:, :2]
        out[f] = np.where((v * r < 0) | (both & (v * s < 0)), 0, v)
    return out


def pick(v, S, D):
    return with_trend(S, D, v != '順勢') if v in ('順勢', '雙順', '雙順10R') else S


def run(D, start_ms, S=None):
    """{版本: 從 start_ms 之後收盤的訊號開始的所有交易}"""
    S = S or R.big_signals(D)
    out = {}
    for v in VARIANTS:
        with variant(v):
            out[v] = R.run_big(D, start=int((start_ms - M.W0) // M.STEP), S=pick(v, S, D))
    return out


def delayed(p, D, ix, m, v):
    with variant(v):
        return DL.sim((p, D, ix), m, 2, 'lim')


def summary(rows):
    out = {}
    for v in VARIANTS:
        mine = [r for r in rows if r['variant'] == v]
        done = sorted((r for r in mine if r['status'] == 'CLOSED'), key=lambda r: r['end_ms'])
        s = dict(open=sum(r['status'] in ('PENDING', 'OPEN') for r in mine), expired=sum(r['status'] == 'EXPIRED' for r in mine))
        for k in ('R0', 'R2'):
            x = np.array([r[k] for r in done if r[k] is not None])
            eq = np.concatenate([[0], x.cumsum()])
            s[k] = dict(n=len(x), wins=int((x > 0).sum()), total=round(float(x.sum()), 2), max_dd=round(float((np.maximum.accumulate(eq) - eq).max()), 2))
        s['missing_1m'] = sum(r['no_1m'] for r in done)
        out[v] = s
    return out


def update():
    D, T, _ = M.load_bars()
    last = M.close_ms(T - 1)
    rows = []
    if last > START_MS:
        D = {k: a[:, :2] for k, a in D.items()}
        ix = pd.date_range('2025-01-01', periods=T, freq='15min', tz='UTC')
        try:
            onem = json.load(open(ONEM, encoding='utf-8'))
        except (OSError, ValueError):
            onem = {}
        n0 = len(onem)
        for v, trades in run(D, START_MS).items():
            for p in trades:
                key, r2, m = f"{p['coin']}-{M.close_ms(p['t'])}", None, None
                if p['status'] == 'CLOSED':
                    if key not in onem and time.time() * 1000 > M.close_ms(p['t'] + 4) + 60_000:
                        g = DL.get((p, D, ix))
                        if g is not None:
                            onem[key] = g.tolist()
                    m = onem.get(key)
                    r2 = delayed(p, D, ix, np.array(m), v) if m else None
                rows.append(dict(variant=v, coin=p['coin'], rule=p['rule'], side=M.DIR[p['d']], signal_tw=M.tw(M.close_ms(p['t'])),
                                 signal_ms=M.close_ms(p['t']), status=p['status'], entry=p['lim'], sl=p['sl'], tp=p['tp'], why=p.get('why'),
                                 end_ms=M.close_ms(p['end']) if 'end' in p else None, R0=p.get('R'), R2=r2,
                                 no_1m=p['status'] == 'CLOSED' and not m))
        if len(onem) != n0:
            save(ONEM, json.dumps(onem))
    if rows:
        rows.sort(key=lambda r: (r['signal_ms'], r['coin'], r['variant']))
        tmp = CSV + '.tmp'
        with open(tmp, 'w', encoding='utf-8-sig', newline='') as fh:
            w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
        os.replace(tmp, CSV)
    res = dict(start_ms=START_MS, last_ms=last, sides=summary(rows))
    save(OUT, json.dumps(res, ensure_ascii=False, indent=1))
    return res


def save(path, text):
    with open(path + '.tmp', 'w', encoding='utf-8') as fh:
        fh.write(text)
    os.replace(path + '.tmp', path)


def text(res):
    if not res:
        return '背景對照還沒有資料。'
    L = [f"背景對照，台北 {M.tw(res['start_ms'])} 起", '5R＝現行；10R＝停損不移動；順勢＝5R 但跳過逆 30 天趨勢的訊號；雙順＝30 天和 3 天都順才做；雙順10R＝雙順進場＋10R 出場']
    if res['last_ms'] <= res['start_ms']:
        return L[0] + '\n還沒開始。'
    for v, s in res['sides'].items():
        r = s['R2']
        L.append(f"・{v}：結束 {r['n']} 筆、賺 {r['wins']} 筆，總計 {r['total']:+.2f}R，最大回撤 {r['max_dd']:.1f}R；進行中 {s['open']} 筆"
                 + (f"（{s['missing_1m']} 筆還缺 1 分 K）" if s['missing_1m'] else ''))
    days = (res['last_ms'] - res['start_ms']) / 86400e3
    nxt = next((c for c in CHECK if c > days), None)
    L.append(f'判定線（第 {days:.0f} 天）：')
    for v in LINES:
        lo, hi = lines(v, days)
        L.append(f"・{v}：停損 {lo:+.1f}R／確認 {hi:+.1f}R，目前 {res['sides'][v]['R2']['total']:+.2f}R → {verdict(v, days, res['sides'][v]['R2']['total'])}")
    L.append(f"下次正式判定：台北 {time.strftime('%Y-%m-%d', time.gmtime(res['start_ms'] / 1000 + nxt * 86400 + 8 * 3600))}（第 {nxt} 天）。" if nxt else '三次正式判定都已過。')
    L += ['以收盤後 2 分鐘掛單計算。', f"資料到台北 {M.tw(res['last_ms'])}。判定只在正式判定日做，其他時候只看位置。"]
    return '\n'.join(L)


def history():
    import signal_backtest as B
    D, ix = B.cache(); D2, ix2 = B.store()
    S, S2 = R.big_signals(D), R.big_signals(D2)
    tot = {}
    for v in VARIANTS:
        with variant(v):
            q = [(ix[p['t']], p['R']) for p in R.run_big(D, S=pick(v, S, D)) if p['status'] == 'CLOSED']
            q += [(ix2[p['t']], p['R']) for p in R.run_big(D2, S=pick(v, S2, D2)) if p['status'] == 'CLOSED' and ix2[p['t']] > ix[-1]]
        x = pd.DataFrame(q, columns=['t', 'r'])
        print(v, 'n', len(x), 'mean', round(x.r.mean(), 3), 'win', round((x.r > 0).mean(), 3))
        tot[v] = x.groupby(x.t.dt.strftime('%Y-%m')).r.sum()
    m = pd.DataFrame(tot).fillna(0); d = m['10R'] - m['5R']
    print(m.describe().round(2)); print('每月差（10R − 5R）平均 %.2f 標準差 %.2f' % (d.mean(), d.std()))
    for lab, z in (('全期', d), ('2025 起', d[d.index >= '2025'])):
        print(lab, '每月差', round(z.mean(), 2), '分出勝負（2 個標準誤）約需月數', round((2 * d.std() / abs(z.mean())) ** 2, 1))
    for k in (3, 6, 12):
        w = d.rolling(k).sum().dropna(); print(k, '個月視窗：10R 總 R 較高的比例', round((w > 0).mean(), 2))


if __name__ == '__main__':
    history() if '--history' in sys.argv else print(text(update()))
