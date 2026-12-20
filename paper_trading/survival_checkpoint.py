"""
十天生存挑戰 -- 12/28 一鍵檢查（唯讀，不改 state、不改交易員、不下單）

這不是事先登記的判定（那是 2027-03-28 一次，見 RESEARCH_FINDINGS.md「十天生存挑戰：前向模擬」各組）。
事先登記寫明「中途數字只看不判」，所以這支程式只回答兩件事：

  1. 執行檢查（通過／不通過）：
     a. 監控有在跑：最新 K 線離現在不到 1 小時。
     b. 即時行情 = 研究用的封存行情：把 fapi 即時抓到、存在 state/survival_bars.npz 的 15 分鐘 K 線，
        和 data.binance.vision 每日封存檔（研究回測用的同一個來源）逐格比對。
     c. 用兩份行情各重播一次全部挑戰，結果必須一樣。引擎是固定規則，所以 (b)(c) 都對，
        前向模擬就等於「用新行情跑回測」，沒有程式或資料上的落差。
  2. 結果警戒（只報告，不判定）：每組已結束的場次對照事先登記的「明顯差於回測」線
     （生存型／全押型存活率 < 10%；收益型 < 4,500；收益全押型、大幣收益型 < 4,700）。
     12/28 每位交易員只有 1 場結束，樣本極小，只能抓到極端崩壞。

注意：模擬盤量不到真實滑價和成交（沒有下單）。研究的成本壓力測試顯示 50 幣的收益全押型在滑價 x2 時賺頭幾乎消失，
這一項只能靠小額實盤量，見 README「12/28 檢查與備案」。

用法（在 paper_trading 資料夾）：
  ..\\venv\\Scripts\\python.exe survival_checkpoint.py                 # 比對到昨天 00:00 UTC 為止
  ..\\venv\\Scripts\\python.exe survival_checkpoint.py --until 2026-12-28
  ..\\venv\\Scripts\\python.exe survival_checkpoint.py --skip-data      # 不下載封存檔，只看健康與結果
結束碼：0 = 執行檢查通過，1 = 不通過，2 = 無法檢查（例如封存檔還沒出）。
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import survival_monitor as mon

# 事先登記的「明顯差於回測」線（RESEARCH_FINDINGS.md 前向模擬第一～四組）
GROUPS = [
    # (objective, 名稱, 指標, 警戒線, 回測預期)
    ('surv4x',   '第一組 生存型（4 倍）',   'survival', 0.10, '14～20%'),
    ('ev2x',     '第一組 收益型（2 倍）',   'equity',   4500, '4,700～5,660'),
    ('surv4x_L', '第二組 全押型（4 倍）',   'survival', 0.10, '約 20%'),
    ('ev2x_N',   '第三組 收益全押型（2 倍）', 'equity',   4700, '約 5,250'),
    ('ev2x_P',   '第四組 大幣收益型（2 倍）', 'equity',   4700, '5,379（2025、2026 低於 5,000）'),
]


def day_ms(s):
    return int(pd.Timestamp(s, tz='UTC').value // 10**6)


class _View:
    """arrays() 只用到 .a 和 .fr_last。"""
    def __init__(self, a, fr_last):
        self.a, self.fr_last = a, fr_last


def health(bars, state_dir):
    now = time.time() * 1000
    last_close = mon.W0 + bars.T * mon.STEP
    lag_h = (now - last_close) / 3.6e6
    st = os.path.join(state_dir, 'survival_state.json')
    age_h = (time.time() - os.path.getmtime(st)) / 3600 if os.path.exists(st) else float('inf')
    ok = lag_h < 1.0 and age_h < 1.0
    print(f'[1a] 監控健康：最新 K 線收盤 {mon.utc(last_close):%Y-%m-%d %H:%M} UTC（落後 {lag_h:.1f} 小時），'
          f'狀態檔 {age_h * 60:.0f} 分鐘前更新 → {"通過" if ok else "不通過（排程可能沒在跑）"}')
    return ok


def fetch_vision(days):
    def one(j):
        out = {}
        for d in days:
            out[d] = mon.vision_klines(mon.SYMS[j], d)
        return j, out
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, range(50)))


def data_check(bars, since, until):
    days = [d.strftime('%Y-%m-%d') for d in pd.date_range(since, until, freq='D', inclusive='left')]
    print(f'[1b] 下載 data.binance.vision 每日封存 {days[0]}～{days[-1]}（50 幣 x {len(days)} 天）...')
    vis = fetch_vision(days)
    i0, i1 = (day_ms(since) - mon.W0) // mon.STEP, (day_ms(until) - mon.W0) // mon.STEP
    if i1 > bars.T:
        print(f'     即時行情只到 {mon.utc(mon.W0 + bars.T * mon.STEP):%Y-%m-%d %H:%M}，比 --until 早，無法比對')
        return None, None
    V = {k: bars.a[k].copy() for k in 'OHLCV'}
    missing_days, cells, bad, only_live, only_vis = [], 0, 0, 0, 0
    for j in range(50):
        for d in days:
            rows = vis[j][d]
            if rows is None:
                missing_days.append(f'{mon.SYMS[j]} {d}')
                continue
            r = np.array(rows, np.float64)
            idx = (r[:, 0].astype(np.int64) - mon.W0) // mon.STEP
            ok = (idx >= i0) & (idx < i1)
            r, idx = r[ok], idx[ok]
            for c, k in enumerate('OHLC'):
                V[k][idx, j] = r[:, 1 + c]
            V['V'][idx, j] = r[:, 5]
    # 下架或尚未上市的幣兩邊都沒有資料；一邊有一邊沒有才算差異
    for k in 'OHLCV':
        a, b = bars.a[k][i0:i1], V[k][i0:i1]
        fa, fb = np.isfinite(a), np.isfinite(b)
        only_live += int((fa & ~fb).sum()); only_vis += int((~fa & fb).sum())
        both = fa & fb
        cells += int(both.sum())
        bad += int((both & ~np.isclose(a, b, rtol=1e-6, atol=0)).sum())
    real_missing = [m for m in missing_days if np.isfinite(bars.a['C'][i0:i1, mon.SYMS.index(m.split()[0])]).any()]
    if real_missing:
        print(f'     封存檔缺 {len(real_missing)} 個（幣, 日）：{real_missing[:6]}{" ..." if len(real_missing) > 6 else ""}'
              f'（封存通常晚 1 天出；--until 往前一天再跑）')
        return None, None
    ok = bad == 0 and only_live == 0 and only_vis == 0
    print(f'     比對 {cells:,} 格：數值不同 {bad}，只有即時有 {only_live}，只有封存有 {only_vis} → {"通過" if ok else "不通過"}')
    return ok, V


def replay_check(bars, V, state, traders, until):
    T = (day_ms(until) - mon.W0) // mon.STEP
    live = _View({k: bars.a[k][:T] for k in 'OHLCVF'}, bars.fr_last)
    vis = _View({**{k: V[k][:T] for k in 'OHLCV'}, 'F': bars.a['F'][:T]}, bars.fr_last)   # 資金費率兩邊共用
    A_live, A_vis = mon.arrays(live, T, 'fapi'), mon.arrays(vis, T, 'fapi')
    byid = {t['id']: t for t in traders}
    n, diff = 0, []
    for c in state['challenges']:
        if c['start_bar'] >= T - 1:
            continue
        tr = byid[c['trader']]
        k = min(T - 1 - c['start_bar'], mon.eng.BARS)
        a = mon.replay(A_live, tr['g'], c['start_bar'], tr['target'], k, universe=tr.get('universe'))
        b = mon.replay(A_vis, tr['g'], c['start_bar'], tr['target'], k, universe=tr.get('universe'))
        n += 1
        if int(a[0]) != int(b[0]) or abs(float(a[1]) - float(b[1])) > 0.01:
            diff.append(f"{c['trader']} {c['day']}: 即時 {mon.STATUS[int(a[0])]} {float(a[1]):,.2f} / "
                        f"封存 {mon.STATUS[int(b[0])]} {float(b[1]):,.2f}")
    ok = not diff
    print(f'[1c] 兩份行情各重播 {n} 場（到 {until} 00:00 UTC）：不同 {len(diff)} 場 → {"通過" if ok else "不通過"}')
    for d in diff[:10]:
        print('     ' + d)
    return ok


def results(state, traders):
    print('\n[2] 結果警戒（只報告，不判定；正式判定 2027-03-28）')
    obj = {t['id']: t['objective'] for t in traders}
    for o, name, metric, line, exp in GROUPS:
        cs = [c for c in state['challenges'] if obj.get(c['trader']) == o]
        done = [c for c in cs if c['status'] != 'RUNNING']
        run = [c for c in cs if c['status'] == 'RUNNING']
        if not done:
            print(f'  {name}：還沒有結束的場次（進行中 {len(run)}）')
            continue
        eq = [c['equity'] if c['status'] in ('SURVIVED', 'TIME_UP') else 0.0 for c in done]
        dead = np.mean([c['status'] in ('BUST', 'LIQUIDATED') for c in done])
        surv = np.mean([c['status'] == 'SURVIVED' for c in done])
        tw = [c['twin_survival'] if metric == 'survival' else c['twin_equity'] for c in done if c.get('logged')]
        if metric == 'survival':
            val, flag, txt = surv, surv < line, f'存活率 {surv:.0%}'
            twt = f'，對照組 {np.mean(tw):.0%}' if tw else ''
        else:
            val, flag, txt = np.mean(eq), np.mean(eq) < line, f'平均結束資金 {np.mean(eq):,.0f}'
            twt = f'，對照組 {np.mean(tw):,.0f}' if tw else ''
        warn = f'低於警戒線（樣本 {len(done)} 場，太少，不代表失敗）' if flag else '未低於警戒線'
        print(f'  {name}：結束 {len(done)} 場，{txt}{twt}，死亡 {dead:.0%}；回測預期 {exp}；{warn}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state-dir', default=os.path.join(HERE, 'state'))
    ap.add_argument('--since', default='2026-12-17')
    ap.add_argument('--until', help='比對到這天 00:00 UTC（預設：昨天）')
    ap.add_argument('--skip-data', action='store_true')
    args = ap.parse_args()
    until = args.until or (pd.Timestamp.now(tz='UTC').normalize() - pd.Timedelta(days=1)).strftime('%Y-%m-%d')

    traders = json.load(open(os.path.join(HERE, 'survival_traders.json'), encoding='utf-8'))['traders']
    state = json.load(open(os.path.join(args.state_dir, 'survival_state.json'), encoding='utf-8'))
    bars = mon.Bars(os.path.join(args.state_dir, 'survival_bars.npz'))

    print('【十天生存挑戰 12/28 檢查】（唯讀、不下單、不是正式判定）\n')
    ok = health(bars, args.state_dir)
    code = 0
    if args.skip_data:
        print('[1b][1c] 略過（--skip-data）')
        code = 2
    else:
        d_ok, V = data_check(bars, args.since, until)
        if d_ok is None:
            code = 2
        else:
            r_ok = replay_check(bars, V, state, traders, until)
            ok = ok and d_ok and r_ok
    results(state, traders)

    print('\n=== 結論 ===')
    if code == 2:
        print('無法完成執行檢查（見上方原因）。' if ok else '執行檢查不通過：監控沒在正常跑。')
        sys.exit(2 if ok else 1)
    if ok:
        print('執行檢查通過：前向模擬 = 用新行情跑回測，程式和資料沒有落差。')
        print('還沒驗證的：真實滑價與成交（模擬盤量不到）。下一步見 README「12/28 檢查與備案」。')
        sys.exit(0)
    print('執行檢查不通過：先修好再看任何結果數字。')
    sys.exit(1)


if __name__ == '__main__':
    main()
