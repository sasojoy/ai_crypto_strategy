"""
signal_rules.py 的逐筆回測，結果寫進 signal_stats.json，給 signal_monitor.py 的通知引用。
注意：PA/PC 的參數是研究在 2018～2026-12-18 上挑出來的，所以這裡的數字是樣本內，會偏樂觀。
2026-12-22 另外把規則（含週線突破）套到沒參與挑選的其他 48 幣（2025-01 起，8,055 筆）：平均 +0.006R、t 0.09，沒有優勢，所以只對 BTC、ETH 發訊號。
資料：data/backtest_cache 的 BTC/ETH 15m（2020-01～2026-09）與 state/survival_bars.npz（50 幣，2025-01～）。
用法：..\\venv\\Scripts\\python.exe -X utf8 signal_backtest.py
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import signal_rules as R
from survival_monitor import SYMS


def cache():
    fr, fu = {}, {}
    for b in ('BTC', 'ETH'):
        p = os.path.join(ROOT, 'data', 'backtest_cache', f'{b}_USDT_')
        x = pd.concat([pd.read_csv(p + f'15m_{k}.csv') for k in ('dev', 'holdout')])
        x['t'] = pd.to_datetime(x.timestamp, utc=True)
        fr[b] = x.drop_duplicates('t').set_index('t').sort_index()
        f = pd.read_csv(p + 'funding_full.csv')
        fu[b] = pd.Series(f.funding_rate.values, pd.to_datetime(f.timestamp, utc=True, format='mixed').dt.floor('15min'))
    ix = pd.date_range('2020-01-02', '2026-09-07 23:45', freq='15min', tz='UTC')
    col = lambda fn: np.column_stack([fn(b) for b in fr]).astype(np.float32)
    D = {k: col(lambda b: fr[b][n].reindex(ix).values) for k, n in zip('OHLC', ('open', 'high', 'low', 'close'))}
    D['V'] = col(lambda b: (fr[b].volume * fr[b].close).reindex(ix).values)
    D['F'] = col(lambda b: fu[b].groupby(level=0).sum().reindex(ix).fillna(0).values)
    return D, ix


def store():
    z = np.load(os.path.join(HERE, 'state', 'survival_bars.npz'))
    T = z['C'].shape[0] // 96 * 96
    return {k: z[k][:T] for k in 'OHLCVF'}, pd.date_range('2025-01-01', periods=T, freq='15min', tz='UTC')


def table(tr, ix, lab):
    x = pd.DataFrame([dict(coin=p['coin'], rule=p['rule'], d=p['d'], t=ix[p['t']], r=p['R'], why=p['why'],
                           bars=p['end'] - p['fill']) for p in tr if p['status'] == 'CLOSED'])
    x['src'] = lab
    return x


def desc(x):
    if len(x) < 5:
        return dict(n=int(len(x)))
    s = x.groupby(x.t.dt.floor('D')).r.sum()             # 同一天的單高度相關：以「天」為群組算 t
    return dict(n=int(len(x)), mean=round(float(x.r.mean()), 3), win=round(float((x.r > 0).mean()), 3),
                t=round(float(s.sum() / np.sqrt((s ** 2).sum())), 2))


def show(lab, x):
    print(f'{str(lab):14s}', desc(x))


if __name__ == '__main__':
    D, ix = cache(); D2, ix2 = store()
    cutoff = ix[-1]
    def both(rng=None):
        a, b = table(R.run_big(D, rng=rng), ix, 'cache'), table(R.run_big(D2, rng=rng), ix2, 'store')
        return pd.concat([a, b[b.t > cutoff]]).reset_index(drop=True)
    x = both()
    tw = pd.concat([both(np.random.default_rng(s)) for s in range(10)])
    print('合併流程（BTC、ETH 各自同時最多一筆，扣手續費、滑價、資金費）', x.t.min().date(), '～', x.t.max().date())
    show('全部', x); print('隨機方向 10 組平均', round(tw.r.mean(), 3))
    for k, g in x.groupby('rule'): show(k, g)
    for k, g in x.groupby('d'): show('多' if k > 0 else '空', g)
    for k, g in x.groupby('coin'): show(k, g)
    for k, g in x.groupby(x.t.dt.year): show(k, g)
    r90 = x[x.t >= x.t.max() - pd.Timedelta(days=90)]; show('最近 90 天', r90)
    eq = x.sort_values('t').r.cumsum(); dd = float((eq.cummax() - eq).max())
    z = (x.sort_values('t').r <= 0).astype(int); streak = int(z.groupby((z != z.shift()).cumsum()).sum().max())
    print('最大回撤 %.1fR，最長連虧 %d 筆，出場' % (dd, streak), x.why.value_counts().to_dict())
    print('持倉小時 中位/平均', x.bars.median() / 4, round(x.bars.mean() / 4, 1), '每月筆數', round(len(x) / ((x.t.max() - x.t.min()).days / 30.4), 1))
    recent = x[x.t.dt.year >= 2025]
    out = dict(span=[str(x.t.min().date()), str(x.t.max().date())], all=desc(x), recent=desc(recent), y2026=desc(x[x.t.dt.year == 2026]),
               twin=round(float(tw.r.mean()), 3), max_dd_R=round(dd, 1), streak=streak,
               rules={k: desc(g) for k, g in x.groupby('rule')}, years={str(k): desc(g) for k, g in x.groupby(x.t.dt.year)},
               s1=dict(n=12134, mean=0.054, win=0.368, t=4.09, note='RESEARCH_FINDINGS.md P6，2020～2025；2026 沒有樣本'))
    json.dump(out, open(os.path.join(HERE, 'signal_stats.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    cj = json.load(open(os.path.join(ROOT, 'scripts', 'forward_frozen_cutoffs.json')))
    cut = np.array([cj.get(s.replace('USDT', ''), np.nan) for s in SYMS])
    ev = R.s1_events(D2, cut)
    print('S1（2025 起、閘門開）事件數', len(ev), ix2[ev[-1][0] * 4 + 3] if ev else '')
