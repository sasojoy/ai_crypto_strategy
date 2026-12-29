"""
把五組凍結交易員的回測結果（2021～2026 逐年走查，每年 800 個投放點）整理成情境試算器用的 planner_backtest.json。

每個投放點的值 = 同一組 3 位交易員在同一個開始時間各跑一場的平均：
  * 2 倍型（收益）：平均結束資金（死亡記 0），等於「把一場的本金平分給 3 位」的結果。
  * 4 倍型（生存）：3 位裡到達 4 倍的比例（0、1/3、2/3、1）。

資料夾對應（已用平均值核對 RESEARCH_FINDINGS.md）：
  surv4x/ev2x = round_d（第四輪 18.1%／5,150）、surv4x_L = round_l（第十二輪 20.0%）、
  ev2x_N = round_n（第十四輪 5,246）、ev2x_P = round_p（第十六輪 5,379）。
資料只讀，不重跑任何回測。用法：..\\venv\\Scripts\\python.exe build_planner_data.py
"""
import glob, json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GROUPS = [
    # objective, 資料夾, 檔名前綴, 名稱, 目標倍數
    ('ev2x_P',   'round_p', 'ev2x',   '大幣收益型（只做 BTC、ETH）', 2),
    ('ev2x_N',   'round_n', 'ev2x',   '收益全押型（50 幣）',        2),
    ('ev2x',     'round_d', 'ev2x',   '收益型（第一組）',           2),
    ('surv4x_L', 'round_l', 'surv4x', '全押型',                   4),
    ('surv4x',   'round_d', 'surv4x', '生存型（第一組）',           4),
]


def main():
    out = {'note': '回測走查（2021～2026，每年 800 個 10 天投放點），每點為同組 3 位交易員的平均。來源 scripts/survival/*/wf_*.json',
           'groups': []}
    for obj, d, pre, name, mult in GROUPS:
        years = {}
        for f in sorted(glob.glob(os.path.join(ROOT, 'scripts', 'survival', d, f'wf_{pre}_20*.json'))):
            w = json.load(open(f, encoding='utf-8'))
            p = np.asarray(w['proc'], float)
            tw = np.asarray(w['twin'], float)
            years[str(w['year'])] = dict(
                v=[round(x, 1) if pre == 'ev2x' else round(x, 4) for x in p.tolist()],
                twin_mean=round(float(tw.mean()), 4 if pre == 'surv4x' else 1),
                finalists=[x['fam'] for x in w['finalists']])
        allv = np.concatenate([np.asarray(y['v']) for y in years.values()])
        out['groups'].append(dict(id=obj, name=name, kind='ev' if pre == 'ev2x' else 'surv', target_mult=mult,
                                  source=f'scripts/survival/{d}', mean=round(float(allv.mean()), 4), years=years))
        print(f'{obj:9s} {d}: {len(allv)} 點，平均 {allv.mean():.4f}')
    path = os.path.join(HERE, 'planner_backtest.json')
    json.dump(out, open(path, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('寫入', path, f'{os.path.getsize(path) / 1024:.0f} KB')


if __name__ == '__main__':
    main()
