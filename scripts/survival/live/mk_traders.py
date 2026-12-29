import json, sys
sys.path.insert(0,'/home/user/ai_crypto_strategy/paper_trading'); import survival_engine as e
from survival_signals import FAMS
CN={'brk4h':'4小時突破','brk1d':'日線突破','brk1w':'週線突破','rsivol':'RSI+爆量','xmom':'7日動能排名','btclead':'跟隨BTC','squeeze':'盤整後突破'}
out=[]
for obj,tag,tgt in (('surv4x','生存型',20000.0),('ev2x','收益型',10000.0)):
    F=json.load(open(f'frozen_{obj}.json'))
    for i,f in enumerate(F['finalists']):
        g=f['g']
        desc=dict(stop_x_daily_vol=float(e.SLM[g[3]]), take_profit_R=(float(e.TPR[g[4]]) or 'to target'), risk_per_trade=float(e.RISK[g[5]]),
                  max_positions=int(e.KS[g[6]]), max_hold_bars=int(e.HOLD[g[7]]), breakeven=bool(g[8]), endgame_double=bool(g[9]),
                  trend_filter=['none','with','against'][g[1]], side=['both','long','short'][g[2]],
                  confirm=(FAMS[[x for x in range(12) if FAMS[x]!='random'][g[12]-1]] if g[12] else 'none'),
                  trail=g[13], pyramid=bool(g[14]), hours=['all','00-08 UTC','12-20 UTC'][g[15]], entry=['market','limit at close','limit -0.25 SL','limit -0.5 SL'][g[16]])
        out.append(dict(id=f'{obj}_{chr(65+i)}',name=f'{tag}{chr(65+i)}（{CN.get(f["fam"],f["fam"])}）',objective=obj,family=f['fam'],target=tgt,g=g,
                        selected_on=F['select'],trained_on=F['train'],train_score=f['tr'],train_twin=f['tr_flip'],select_score=f['se'],select_twin=f['se_flip'],rules=desc))
json.dump(dict(frozen='2026-12-19, scripts/survival/live/freeze.py (round D procedure, breed 2018-2025, select 2026-01-01..2026-12-18)',traders=out),
          open('/home/user/ai_crypto_strategy/paper_trading/survival_traders.json','w'),indent=1,ensure_ascii=False)
for t in out: print(t['name'],t['rules'],round(t['select_score'],3),round(t['select_twin'],3))
