# 10R 的拆解（描述用，看 m1 的結果後才做）：是「停利放遠」還是「停損不移動」在起作用、哪幾年、多空、對停利距離敏不敏感。
import os,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); s=open(HD+'/m1.py',encoding='utf-8').read(); exec(s.split("pairset('other48.npz'")[0])
NT=1e9; VV={'現行 5R+移動':{}, '5R 不移動':dict(tp=5.0,trail=NT), '7.5R 不移動':dict(tp=7.5,trail=NT), '10R 不移動(O1)':dict(tp=10.0,trail=NT), '15R 不移動':dict(tp=15.0,trail=NT), '10R+移動2R':dict(tp=10.0), '10R+移動4R':dict(tp=10.0,trail=4)}
def dd(x): q=x.sort_values('t').R.cumsum(); return (q.cummax()-q).max()
def stk(x): z=(x.sort_values('t').R<=0).astype(int); return int(z.groupby((z!=z.shift()).cumsum()).sum().max())
for lab,ws in SETS.items():
    print('\n===',lab); out={}
    for v,m in VV.items():
        x=pd.DataFrame([r for w in ws for r in flow(w,mod={'PC':m} if m else None)],columns='t coin r d R cl'.split()); out[v]=x
        print(f"  {v:14s} n {len(x):4d} 每筆 {x.R.mean():+.3f} 勝率 {(x.R>0).mean():.2f} 總 {x.R.sum():+5.0f} 回撤 {dd(x):3.0f} 連虧 {stk(x):2d} 多 {x[x.d>0].R.sum():+5.0f} 空 {x[x.d<0].R.sum():+5.0f} BTC {x[x.coin=='BTC'].R.sum():+5.0f} ETH {x[x.coin=='ETH'].R.sum():+5.0f} PC {x[x.r=='PC'].R.sum():+5.0f}({(x.r=='PC').sum()}) PA {x[x.r=='PA'].R.sum():+5.0f}")
    y=pd.DataFrame({v:x.groupby(x.t.dt.year).R.sum() for v,x in out.items() if v in('現行 5R+移動','5R 不移動','10R 不移動(O1)','10R+移動2R')}).round(0); print(y.T.to_string())
    x=out['10R 不移動(O1)']; pc=x[x.r=='PC']; print('  O1 的 PC 單：>=9R',(pc.R>=9).sum(),'筆；拿掉最大 5 筆後總 R',round(x.R.sum()-x.R.nlargest(5).sum(),0),'現行拿掉最大 5 筆',round(out['現行 5R+移動'].R.sum()-out['現行 5R+移動'].R.nlargest(5).sum(),0))
