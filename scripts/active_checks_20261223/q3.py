# q1 的 27 格有沒有持續性（2026-12-29）：用 2013～2019 各格的平均 R 排序，看 2020～2026 是否同樣排序。沒留資料挑格子，這是事後補的一致性檢查。
import os,numpy as np,pandas as pd
HD=os.path.dirname(os.path.abspath(__file__)); X=pd.read_pickle(HD+'/q1_res.pkl'); X['cell']=X.al+'/'+X.rsi+'/'+X['loc']; old=X.per.isin(['2013-16','2017-19'])
a=X[old].groupby('cell').F5.agg(['mean','size']); b=X[~old].groupby('cell').F5.agg(['mean','size']); t=a.join(b,lsuffix='_old',rsuffix='_new').dropna(); t=t[(t.size_old>=200)&(t.size_new>=200)]
print('格數',len(t),'| 兩段平均 R 的相關',round(np.corrcoef(t.mean_old,t.mean_new)[0,1],2),'等級相關',round(t.mean_old.rank().corr(t.mean_new.rank()),2),'| 同號格數',int((np.sign(t.mean_old)==np.sign(t.mean_new)).sum()))
top=t.sort_values('mean_old',ascending=False); print('舊資料最好 5 格在新資料:',[(i,round(r.mean_old,2),round(r.mean_new,2)) for i,r in top.head(5).iterrows()])
print('舊資料最差 5 格在新資料:',[(i,round(r.mean_old,2),round(r.mean_new,2)) for i,r in top.tail(5).iterrows()])
for lab,m in (('舊資料為正的格',t.mean_old>0),('舊資料為負的格',t.mean_old<=0)):
    c=t.index[m]; g=X[~old&X.cell.isin(c)]; print(lab,len(c),'格 → 2020～2026 平均',round(g.F5.mean(),3),'R，n',len(g),'| 2025-26',round(g[g.per=='2025-26'].F5.mean(),3))
