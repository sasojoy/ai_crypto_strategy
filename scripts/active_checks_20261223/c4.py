import os,warnings; warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__)); exec(open(HD+'/opt.py',encoding='utf-8').read())
rows=[]
for p,w in trades():
    j=('BTC','ETH').index(p['coin']); c=(R.MAKER*p['lim']+(R.TAKER if p['why']!='TP' else R.MAKER)*p['exit']+(SL*p['exit'] if p['why']!='TP' else 0))/p['dist']
    rows.append((w['ix'][p['t']].year,p['R'],c,p['dist']/p['lim']*100))
x=pd.DataFrame(rows,columns=['y','R','cost','stop%']); x['gross']=x.R+x.cost
print(x.groupby('y').agg(n=('R','size'),net=('R','mean'),cost=('cost','mean'),gross=('gross','mean'),stop_pct=('stop%','mean')).round(3).to_string())
