"""Ex-post lagged holding attribution, separate from order generation."""
import numpy as np
import pandas as pd
from replay import pf,load,read
from base7 import D,R,C,B
def analyze():
    load()
    names=['Shift','Open5','Main','NewOnly','Early']
    def weights(k):
        src=C/'weights_night_morning.npz' if k=='Early' else D/f'weights_{k}.npz'
        base=B/'guard_Passive.npz' if k=='Early' else D/'weights_Passive.npz'
        u,v=[np.load(f)['weights'].astype(float) for f in (src,base)]
        return np.row_stack([np.zeros(len(u[0])),u[:-1]-v[:-1]]) if hasattr(np,'row_stack') else np.vstack([np.zeros(len(u[0])),u[:-1]-v[:-1]])
    hs=np.stack([weights(k) for k in names])
    nav=np.stack([(read('guard',k).net-read('guard','EarlyPassive' if k=='Early' else 'Passive').net).to_numpy() for k in names])
    m=pf.m
    start=np.searchsorted(m['dates'],pf.dates[0])
    rows=[]
    for i,t in enumerate(range(start,len(m['dates'])-1)):
        risk=pf.sim.risk_at(m,t)
        h=hs[:,i];ix=risk.groups>0
        r=m['growth'][t+1]-1
        X=np.column_stack([risk.styles,np.eye(risk.groups.max()+1)[risk.groups,1:]])
        market=m['br'][t];y=r-market*risk.beta
        factors=np.linalg.lstsq(X[ix],y[ix],rcond=None)[0]
        beta=h@risk.beta;style=h@risk.styles
        res=h@(y-X@factors)
        sector=(h@X[:,3:])@factors[3:]
        pnl=np.column_stack([beta*market,style*factors[:3],sector,res,nav[:,i]-h@r])
        assert np.allclose(pnl.sum(1),nav[:,i],atol=1e-10)
        for j,k in enumerate(names):
            rows.append([pf.dates[i+1],k,*pnl[j],nav[j,i],beta[j],*style[j]])
    keys=['market','liq','trend','vol','industry','specific','trading']
    df=pd.DataFrame(rows,columns=['date','model',*keys,'active','beta','liq_z','trend_z','vol_z'])
    df.to_csv(R/'exposure_daily.csv.gz',index=False)
    stats=[]
    for k,g in df.groupby('model'):
        for col in keys:
            stats.append(dict(model=k,factor=col,annual=g[col].mean()*252,share=g[col].cov(g.active)/g.active.var()))
    q=pd.DataFrame(stats);q.to_csv(R/'exposure.csv',index=False)
    print(q.pivot(index='model',columns='factor',values='annual').round(4))
    print(q.pivot(index='model',columns='factor',values='share').round(3))
    print(df.groupby('model')[['beta','liq_z','trend_z','vol_z']].mean().round(4))
if __name__=='__main__':analyze()
