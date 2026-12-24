"""Block-resample paired daily active returns for tracking error and IR differences."""
from analysis import R
import pandas as pd, numpy as np
d=pd.read_csv(R/'portfolio_daily.csv.gz')
s=pd.read_csv(R/'socp_daily.csv.gz')
rng=np.random.default_rng(42)
idx=(rng.integers(0,702-20+1,(3000,36,1))+np.arange(20)).reshape(3000,-1)[:,:702]
def metrics(f):
    a=(f.net-f.passive).to_numpy()
    z=np.vstack((a,a[idx]));sd=z.std(1,ddof=1)*np.sqrt(252)
    return {'IR':z.mean(1)*252/sd,'TE':sd,'annual':z.mean(1)*252}
def get(k,m):
    src=s if m=='socp' else d.loc[d['mode']==m]
    return metrics(src[src.model==k])
rows=[]
for a,b in [(('A1','cost'),('A1','risk')),(('Fusion','cost'),('A1','cost')),(('Fusion','socp'),('A1','socp')),(('Fusion','socp'),('Daily','socp')),(('Fusion','socp'),('Fusion','top'))]:
    v=get(*a);u=get(*b)
    for k in v:
        dif=v[k]-u[k]
        lo,hi=np.quantile(dif[1:],[.025,.975])
        rows.append(dict(model='_'.join(a),base='_'.join(b),metric=k,delta=dif[0],low=lo,high=hi))
pd.DataFrame(rows).to_csv(R/'risk_tests.csv',index=False)
