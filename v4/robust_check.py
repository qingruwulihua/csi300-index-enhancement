"""Additional seed, signal persistence, market regime and fee sensitivities."""
from backtest import *
from analysis import norm,ic
m=market();p=np.load(D/'panel.npz')
dates=m['dates'];sel=dates>=20240101
s=dict(np.load(D/'scores.npz'))
def matrix(v):
    x=np.full_like(m['open'],np.nan)
    x[p['day'],p['stock']]=v
    return x[sel]
def tcn(data):return np.mean([norm(matrix(data[k])) for k in ('tcn1','tcn3','tcn5')],0)
y=matrix(np.load(D/'raw.npy')[:,1])[:-4]
def series(a):return pd.Series(ic(a[:-4],y))
passive=pd.read_csv(R/'passive.csv')
base=pd.read_csv(R/'portfolio_daily.csv.gz')
baseline=base[(base.model=='A1')&(base['mode']=='cost')].reset_index(drop=True)
models={'Fusion':s['Fusion'],'replica':.5*(s['Daily']+tcn(np.load(D/'replica.npz'))),'alternate':.5*(s['Daily']+tcn(np.load(D/'alternate.npz')))}
models['smooth3']=pd.DataFrame(s['Fusion']).ewm(span=3,adjust=False).mean().to_numpy(copy=True)
models['smooth3'][~np.isfinite(s['Fusion'])]=np.nan
rows=[];sensitivity=[]
for name,a in models.items():
    ts=series(a)
    z=np.full_like(m['open'],np.nan);z[sel]=a
    f,_=run(m,z,'cost'); f['proxy']=passive.proxy;f['passive']=passive.net
    diff=test(f.net,baseline.net,252)
    rows.append(dict(model=name,ic=ts.mean(),p_ic=test(ts,series(s['A3']))['p'],**summary(f),**diff))
for name in ('Fusion','Daily','A1','A3'):
    z=np.full_like(m['open'],np.nan);z[sel]=s[name]
    for add in (-.0005,0,.0005,.001):
        f,_=run(m,z,'cost',buy=.0005+add,sell=.001+add)
        f['proxy']=passive.proxy;f['passive']=passive.net
        sensitivity.append(dict(model=name,buy=.0005+add,sell=.001+add,**summary(f)))
pd.DataFrame(rows).to_csv(R/'robust.csv',index=False)
pd.DataFrame(sensitivity).to_csv(R/'cost_sensitivity.csv',index=False)
close=pd.Series(m['bench'])
regime=np.where(close.pct_change(60).to_numpy()[sel][:-1]>=0,'up60','down60')
sub=base[base['mode']=='cost'].copy()
sub['regime']=np.tile(regime,len(sub)//len(regime))
sub['active']=sub.net-sub.passive
sub.groupby(['model','regime']).active.agg(['size','mean','std']).to_csv(R/'regime.csv')
