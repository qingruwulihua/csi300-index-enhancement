"""Signal-day styles, split forward returns and strictly dated training targets."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data/v5';V=ROOT/'data/v4';R=ROOT/'reports/v5'
def scale(x):
    sd=np.nanstd(x,axis=0)
    return (x-np.nanmean(x,axis=0))/np.maximum(1e-10,sd)
def snapshots(m):
    paths=sorted([*V.glob('weights_raw/industry_*.csv'),*D.glob('industry/industry_*.csv')],key=lambda f:f.name)
    assert len(paths)==20,len(paths)
    lookup={}
    for f in paths:
        t=int(f.stem[-10:].replace('-',''))
        table=pd.read_csv(f)
        assert table.updateDate.str.replace('-','').astype(int).max()<=t
        lookup[t]=table.set_index('instrument').industry.reindex(m['codes']).fillna('unknown').to_numpy()
    q=np.array(sorted(lookup))
    ix=np.searchsorted(q,m['dates'],side='right')-1
    assert min(ix)>=0 and (q[ix]<=m['dates']).all()
    cats=np.vstack([lookup[k] for k in q])
    return np.unique(cats.astype(str),return_inverse=True)[1].reshape(cats.shape)[ix],q[ix]
def split_returns(m,t,s):
    op=np.pad(m['open'],((0,4),(0,0)),constant_values=np.nan)
    cl=np.pad(m['close'],((0,4),(0,0)),constant_values=np.nan)
    base=op[t+1,s]
    parts=[]
    for h in (1,3):
        j=t[:,None]+np.arange(1,h+1)
        first=op[j,s[:,None]];last=cl[j,s[:,None]]
        parts.extend([(last-first).sum(1)/base,(op[j+1,s[:,None]]-last).sum(1)/base])
    return np.column_stack(parts)
def controls(m,p,t,s):
    n=m['close'].shape
    rv=np.full(n,np.nan)
    rv[t,s]=np.sqrt(np.sum(p['bars'][:,:,0].astype('f4')**2,axis=1))
    rv5=pd.DataFrame(rv).rolling(5,min_periods=1).mean().to_numpy()
    c=pd.DataFrame(m['close'])
    ret=c.pct_change(fill_method=None)
    amt=pd.DataFrame(m['amount'])
    bench=pd.Series(m['bench']).pct_change(fill_method=None)
    beta=ret.rolling(60,min_periods=15).cov(bench).div(bench.rolling(60,min_periods=15).var(),axis=0)
    style=[rv5,ret.rolling(60,min_periods=4).std().to_numpy(),ret.rolling(20,min_periods=4).std().to_numpy(),
           ret.rolling(20,min_periods=4).sum().to_numpy(),np.log1p(amt.rolling(20,min_periods=1).mean().to_numpy()),beta.to_numpy()]
    return np.column_stack([v[t,s] for v in style])
def design(style,industry):
    x=style.copy()
    for j,col in enumerate(x.T):
        ok=np.isfinite(col)
        col[~ok]=np.median(col[ok]) if ok.any() else 0
    g=np.unique(industry,return_inverse=True)[1]
    return np.column_stack((np.eye(g.max()+1)[g],scale(x).clip(-3,3)))
def build():
    m=dict(np.load(V/'market.npz'));p=dict(np.load(V/'panel.npz'))
    t,s=p['day'],p['stock']; dates=m['dates'];ind,asof=snapshots(m)
    assert (p['date']==dates[t]).all() and m['member'][t,s].all()
    style=controls(m,p,t,s); raw=split_returns(m,t,s)
    end=np.r_[dates,99999999][np.minimum(t[:,None]+[1,2,3,4],len(dates))]
    old=np.load(V/'raw.npy')
    for h in range(2):
        total=raw[:,2*h]+raw[:,2*h+1];ok=np.isfinite(total)
        assert np.allclose(total[ok],old[ok,h],atol=1e-10)
    y=np.full_like(raw,np.nan)
    groups=np.split(np.arange(len(t)),np.flatnonzero(np.diff(t))+1)
    for rows in groups:
        X=design(style[rows],ind[t[rows],s[rows]])
        for j in range(4):
            keep=np.isfinite(raw[rows,j])
            if keep.sum()<100:continue
            u=raw[rows[keep],j]
            med=np.median(u);band=5*1.4826*np.median(abs(u-med))
            u=u.clip(med-band,med+band)
            a=X[keep]
            y[rows[keep],j]=scale(u-a@np.linalg.lstsq(a,u,rcond=None)[0])
    assert np.all(end[np.isfinite(y)]<99999999)
    np.savez_compressed(D/'targets.npz',raw=raw,style=style,industry=ind[t,s],asof=asof)
    np.savez_compressed(D/'panel5.npz',date=dates[t],day=t,stock=s,bars=p['bars'],y=y.astype('f4'),end=end)
    print('stocks',len(m['codes']),'rows',len(t),'valid',np.isfinite(y).sum(0),'reconciled with V4')
if __name__=='__main__':build()
