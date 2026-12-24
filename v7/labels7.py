"""Day d 09:40 inputs, entry d 09:50-10:15 and exit d+h 09:45-09:50."""
import sys
import numpy as np
from scipy.stats import rankdata
from base7 import ROOT,B,D,rows
sys.path.insert(0,str(ROOT/'v5'))
from panel import design
HORIZONS=np.array([1,5,10])
def groups(x):
    return np.split(np.arange(len(x)),np.flatnonzero(np.diff(x))+1)
def make():
    m,i,t,d,s=rows();dates=m['dates']
    w=np.load(D/'windows.npz');f=np.load(D/'morning.npz')
    e=np.load(B/'execution.npz');z=np.load(B/'targets.npz')
    for item in [w,f,e]:
        for k in ('dates','codes'):assert np.array_equal(item[k],m[k])
    # Adjustment factors here are used for realized labels, never raw-price signals.
    u=f['x'][d,s].astype('f8')
    ready=f['ready'][d,s]
    entry=(w['buy_price']*e['factor'])[d,s]
    exitp=w['sell_price']*e['factor']
    future=d[:,None]+HORIZONS
    j=future.clip(max=len(dates))
    end=np.r_[dates,99999999][j]
    sell=np.vstack([exitp,np.full(len(m['codes']),np.nan)])[j,s[:,None]]
    ret=sell/entry[:,None]-1
    assert (end>dates[d,None]).all() and np.all(end[np.isfinite(ret)]<99999999)
    x=np.zeros(u.shape,dtype='u1')
    y=np.full(ret.shape,np.nan,'f4')
    industry=z['industry'][i]; style=z['style'][i]
    for g in groups(d):
        r=rankdata(u[g],axis=0,nan_policy='omit')
        freq=np.maximum(1,np.isfinite(r).sum(0))
        x[g]=np.where(np.isfinite(r),1+np.floor(254*(r-.5)/freq),0).astype('u1')
        X=design(style[g],industry[g])
        for a in range(len(HORIZONS)):
            ok=np.isfinite(ret[g,a])&ready[g]
            if ok.sum()<120:continue
            yy=ret[g[ok],a]
            yy=yy.clip(*np.quantile(yy,[.01,.99]))
            r=yy-X[ok]@np.linalg.lstsq(X[ok],yy,rcond=None)[0]
            # Robust magnitudes plus ordinal information in a common scale.
            q=((rankdata(r)-.5)/len(r)-.5)*np.sqrt(12)
            y[g[ok],a]=.5*q+.5*np.clip(r/max(1e-8,r.std()),-3,3)
    assert np.array_equal((x>0).any(axis=1),ready)
    np.savez_compressed(D/'panel7.npz',date=dates[d],stock=s,end=end,x=x,y=y)
    np.savez_compressed(D/'realized.npz',ret=ret,entry=entry,ready=ready,day=d)
    print('rows',len(i),'prior visits',t.min(),t.max(),'gate',ready.sum(),'available targets',np.isfinite(y).sum(0),'N',x.shape,flush=True)
if __name__=='__main__':make()
