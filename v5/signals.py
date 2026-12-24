"""Walk-forward calibration. Only realised observations enter the rolling sums."""
import numpy as np
import pandas as pd
from panel import D,V,R,scale,design
from scipy.stats import rankdata
def standard(x):
    return scale(scale(x).clip(-3,3))
def data():
    p=dict(np.load(D/'panel5.npz')); target=dict(np.load(D/'targets.npz'))
    old=dict(np.load(V/'trees.npz'));early=dict(np.load(D/'fill23.npz'))
    for k,v in early.items():
        assert np.isfinite(v[p['date'][:len(v)]>=20230101]).all()
        old[k][:len(v)]=v
    x=np.column_stack([old[k] for k in ('A1','A3','A5','A10')])
    return p,target,x

def forecast(p,target,x,tree,net,until=99999999,subset=False):
    d=p['date'];end=p['end'];raw=target['raw'];style=target['style']
    # Work on full-market row keys; prediction never uses today's outcome.
    ix=np.flatnonzero((d>=20230101)&(d<=until))
    groups=np.split(ix,np.flatnonzero(np.diff(d[ix]))+1)
    dates=np.array([d[g[0]] for g in groups])
    labels=np.array([end[g[0]] for g in groups])
    assert np.all(np.diff(labels,axis=0)>=0) and (labels>dates[:,None]).all()
    n=len(dates);sd=np.full((len(d),3),np.nan)
    base=np.full((len(d),4),np.nan)
    extra=np.full((len(d),4,2),np.nan)
    for g in groups:
        zz=scale(x[g]);daily=zz.mean(1)
        low=scale(-style[g,:2])
        assert np.isfinite(low).all() and np.isfinite(zz).all()
        sd[g]=np.column_stack([daily,.5*(daily+low[:,0]),.5*(daily+low[:,1])])
        base[g]=standard(np.column_stack((daily,zz[:,0],low)))
        X=np.column_stack([design(style[g],target['industry'][g]),base[g]])
        z=standard(np.column_stack([tree[g],net[g]]))
        u=standard(z-X@np.linalg.lstsq(X,z,rcond=None)[0])
        extra[g]=np.stack([u[:,:4],u[:,4:]],-1)
    specs={'Control':[0,1,2,3],'Tree':[0,1,2,3,4],'Net':[0,1,2,3,5],'Split':[0,1,2,3,4,5]}
    out={k:np.full_like(raw,np.nan) for k in specs}
    logs=[]
    for j in range(4):
        X=np.column_stack([base,extra[:,j]])
        xx=np.zeros((n,6,6));xy=np.zeros((n,6))
        for i,g in enumerate(groups):
            valid=np.isfinite(raw[g,j])
            if valid.sum()<100:continue
            yy=raw[g[valid],j]
            # Robust, demeaned returns in native units, not IC scores.
            yy=yy.clip(*np.quantile(yy,[.01,.99]));yy-=yy.mean()
            xx[i]=X[g[valid]].T@X[g[valid]]/len(yy)
            xy[i]=X[g[valid]].T@yy/len(yy)
        for i,g in enumerate(groups):
            if dates[i]<20240101:continue
            b=np.searchsorted(labels[:,j],dates[i],side='left');a=b-120
            assert a>=0 and labels[b-1,j]<dates[i] and b<=i
            A=xx[a:b].mean(0)+.30*np.eye(6)
            B=xy[a:b].mean(0)
            for name,cols in specs.items():
                co=np.linalg.solve(A[np.ix_(cols,cols)],B[cols])
                out[name][g,j]=X[g][:,cols]@co
                logs.append([dates[i],name,j,dates[a],labels[b-1,j],*np.bincount(cols,weights=co,minlength=6)])
    return sd,out,pd.DataFrame(logs,columns=['date','model','leg','from_signal','last_end','daily','short','rv5','low60','tree','net'])
def main():
    p,t,x=data();tree=np.load(D/'tree5.npz');net=np.load(D/'net5.npz')
    for k in ('date','stock'):assert np.array_equal(p[k],tree[k])
    assert (tree['audit'][:,3]<tree['audit'][:,4]).all()
    sd,out,logs=forecast(p,t,x,tree['pred'],net['pred'])
    logs.to_csv(R/'calibration.csv.gz',index=False)
    m=np.load(V/'market.npz');dates=m['dates'];start=np.searchsorted(dates,20240101)
    def grid(v):
        z=np.full((*m['open'].shape,*v.shape[1:]),np.nan)
        z[p['day'],p['stock']]=v
        return z[start:]
    old=np.load(V/'scores.npz')
    assert np.array_equal(dates[start:],old['dates'])
    scores={k:grid(sd[:,i]) for i,k in enumerate(['Daily','RV5','Low60'])}
    assert np.allclose(scores['Daily'],old['Daily'],atol=2e-6,equal_nan=True)
    scores.update(A1=old['A1'],Fusion=old['Fusion'])
    mask=np.isfinite(scores['Daily'])
    for k,v in out.items():
        q=grid(v)
        assert np.all(np.isfinite(q)==mask[:,:,None])
        scores[k]=q[:,:,2]+q[:,:,3]
    np.savez_compressed(D/'scores.npz',dates=dates[start:],**scores)
    np.savez_compressed(D/'legs.npz',raw=grid(t['raw']),**{k:grid(v) for k,v in out.items()})
    print('signals',list(scores),'dates',dates[start],dates[-1], 'stocks',mask.sum(),'last maturity checked',len(logs))
if __name__=='__main__':main()
