"""Diagnose the overnight score separately from expected holding-period P&L."""
import numpy as np
import pandas as pd
import sys
from build import A,B,D,R,ROOT,groups
sys.path.insert(0,str(ROOT/'v5'))
from signals import data,standard
from panel import scale,design

def inputs():
    p,z,daily=data()
    a=np.load(D/'pred6.npz')
    assert a['names'].tolist()==['Full3','Full1','Day3','Base3']
    assert all(np.array_equal(a[k],p[k]) for k in ('date','stock'))
    assert np.all(a['audit'][:,3]<a['audit'][:,4])
    assert np.array_equal(np.isfinite(a['pred']).all(axis=1),p['date']>=20230101)
    return p,z,daily,np.column_stack([np.load(B/'tree5.npz')['pred'],np.load(B/'net5.npz')['pred']]),a['pred'],np.load(A/'raw.npy')[:,1]
def calculate(p,z,daily,previous,pred,real,stop=99999999):
    date=p['date'];idx=np.flatnonzero((date>=20230101)&(date<=stop))
    gs=[idx[g] for g in groups(date[idx])]
    days=np.array([date[g[0]] for g in gs])
    end=np.array([p['end'][g[0],3] for g in gs])
    assert np.all(np.diff(end)>=0) and np.all(days<end)
    residual=np.full((len(date),2),np.nan)
    arr={name:np.full(len(date),np.nan) for name in ('Night','NightOnly','Joint')}
    values=np.zeros((len(gs),2,2,2));xy=np.zeros((len(gs),2,2));keep=np.zeros((len(gs),2),bool)
    audit=[]
    for i,g in enumerate(gs):
        new=scale(pred[g].astype(float))
        night=.75*new[:,0]+.25*new[:,1]
        arr['Night'][g]=night
        # Project away the existing V5 base and the older OOF model forecasts.
        X=np.column_stack([design(z['style'][g],z['industry'][g]),standard(daily[g]),standard(previous[g])])
        Y=standard(np.column_stack([night,new[:,2]]))
        assert np.isfinite(X).all() and np.isfinite(Y).all()
        r=Y-X@np.linalg.lstsq(X,Y,rcond=None)[0]
        residual[g]=scale(r)
        assert abs(X.T@residual[g]).max()/len(g)<1e-7
        for j,ret in enumerate((z['raw'][g,3],real[g])):
            valid=np.isfinite(ret)
            if valid.sum()<100:continue
            y=ret[valid].copy();y=np.clip(y,*np.quantile(y,[.01,.99]));y-=y.mean()
            x=residual[g[valid]]
            values[i,j]=x.T@x/len(y);xy[i,j]=x.T@y/len(y);keep[i,j]=True
        if days[i]<20240101:continue
        b=np.searchsorted(end,days[i],side='left')
        for j,name in enumerate(['NightOnly','Joint']):
            pool=np.flatnonzero(keep[:b,j])[-240:]
            assert 200<=len(pool)<=240 and end[pool[-1]]<days[i]
            k=j+1
            mat=values[pool,j,:k,:k].mean(0)+.5*np.eye(k)
            co=np.linalg.solve(mat,xy[pool,j,:k].mean(0))
            arr[name][g]=np.clip(residual[g,:k]@co,-.001,.001)
            audit.append([days[i],name,days[pool[0]],end[pool[-1]],len(pool),co[0],co[1] if k==2 else 0])
    arr['NightResidual']=residual[:,0];arr['DayResidual']=residual[:,1]
    return arr,pd.DataFrame(audit,columns=['date','model','first','last_mature','n','night','day'])
def signals():
    args=inputs();p,z,daily,previous,pred,real=args
    old=np.load(B/'candidate_signals.npz');dates=old['dates']
    out,audit=calculate(*args)
    tested=p['date']>=20240101
    def grid(a):
        v=np.full_like(old['SlowOverlay'],np.nan)
        v[np.searchsorted(dates,p['date'][tested]),p['stock'][tested]]=a[tested]
        return v
    mapped={k:grid(x) for k,x in out.items()}
    for c in ('Joint','NightOnly'):
        tilt=mapped[c]
        sm=pd.DataFrame(tilt).ewm(span=5,adjust=False).mean().to_numpy()
        mapped[c+'Tilt']=np.where(np.isfinite(tilt),sm,np.nan)
        mapped[c]=old['SlowOverlay']+mapped[c+'Tilt']
    for j,k in enumerate(['Full3','Full1','Day3','Base3']):mapped[k]=grid(pred[:,j])
    for a in mapped.values():assert np.array_equal(np.isfinite(a),np.isfinite(old['SlowOverlay']))
    audit.to_csv(R/'rolling.csv.gz',index=False)
    np.savez_compressed(D/'signals6.npz',dates=dates,codes=old['codes'],**mapped)
    print('PASS:',len(audit),'rolling fits',len(dates),'dates',tested.sum(),'scores')
if __name__=='__main__':signals()
