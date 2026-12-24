"""Orthogonalize the holding-period forecasts before adding them to the V6 anchor."""
import numpy as np
import pandas as pd
import sys
from base7 import ROOT,B,C,D,R,rows
from labels7 import groups
from panel import design,scale

def inputs():
    m,i,t,d,s=rows();q=np.load(D/'pred7.npz');u=np.load(D/'morning.npz')
    assert np.array_equal(q['date'],m['dates'][d]) and np.array_equal(q['stock'],s)
    assert q['names'].tolist()==['H1','H5','H10','Prior5']
    a=np.load(C/'signals6.npz')
    assert np.array_equal(a['dates'][1:],m['dates'][m['dates']>=20240103])
    z=np.load(B/'targets.npz')
    old=np.full(m['open'].shape,np.nan)
    old[m['dates']>=20240103]=a['NightOnly'][:-1]
    gate=u['ready'][d,s]
    assert np.array_equal(np.isfinite(old[d,s]),m['dates'][d]>=20240103)
    return m['dates'],d,s,gate,old,z['style'][i],z['industry'][i],q['pred'].astype(float)
def compute(dates,d,s,ready,old,style,sector,pred,stop=99999999):
    # Warm-up rows before 2024 use the style and sector controls without the unavailable V6 anchor.
    used=(dates[d]>=20230101)&(dates[d]<=stop)&ready
    ix=np.flatnonzero(used)
    assert np.isfinite(pred[ix]).all()
    raw=np.full((*old.shape,3),np.nan)
    for g0 in groups(d[ix]):
        g=ix[g0];j=d[g[0]];v=scale(pred[g]).clip(-3,3)
        anchor=old[j,s[g]]
        controls=design(style[g],sector[g])
        if dates[j]>=20240103:
            assert np.isfinite(anchor).all()
            controls=np.column_stack([controls,scale(anchor)])
        pair=np.column_stack([v[:,:3]@np.array([.2,.4,.4]),v[:,3],v[:,1]])
        innov=pair-controls@np.linalg.lstsq(controls,pair,rcond=None)[0]
        raw[j,s[g]]=scale(innov).clip(-2,2)
    a=(dates>=20240103)&(dates<=stop)
    out={'Shift':old[a]}
    for j,key in enumerate(['Main','Prior5','Open5']):
        x=raw[:,:,j]
        sm=pd.DataFrame(x).ewm(span=5,adjust=False).mean().to_numpy()
        sm=np.where(np.isfinite(x),sm,0)
        out[key]=old[a]+.0008*sm[a]
        if j==0:
            out['Fast']=old[a]+.0008*np.nan_to_num(x[a])
            out['NewOnly']=np.where(np.isfinite(old[a]),.0015*sm[a],np.nan)
            out['Tilt']=np.where(np.isfinite(old[a]),.0008*sm[a],np.nan)
    for k,v in out.items():
        assert np.array_equal(np.isfinite(v),np.isfinite(old[a])),k
    assert np.nanmax(abs(out['Tilt']))<=.0016000001
    return out
if __name__=='__main__':
    args=inputs();out=compute(*args)
    dates=args[0];idx=dates>=20240103
    np.savez_compressed(D/'signals7.npz',date=dates[idx],codes=np.load(C/'signals6.npz')['codes'],**out)
    print('PASS',sum(idx),'sessions',np.isfinite(out['Main']).sum(),'eligible signals, tilt standard deviation in bp',round(np.nanstd(out['Tilt'])*1e4,3))
