"""Cross-sectional quantization, without attaching raw market data to training rows."""
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'data/v4'; B=ROOT/'data/v5'; D=ROOT/'data/v6'; R=ROOT/'reports/v6'
def groups(d):
    return np.split(np.arange(len(d)),np.flatnonzero(np.diff(d))+1)
def percent(x):
    n=np.isfinite(x).sum(axis=0)
    return (rankdata(x,axis=0,nan_policy='omit')-.5)/np.maximum(n,1)
def quant(x):
    return np.where(np.isfinite(x),1+np.floor(254*percent(x)),0).astype('u1')
def base():
    p=np.load(B/'panel5.npz');z=np.load(B/'targets.npz')
    a=np.load(A/'daily.npz');b=np.load(B/'feat5.npz')
    d=p['date'];s=p['stock'];ends=p['end'][:,[3,1,2]]
    assert np.array_equal(a['date'],d) and np.array_equal(b['date'],d) and np.array_equal(b['stock'],s)
    x=np.column_stack([a['x'],b['x'],z['style']]).astype('f4')
    raw=z['raw'][:,[3,1,2]]
    y=np.full_like(raw,np.nan,dtype='f4')
    xx=np.empty_like(x,dtype='u1')
    for g in groups(d):
        xx[g]=quant(x[g])
        y[g]=(percent(raw[g])-.5)*np.sqrt(12)
    assert np.array_equal(np.isfinite(y),np.isfinite(raw)) and (ends[np.isfinite(y)]<99999999).all()
    np.savez_compressed(D/'b6.npz',x=xx,date=d,stock=s,end=ends,y=y)
    print('base',xx.shape,np.isfinite(y).sum(0),flush=True)
def extra():
    b=np.load(D/'b6.npz');f=np.load(D/'night_features.npz')
    for k in ['date','stock']:assert np.array_equal(b[k],f[k])
    x=f['x'];assert np.isfinite(x).any(0).all() and not np.isinf(x).any()
    z=np.empty_like(x,dtype='u1')
    for g in groups(b['date']):z[g]=quant(x[g])
    np.savez_compressed(D/'x6.npz',x=z,date=b['date'],stock=b['stock'])
    print('increment',z.shape,flush=True)
if __name__=='__main__':
    import sys
    if '--extra' not in sys.argv:base()
    if '--base' not in sys.argv:extra()
