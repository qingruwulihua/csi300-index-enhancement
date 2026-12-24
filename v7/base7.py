"""Paths and exact row keys shared by the V7 research pipeline."""
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'data/v4';B=ROOT/'data/v5';C=ROOT/'data/v6';D=ROOT/'data/v7';R=ROOT/'reports/v7'
def rows():
    p=np.load(B/'panel5.npz')
    m=np.load(A/'market.npz')
    i=np.flatnonzero(p['day']<len(m['dates'])-1)
    t=p['day'][i];s=p['stock'][i];d=t+1
    assert (m['dates'][t]==p['date'][i]).all() and m['member'][t,s].all()
    return m,i,t,d,s
def snapshot():
    m,i,t,d,s=rows()
    a,b=(np.load(C/f) for f in ('b6.npz','x6.npz'))
    for v in (a,b):
        assert np.array_equal(v['date'][i],m['dates'][t]) and np.array_equal(v['stock'][i],s)
    x=np.column_stack([a['x'][i],b['x'][i]])
    assert x.shape==(len(i),251) and x.dtype=='uint8'
    np.savez_compressed(D/'prior7.npz',x=x,date=m['dates'][d],stock=s)
    print('Prior close features only',x.shape)
if __name__=='__main__':snapshot()
