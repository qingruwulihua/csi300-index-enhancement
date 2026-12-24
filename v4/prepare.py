"""Create a dated panel. No outcome filter on the scoring universe."""
from pathlib import Path
import numpy as np,pandas as pd
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D
import qlib
root=Path(__file__).resolve().parents[1]
out=root/'data/v4'
q=root/'data/raw/qlib_cn_data'
def read(code,field):
    raw=np.fromfile(q/'features'/code.lower()/(field+'.day.bin'),dtype='<f4')
    v=np.full(len(cal),np.nan)
    start=int(raw[0]);v[start:start+len(raw)-1]=raw[1:]
    return v[sel]
def standard(x):
    g=x.groupby(level=0)
    med=g.transform('median')
    mad=(x-med).abs().groupby(level=0).transform('median')*7.413
    clipped=x.clip(med-mad,med+mad,axis=None).where(mad>0,x)
    g=clipped.groupby(level=0)
    return (clipped-g.transform('mean'))/g.transform('std').replace(0,np.nan)
if __name__=='__main__':
    cal=np.array((q/'calendars/day.txt').read_text().splitlines())
    sel=(cal>='2022-01-04')&(cal<='2026-11-27')
    dates=cal[sel]; nums=np.char.replace(dates,'-','').astype('i4')
    mem=pd.read_parquet(root/'data/raw/hs300_members_v2.parquet')
    mem['date']=mem.date.astype(str)
    m=mem.assign(active=True).pivot(index='date',columns='instrument',values='active').notna().loc[dates]
    codes=m.columns.to_numpy(dtype=str)
    quotes={f:np.stack([read(c,f) for c in codes],1) for f in ['open','close','amount']}
    np.savez_compressed(out/'market.npz',**quotes,member=m.values,dates=nums,codes=codes,bench=read('SH000300','close'))
    b=np.load(root/'data/processed/intraday_bars_tensor_v2.npz')
    t=np.searchsorted(dates,b['dates']);s=np.searchsorted(codes,b['instruments'])
    assert np.all(m.values[t,s]) and np.all(codes[s]==b['instruments']) and np.all(dates[t]==b['dates'])
    bars=b['bars'].transpose(0,2,1)
    idx=pd.MultiIndex.from_arrays([pd.to_datetime(dates[t]),codes[s]],names=['datetime','instrument'])
    assert idx.is_unique and idx.is_monotonic_increasing
    op=quotes['open']
    ends=np.minimum(t[:,None]+[2,4,6,11],len(nums))
    raw=np.r_[op,np.full_like(op[:1],np.nan)][ends,s[:,None]]/np.r_[op,np.full_like(op[:1],np.nan)][t+1,s,None]-1
    y=standard(pd.DataFrame(raw,index=idx)).to_numpy('f4')
    np.savez_compressed(out/'panel.npz',date=nums[t],stock=s.astype('i4'),day=t.astype('i4'),bars=bars.astype('f2'),y=y,end=np.r_[nums,99999999][ends])
    np.save(out/'raw.npy',raw)
    print(len(idx),np.nanpercentile(raw,[0,1,99,100]),np.nanpercentile(quotes['amount'],[5,50,95]),flush=True)
    qlib.init(provider_uri=str(q),region='cn',kernels=5)
    expr,cols=Alpha158DL.get_feature_config({'kbar':{},'price':{'windows':[0],'feature':['OPEN','HIGH','LOW','VWAP']},'rolling':{}})
    x=D.features(D.instruments('csi300_verified_v2'),expr,start_time=dates[0],end_time=dates[-1])
    x.columns=cols
    x=x.reorder_levels(idx.names).reindex(idx).replace([np.inf,-np.inf],np.nan)
    assert not x.isna().all(axis=1).any()
    x=pd.concat([standard(x.iloc[:,i:i+12]) for i in range(0,len(cols),12)],axis=1)
    np.savez_compressed(out/'daily.npz',x=x.to_numpy('f2'),date=nums[t],y=y,end=np.r_[nums,99999999][ends])
    print(x.shape)
