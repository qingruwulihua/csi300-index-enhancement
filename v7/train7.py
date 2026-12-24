"""Annual, strictly mature cross-sectional residual holding-return forecast on the Colab CPU."""
from pathlib import Path
import time,sys,hashlib,os
import numpy as np
import lightgbm as lgb

SPECS=[('H1',0,True),('H5',1,True),('H10',2,True),('Prior5',1,False)]
def run(smoke=False):
    h=hashlib.sha256()
    for fn in ['prior7.npz','panel7.npz',__file__]:
        h.update(Path(fn).read_bytes())
    h.update(f'{np.__version__}-{lgb.__version__}'.encode())
    key=h.hexdigest()
    print('versions',np.__version__,lgb.__version__,os.cpu_count(),'fingerprint',key)
    a=np.load('prior7.npz');b=np.load('panel7.npz')
    date,stock,end,y=(b[k] for k in ('date','stock','end','y'))
    assert all(np.array_equal(a[k],b[k]) for k in ('date','stock'))
    assert np.all(np.diff(date.astype('int64')*1000+stock)>0)
    x=np.column_stack((a['x'],b['x'])).astype('f4')
    x[x==0]=np.nan
    assert x.shape[0]==len(date) and x.shape[1]>251 and np.isfinite(x).any(1).all()
    threads=min(os.cpu_count() or 2,8)
    params=dict(objective='regression',learning_rate=.045,num_leaves=15,max_depth=5,
          min_data_in_leaf=220,bagging_fraction=.8,bagging_freq=1,feature_fraction=.75,
          lambda_l1=8.,lambda_l2=60.,max_bin=63,verbosity=-1,
          deterministic=True,force_col_wise=True,num_threads=threads)
    pred=np.full((len(date),len(SPECS)),np.nan,'f4')
    gain=np.zeros((4,len(SPECS),x.shape[1]))
    audit=[]
    for year in (range(2023,2024) if smoke else range(2023,2027)):
        first=year*10000+101
        test=(date//10000==year)
        if smoke:test &= date<=np.unique(date[test])[4]
        for j,(name,label,full) in enumerate(SPECS):
            train=(end[:,label]<first)&np.isfinite(y[:,label])&(date<first)
            if smoke:train &= date<20220301
            assert np.all(date[train]<end[train,label]) and end[train,label].max()<first<=date[test].min()
            info=[year,j,int(train.sum()),int(end[train,label].max()),int(date[test].min()),int(test.sum())]
            audit.append(info)
            n=x.shape[1] if full else 251
            cache=Path(f'fit{year}_{name}.npz')
            t=time.time()
            if not smoke and cache.exists():
                z=np.load(cache)
                assert z['key'].item()==key and np.array_equal(z['info'],info)
                pred[test,j]=z['scores'];gain[year-2023,j,:n]=z['gain']
                print('restored',cache,info,flush=True)
                continue
            data=lgb.Dataset(x[train,:n],label=y[train,label],params={'max_bin':63,'feature_pre_filter':False})
            scores=[];gs=[]
            for seed in ([42] if smoke else [42,102]):
                fit=lgb.train(dict(params,seed=seed,feature_pre_filter=False),data,num_boost_round=4 if smoke else 180)
                scores.append(fit.predict(x[test,:n],num_threads=threads))
                gs.append(fit.feature_importance('gain'))
            pred[test,j]=np.mean(scores,axis=0)
            gain[year-2023,j,:n]=np.mean(gs,axis=0)
            assert np.isfinite(pred[test,j]).all() and pred[test,j].std()>0
            if not smoke:
                tmp=cache.with_suffix('.part.npz')
                np.savez_compressed(tmp,key=key,info=info,scores=pred[test,j],gain=gain[year-2023,j,:n])
                tmp.replace(cache)
            print(name,info,'seconds',round(time.time()-t,2),flush=True)
    if not smoke:
        assert np.array_equal(np.isfinite(pred),np.repeat((date>=20230101)[:,None],4,1))
        np.savez_compressed('pred7.npz',key=key,pred=pred,gain=gain,date=date,stock=stock,
                           names=[v[0] for v in SPECS],audit=np.array(audit))
    print('PASS', 'smoke' if smoke else 'pred7.npz',flush=True)
if __name__=='__main__':run('--smoke' in sys.argv)
