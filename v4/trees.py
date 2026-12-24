"""Annual expanding-window regression and date-group LambdaRank."""
import numpy as np, pandas as pd, lightgbm as lgb,sys
from pathlib import Path
d=np.load('daily.npz')
x=d['x'].astype('f4'); y=d['y']; date=d['date']; end=d['end']
assert x.shape==(len(date),158) and np.all(np.diff(date)>=0)
smoke='--smoke' in sys.argv
out={}
for year in range(2023,2027):
    cut=year*10000
    test=date//10000==year
    if smoke:test &= date<=20230120
    for name,j in [('A3',1),('A1',0),('A5',2),('A10',3),('Rank',1)]:
        if year==2023 and name!='A3' and not smoke:continue
        tr=(end[:,j]<cut)&np.isfinite(y[:,j])
        if smoke:tr &= date<20220301
        assert date[tr].max()<end[tr,j].max()<date[test].min()
        ytr=y[tr,j]
        params=dict(n_estimators=3 if smoke else 220,learning_rate=.05,num_leaves=31,max_depth=6,
            min_child_samples=100,subsample=.8,subsample_freq=1,colsample_bytree=.8,
            reg_alpha=10,reg_lambda=50,n_jobs=6,verbosity=-1,force_col_wise=True,max_bin=127)
        kw={}
        if name=='Rank':
            group=np.unique(date[tr],return_counts=True)[1]
            ytr=np.minimum(9,(pd.Series(ytr).groupby(date[tr]).rank(pct=True)*10).astype(int))
            kw=dict(group=group)
            params.update(objective='lambdarank',lambdarank_truncation_level=40)
        cls=lgb.LGBMRanker if name=='Rank' else lgb.LGBMRegressor
        xt=x[test];train=x[tr]
        pred=[]
        for seed in [42,102]:
            model=cls(**params,random_state=seed).fit(train,ytr,**kw)
            pred.append(model.booster_.predict(xt,num_threads=6))
        p=np.mean(pred,axis=0)
        assert np.isfinite(p).all()
        out.setdefault(name,np.full(len(date),np.nan,'f4'))[test]=p
        print(year,name,tr.sum(),end[tr,j].max(),date[test].min(),p.std(),flush=True)
    if smoke:break
    np.savez_compressed('trees_%d.npz'%year,**out)
if not smoke:np.savez_compressed('trees.npz',**out)
