"""Rebuild legacy CNN residuals from annual OOF A3 with nested maturity masks."""
import numpy as np,pandas as pd,lightgbm as lgb
from colab_train_cnn1d import fit_and_predict_5seed
panel=np.load('panel.npz'); date=panel['date']; y=panel['y'][:,1]; end=panel['end'][:,1]
bars=panel['bars'].transpose(0,2,1)
a=np.load('trees.npz')['A3']
rank=pd.Series(a).groupby(date).rank(pct=True).to_numpy('f4')
r=y-a
out={k:np.full_like(a,np.nan) for k in ['Cal','ResCNN','Cond']}
features=np.load('fac.npy')
for yr in (2024,2025,2026):
    test=date//10000==yr
    history=np.isfinite(r)&(end<yr*10000)
    ds=np.unique(date[history])
    split=ds[int(.8*len(ds))]
    tr=history&(end<split)
    va=history&(date>=split)
    assert end[tr].max()<date[va].min() and end[va].max()<date[test].min()
    print(yr,tr.sum(),va.sum(),end[tr].max(),split,end[va].max(),date[test].min(),flush=True)
    for name,x in [('Cal',rank[:,None]),('Cond',np.column_stack((features,rank)))]:
        preds=[]
        for seed in [42,102]:
            model=lgb.LGBMRegressor(n_estimators=150,num_leaves=7,max_depth=3,min_child_samples=300,reg_alpha=20,reg_lambda=100,learning_rate=.03,subsample=.8,subsample_freq=1,colsample_bytree=.8,n_jobs=4,verbosity=-1,random_state=seed).fit(x[history],r[history])
            preds.append(model.booster_.predict(x[test],num_threads=4))
        out[name][test]=a[test]+.75*np.mean(preds,0)
    pred,logs=fit_and_predict_5seed(bars,rank,r,tr,va,test,epochs=12,seeds=[42,102])
    out['ResCNN'][test]=a[test]+.75*pred
    print(logs,flush=True)
    np.savez_compressed('residual_%d.npz'%yr,**out)
np.savez_compressed('residual.npz',**out)
