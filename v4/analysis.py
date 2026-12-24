"""Read predictions once, construct causal ensembles and paired forecast tests."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.stats import rankdata
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from stats_utils import newey_west_tstat,moving_block_bootstrap_ci
D=root/'data/v4';R=root/'reports/v4'
def test(a,b,scale=1):
    z=(a-b).dropna().to_numpy()*scale
    h=newey_west_tstat(z,10)
    boot=moving_block_bootstrap_ci(z,20,3000)
    return dict(n=len(z),delta=h['mean'],p=h['p_value'],low=h['ci95_low'],high=h['ci95_high'],boot_low=boot['ci95_low'],boot_high=boot['ci95_high'])
def holm(df):
    ordered=df.p.sort_values()
    df['holm']=np.minimum(1,(ordered*np.arange(len(df),0,-1)).cummax()).reindex(df.index)
    return df
def norm(x):
    return (x-np.nanmean(x,axis=1,keepdims=True))/np.nanstd(x,axis=1,keepdims=True)
def ic(x,y):
    a,b=norm(rankdata(np.where(np.isfinite(y),x,np.nan),axis=1,nan_policy='omit')),norm(rankdata(y,axis=1,nan_policy='omit'))
    return np.nanmean(a*b,1)
def build():
    p=np.load(D/'panel.npz'); market=np.load(D/'market.npz')
    days=market['dates'];start=np.searchsorted(days,20240101); dates=days[start:]
    sel=p['day']>=start
    def matrix(x):
        z=np.full((len(dates),len(market['codes'])),np.nan)
        z[p['day'][sel]-start,p['stock'][sel]]=x[sel]
        return z
    scores={}
    for f in ('trees','deep','residual'):
        with np.load(D/(f+'.npz')) as z:
            for k in z.files:
                assert z[k].shape==sel.shape and np.isfinite(z[k][sel]).all(),k
                scores[k]=norm(matrix(z[k]))
    scores['Daily']=np.mean([scores[k] for k in ['A1','A3','A5','A10']],0)
    scores['TCN']=np.mean([scores[k] for k in ['tcn1','tcn3','tcn5']],0)
    scores['Fusion']=.5*(scores['Daily']+scores['TCN'])
    raw=np.load(D/'raw.npy')
    labels=[matrix(raw[:,j]) for j in range(4)]
    # Portfolio/score filters never depend on returns. Walk-forward meta-features
    # use only 3-day outcomes observable by the preceding close.
    x=np.stack([scores[k] for k in ('A1','A3','A5','A10','Rank','cnn','TCN')],-1)
    y=matrix(p['y'][:,1]); valid=np.isfinite(y)
    X=np.where(valid[:,:,None],x,0);Y=np.nan_to_num(y)
    xtx=X.transpose(0,2,1)@X;xty=np.einsum('ijk,ij->ik',X,Y)
    cross=np.stack([ic(v[:-4],labels[1][:-4]) for v in x.transpose(2,0,1)],1)
    weights=[]
    for t,d in enumerate(dates):
        end=max(0,t-4);sl=slice(max(0,end-120),end)
        default=np.ones(7)/7
        if end<60: ws=[default]*3
        else:
            mu=cross[sl].mean(0)
            cov=np.cov(cross[sl].T)
            ws=[mu,np.linalg.solve(cov+.01*np.eye(7),mu),np.linalg.solve(xtx[sl].sum(0)+2000*np.eye(7),xty[sl].sum(0))]
        for name,w in zip(('ICmix','IRmix','Ridge'),ws):
            if name!='Ridge':w=np.maximum(w,0)
            w=w/np.abs(w).sum() if np.abs(w).sum()>1e-10 else default
            scores.setdefault(name,np.full_like(y,np.nan))[t]=x[t]@w
            weights.append([d,name,*w])
    pd.DataFrame(weights,columns=['date','model','A1','A3','A5','A10','Rank','cnn','TCN']).to_csv(R/'blend.csv',index=False)
    np.savez_compressed(D/'scores.npz',dates=dates,**{k:v.astype('f4') for k,v in scores.items()})
    rows=[]
    for k,v in scores.items():
        for h,r in zip([1,3,5,10],labels):
            yy=r[:-(h+1)];xx=v[:len(yy)]
            order=rankdata(-np.where(np.isfinite(yy),xx,np.nan),axis=1,nan_policy='omit',method='ordinal')
            excess=yy-np.nanmean(yy,axis=1,keepdims=True)
            row=pd.DataFrame(dict(date=dates[:len(yy)],model=k,h=h,ic=ic(xx,yy)))
            for lim in [30,60]:
                row['top'+str(lim)]=np.nanmean(np.where(order<=lim,excess,np.nan),1)*1e4
            row['bottom30']=np.nanmean(np.where(order>np.isfinite(yy).sum(1)[:,None]-30,excess,np.nan),1)*1e4
            relevance=np.floor((rankdata(yy,axis=1,nan_policy='omit')-1)*10/np.isfinite(yy).sum(1)[:,None])
            def dcg(o):return np.nansum(np.where(o<=30,(2**relevance-1)/np.log2(1+o),0),1)
            row['ndcg30']=dcg(order)/dcg(rankdata(-yy,axis=1,nan_policy='omit',method='ordinal'))
            rows.append(row)
    a=pd.concat(rows)
    a.to_csv(R/'alpha_daily.csv',index=False)
    a['year']=a.date//10000
    a.groupby(['h','model','year']).mean().drop(columns='date').to_csv(R/'alpha_year.csv')
    b=a[a.h==3]
    summ=b.groupby('model')[['ic','top30','top60','bottom30','ndcg30']].mean()
    summ['icir']=summ.ic/b.groupby('model').ic.std()
    summ.sort_values('ic',ascending=False).to_csv(R/'alpha.csv')
    print(summ.round(5))
    tests=[]
    for metric in ['ic','top30']:
        z=b.pivot(index='date',columns='model',values=metric)
        for base in ['A3','Daily','A1']:
            tests.append(holm(pd.DataFrame([dict(model=k,base=base,metric=metric,**test(z[k],z[base])) for k in z if k!=base])))
    pd.concat(tests).to_csv(R/'alpha_tests.csv',index=False)
if __name__=='__main__':build()
