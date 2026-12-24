"""Same decision calendar, benchmark, fees and forecasts for all portfolios."""
import numpy as np,pandas as pd
from analysis import D,R,holm,test
from portfolio import run
def market():
    m=dict(np.load(D/'market.npz'))
    b=pd.read_csv(D/'weights.csv')
    b['date']=b.date.str.replace('-','').astype(int)
    b['industry']=pd.factorize(b.industry)[0]
    for col,fill,key in [('weight',0,'base'),('industry',-1,'industry')]:
        a=b.pivot(index='date',columns='instrument',values=col).reindex(index=m['dates'],columns=m['codes'])
        assert np.array_equal(a.notna().to_numpy()[m['dates']>=20240101],m['member'][m['dates']>=20240101])
        m[key]=a.fillna(fill).to_numpy()
    assert np.allclose(m['base'][m['dates']>=20240101].sum(1),1)
    return m
def summary(df):
    z=df.net-df.benchmark
    nav=(1+z).cumprod()
    std=z.std()*np.sqrt(252)
    return dict(days=len(df),net=z.mean()*252,te=std,ir=z.mean()*252/std,
           dd=(nav/nav.cummax().clip(lower=1)-1).min(),turn=df.turnover.mean()*252,
           gross=(df.gross-df.benchmark).mean()*252,fees=df.fee.mean()*252,
           active=(df.net-df.passive).mean()*252,active_te=(df.net-df.passive).std()*np.sqrt(252),names=df.holdings.mean(),cash=df.cash.mean(),forecast_te=df.pred_te.mean(),
           relaxed=(df.turnover_relaxation>1e-7).sum(),max_live_name=df.close_name.max(),
           stress=(z-.0005*df.turnover).mean()*252,proxy_diff=(df.net-df.proxy).mean()*252)
def evaluate():
    m=market()
    p=dict(np.load(D/'scores.npz'))
    dt=p.pop('dates');sel=m['dates']>=20240101
    assert np.array_equal(dt,m['dates'][sel])
    price=pd.DataFrame(m['close']).ffill().to_numpy()[sel]
    ret=np.divide(price[1:],price[:-1],out=np.ones_like(price[1:]),where=(price[:-1]>0)&(price[1:]>0))-1
    proxy=(ret*m['base'][sel][:-1]).sum(1)
    dummy=np.full_like(m['open'],np.nan)
    dummy[sel]=0
    passive,_=run(m,dummy,'passive')
    passive['proxy']=proxy
    passive.to_csv(R/'passive.csv',index=False)
    tables=[];stats=[];yearly=[];hold={}
    for model,a in p.items():
        score=np.full_like(m['open'],np.nan)
        score[sel]=a
        for mode in ['top','buffer','risk','cost']:
            f,w=run(m,score,mode)
            assert np.array_equal(f.date,dt[1:]) and np.allclose(f.gross-f.fee,f.net)
            assert np.allclose(w.sum(1)+f.cash,1) and w.min()>=-1e-9
            if mode in ['risk','cost']:
                assert (f[['pred_te','target_beta','target_industry','target_name']].max().to_numpy()<=[.060001,.050001,.020001,.010001]).all()
            f['model']=model;f['mode']=mode;f['proxy']=proxy;f['passive']=passive.net
            tables.append(f)
            stats.append(dict(model=model,mode=mode,**summary(f)))
            for year,g in f.groupby(f.date//10000):yearly.append(dict(model=model,mode=mode,year=year,**summary(g)))
            if model in ('Fusion','A1','Daily','A3','TCN','ResCNN'):hold[model+'_'+mode]=w.astype('f4')
        print(model,flush=True)
    np.savez_compressed(D/'holdings.npz',date=dt[1:],codes=m['codes'],**hold)
    df=pd.concat(tables,ignore_index=True)
    df.to_csv(R/'portfolio_daily.csv.gz',index=False)
    pd.DataFrame(stats).to_csv(R/'portfolio.csv',index=False)
    pd.DataFrame(yearly).to_csv(R/'portfolio_year.csv',index=False)
    tests=[]
    for mode,f in df.groupby('mode'):
        z=f.pivot(index='date',columns='model',values='net')
        for base in ['A1','Daily','A3']:
            tests.append(holm(pd.DataFrame([dict(model=k,mode=mode,base=base,**test(z[k],z[base],252)) for k in z if k!=base])))
    pd.concat(tests).to_csv(R/'portfolio_tests.csv',index=False)
    variants=[]
    for model,f in df.groupby('model'):
        z=f.pivot(index='date',columns='mode',values='net')
        for x,y in [('cost','risk'),('buffer','top'),('cost','top')]:
            variants.append(dict(model=model,mode=x,base=y,**test(z[x],z[y],252)))
    holm(pd.DataFrame(variants)).to_csv(R/'strategy_tests.csv',index=False)
if __name__=='__main__':evaluate()
