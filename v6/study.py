"""Paired forecast, portfolio and execution accounting on a common calendar."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from portfolio6 import R,B,D,ROOT,NAMES,CASES,read
from build import A
from analysis import test,holm

def spearman(x,y):
    good=np.isfinite(x)&np.isfinite(y)
    def standardized(z):
        z=rankdata(np.where(good,z,np.nan),axis=1,nan_policy='omit')
        return (z-np.nanmean(z,axis=1,keepdims=True))/np.nanstd(z,axis=1,keepdims=True)
    return np.nanmean(standardized(x)*standardized(y),axis=1)

def forecast():
    l=np.load(B/'legs.npz');o=np.load(B/'scores.npz');v=np.load(B/'candidate_signals.npz')
    s=np.load(D/'signals6.npz');p=np.load(B/'panel5.npz')
    dates=s['dates'];assert np.array_equal(dates,o['dates'])
    daily=dict();scores={k:o[k] for k in ['Fusion','RV5','Low60','Daily']}
    scores.update(V5=v['SlowOverlay'],Split=l['Split'][:,:,3])
    scores.update({k:s[k] for k in ['Base3','Full3','Full1','Night','Day3','NightResidual','Joint','NightOnly']})
    total=np.full_like(scores['V5'],np.nan)
    sel=p['date']>=20240101
    total[np.searchsorted(dates,p['date'][sel]),p['stock'][sel]]=np.load(A/'raw.npy')[sel,1]
    leg=l['raw'];goals={'night3':leg[:-4,:,3],'day3':leg[:-3,:,2],'total':total[:-4],'night1':leg[:-2,:,1]}
    for goal,y in goals.items():
        for name,x in scores.items():
            if name=='Split':
                x={'night3':l['Split'][:,:,3],'night1':l['Split'][:,:,1],'day3':l['Split'][:,:,2],'total':o['Split']}[goal]
            x=x[:len(y)]
            assert not np.any(np.isfinite(y)&~np.isfinite(x))
            rank=rankdata(-x,axis=1,nan_policy='omit',method='ordinal')
            z=y-np.nanmean(y,axis=1,keepdims=True)
            rows=pd.DataFrame(dict(date=dates[:len(y)],ic=spearman(x,y),
               top30_bp=np.nanmean(np.where(rank<=30,z,np.nan),axis=1)*1e4,
               missed=((rank<=30)&~np.isfinite(y)).sum(axis=1),n=np.isfinite(y).sum(axis=1)))
            daily[goal,name]=rows.assign(metric=goal,model=name)
    full=pd.concat(daily.values(),ignore_index=True)
    full.to_csv(R/'alpha_daily.csv.gz',index=False)
    full['year']=full.date//10000
    for g,fn in [(['metric','model'],'alpha'),(['metric','model','year'],'alpha_year')]:
        full.groupby(g).agg(ic=('ic','mean'),days=('ic','size'),top30_bp=('top30_bp','mean'),missed=('missed','sum')).to_csv(R/f'{fn}.csv')
    results=[]
    for goal,a,b in [('night3','Night',k) for k in ['Fusion','Split','V5','RV5','Low60','Daily','Full3','Base3']]+[
              ('night3','Full3','Base3'),('total','Joint','V5'),('total','NightOnly','V5'),('night1','Full1','Split'),('day3','Day3','Split')]:
        for value in ['ic','top30_bp']:
            results.append(dict(metric=goal,value=value,model=a,base=b,**test(daily[goal,a][value],daily[goal,b][value])))
    df=holm(pd.DataFrame(results)); df.to_csv(R/'alpha_tests.csv',index=False)
    primary=df.query("metric=='night3' & value=='ic' & base=='Fusion' & model=='Night'").iloc[0].to_dict()
    return primary

def summary(f,p):
    x=f.net-p.net
    ratio=f.nav/p.nav
    risk=x.std()*np.sqrt(252)
    return dict(days=len(f),net=x.mean()*252,te=risk,ir=x.mean()*252/risk if risk>0 else None,
             turnover=f.turnover.mean()*252,cash=f.cash.mean(),fees=f.fee.mean()*252,
             dd=(ratio/ratio.cummax().clip(lower=1)-1).min(),cumulative=ratio.iloc[-1]-1,
             name_gt1=(f.live_name>.010001).sum(),sector_gt2=(f.live_sector>.020001).sum(),
             beta_gt005=(f.live_beta>.050001).sum(),blocked=f.blocked.sum(),holdings=f.holdings.mean(),
             cash_sensitivity=(x-(p.cash-f.cash).shift(fill_value=0)*p['index']).mean()*252)
def portfolio():
    rows=[];annual=[];tests=[];attrib=[];all_daily=[]
    for case in CASES:
        fs={k:read(case,k) for k in NAMES if k!='NightOnly' or case=='guard'}
        p=fs['Passive']
        for k,f in fs.items():
            assert np.array_equal(f.date,p.date) and len(f)==702
            assert np.allclose(f.gross-f.fee,f.net,atol=1e-10,rtol=0)
            assert np.allclose(f.nav,CASES[case][0]*(1+f.net).cumprod())
            assert np.allclose(f.gross,f.overnight+f.intraday+f.timing+f.action,atol=1e-9)
            assert (f.cash>=-1e-9).all()
            rows.append(dict(case=case,model=k,**summary(f,p)))
            for year,g in f.groupby(f.date//10000):
                active=g.net-p.net.loc[g.index]
                annual.append(dict(case=case,model=k,year=year,days=len(g),net=active.mean()*252,turnover=g.turnover.mean()*252))
            all_daily.append(f.assign(case=case,model=k,active=f.net-p.net,delta_v5=f.net-fs['V5'].net))
        for k,b in [('Joint_dynamic','V5'),('Joint_dynamic','V5_dynamic'),('Joint_dynamic','Joint'),
                    ('V5_dynamic','V5'),('Joint','V5'),('Joint_dynamic','Passive'),('Joint_dynamic','SlowRV')]+(
                    [('NightOnly','V5'),('Joint','NightOnly')] if case=='guard' else []):
            f,base=fs[k],fs[b]
            tests.append(dict(case=case,model=k,base=b,**test(f.net,base.net,252)))
            for year,idx in [('all',f.index),*f.groupby(f.date//10000).groups.items()]:
                gaps={c:(f[c].loc[idx]-base[c].loc[idx]).mean()*252 for c in
                  ['overnight','intraday','timing','action','gross','fee','net','turnover']}
                assert abs(gaps['gross']-gaps['fee']-gaps['net'])<1e-9
                attrib.append(dict(case=case,model=k,base=b,year=year,**gaps))
    pd.DataFrame(rows).to_csv(R/'portfolio.csv',index=False)
    pd.DataFrame(annual).to_csv(R/'portfolio_year.csv',index=False)
    pd.concat(all_daily,ignore_index=True).to_csv(R/'portfolio_daily.csv.gz',index=False)
    pd.DataFrame(attrib).to_csv(R/'attribution.csv',index=False)
    df=holm(pd.DataFrame(tests));df.to_csv(R/'portfolio_tests.csv',index=False)
    return df.query("case=='guard' & model=='Joint_dynamic' & base=='V5'").iloc[0].to_dict()

if __name__=='__main__':
    forecast_test=forecast()
    net=portfolio()
    net.update(metric='portfolio',value='net_annual')
    result=holm(pd.DataFrame([forecast_test,net]).drop(columns=['holm']))
    result.to_csv(R/'primary.csv',index=False)
    print(result.to_string(index=False))
