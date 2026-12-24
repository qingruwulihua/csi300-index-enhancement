"""Annualized arithmetic paired excess. Every candidate is aligned to its own passive."""
import numpy as np
import pandas as pd
import json,sys
from base7 import D,R,B,ROOT,C
from replay import CASES,PROFILES,read
from analysis import test,holm
from stats_utils import newey_west_tstat,moving_block_bootstrap_ci
from study import spearman
from labels7 import HORIZONS
def paired(g,name,case='guard'):
    h=newey_west_tstat(g*252,10);b=moving_block_bootstrap_ci(g*252,20,3000)
    return dict(case=case,name=name,n=h['n'],delta=h['mean'],t_stat=h['t_stat'],p=h['p_value'],
          low=h['ci95_low'],high=h['ci95_high'],boot_low=b['ci95_low'],boot_high=b['ci95_high'])
def summary(g):
    z=g.active;te=z.std()*252**.5;v=(1+g.net).cumprod()/(1+g.ref).cumprod()
    x=dict(days=len(z),active=z.mean()*252,te=te,ir=z.mean()*252/te if te>0 else np.nan,
           gross=g.extra_gross.mean()*252,fees=g.extra_fee.mean()*252,
           dd=(v/v.cummax().clip(lower=1)-1).min(),relative=v.iloc[-1]-1,turn=g.turnover.mean()*252,
           invested=1-g.cash.mean(),names=g.holdings.mean(),nav_end=g.nav.iloc[-1],
           name_days=(g.live_name>.010001).sum(),industry_days=(g.live_sector>.020001).sum(),
           beta_days=(g.live_beta>.050001).sum(),adjusted=(z-g.cash_effect).mean()*252,
           late_fill=g.blocked.sum(),soft_days=g.relaxed.sum())
    for c in ['overnight','intraday','timing','action']:
        x[c]=g['extra_'+c].mean()*252
    assert abs(x['active']-x['gross']+x['fees'])<1e-9
    return x
def frame(case,k):
    f=read(case,k)
    b=read(case, k+'Passive' if k in ['Early','Late'] else 'Passive')
    assert len(f)==702 and np.array_equal(f.date,b.date) and f.date.is_unique and f.date.is_monotonic_increasing
    assert np.allclose(f.nav,CASES[case][0]*(1+f.net).cumprod(),rtol=1e-10) and (f.cash>=-1e-9).all()
    assert np.allclose(f.net,f.overnight+f.intraday+f.timing+f.action-f.fee,atol=1e-10)
    f['active']=f.net-b.net;f['ref']=b.net
    f['cash_effect']=(b.cash-f.cash).shift(fill_value=0)*f['index']
    for c in ['overnight','intraday','timing','action','gross','fee']:f['extra_'+c]=f[c]-b[c]
    f['model']=k;f['case']=case
    return f
def forecast():
    s=np.load(D/'signals7.npz');a=np.load(D/'pred7.npz');z=np.load(D/'realized.npz')
    sel=a['date']>=20240103
    assert np.array_equal(s['date'],np.unique(a['date'][sel]))
    i=np.searchsorted(s['date'],a['date'][sel]);j=a['stock'][sel]
    def grid(v):
        x=np.full_like(s['Shift'],np.nan);x[i,j]=v[sel]
        return x
    scores={k:s[k] for k in ['Shift','Main','Tilt','Open5','Prior5','Fast']}
    for v,k in enumerate(a['names']):
        scores['LGB_'+k]=grid(a['pred'][:,v])
    ok=grid(z['ready'])==1
    rec=[];tests=[]
    for pos,h in enumerate(HORIZONS):
        y=grid(z['ret'][:,pos]);y[~ok]=np.nan
        vals={}
        for k,x in scores.items():
            ic=pd.Series(spearman(x[:-h],y[:-h]))
            vals[k]=ic
            rec.append(dict(h=int(h),model=k,n=ic.count(),ic=ic.mean(),coverage=np.isfinite(y[:-h]).sum()))
        for k,b in [('Main','Shift'),('LGB_H5','LGB_Prior5')]:
            tests.append(dict(h=int(h),model=k,base=b,**test(vals[k],vals[b])))
    pd.DataFrame(rec).to_csv(R/'ic.csv',index=False)
    holm(pd.DataFrame(tests)).to_csv(R/'ic_tests.csv',index=False)

def review():
    metrics=[];annual=[];daily=[];tests=[];sensitivity=[];contributions=[]
    for case in CASES:
        models=(PROFILES if case=='guard' else ['Passive','Shift','Main'])+['Early','Late']
        g={k:frame(case,k) for k in models}
        for k,v in g.items():
            assert np.array_equal(v.date,g['Early'].date)
            metrics.append(dict(case=case,model=k,**summary(v)))
            for yr,f in v.groupby(v.date//10000):annual.append(dict(case=case,model=k,year=yr,**summary(f)))
            daily.append(v)
        m=g['Main']
        contrasts={'Main_vs_passive':m.active,'Main_vs_V6early':m.active-g['Early'].active,
                   'Main_vs_V6late':m.active-g['Late'].active,'Main_vs_shift':m.net-g['Shift'].net,
                   'Main_vs_V6early_direct':m.net-g['Early'].net,'Shift_vs_V6early':g['Shift'].active-g['Early'].active}
        if case=='guard':
            for k in ['Prior5','Open5','Fast','NewOnly']:
                contrasts[k+'_vs_passive']=g[k].active
                contrasts[k+'_vs_V6early']=g[k].active-g['Early'].active
            contrasts['Open5_vs_Prior5']=g['Open5'].net-g['Prior5'].net
            contrasts['Main_vs_Fast']=m.net-g['Fast'].net
            for k,ret in list(contrasts.items())[:2]:
                for lag in [5,10,20]:
                    ac=newey_west_tstat(ret*252,lag)
                    bt=moving_block_bootstrap_ci(ret*252,2*lag,3000)
                    sensitivity.append(dict(name=k,lag=lag,p=ac['p_value'],block=2*lag,
                                        low=bt['ci95_low'],high=bt['ci95_high']))
                for year in [2024,2025,2026]:
                    sub=ret[m.date//10000!=year]
                    contributions.append(dict(name=k,omit=str(year),delta=sub.mean()*252))
                # Report concentration without replacing any test.
                contributions.append(dict(name=k,omit='five_best_days',delta=ret.drop(ret.nlargest(5).index).mean()*252))
        for k,ret in contrasts.items():tests.append(paired(ret,k,case))
    pd.DataFrame(metrics).to_csv(R/'portfolio.csv',index=False)
    pd.DataFrame(annual).to_csv(R/'years.csv',index=False)
    pd.concat(daily,ignore_index=True).to_csv(R/'daily.csv.gz',index=False)
    tab=holm(pd.DataFrame(tests));tab.to_csv(R/'comparisons.csv',index=False)
    pd.DataFrame(sensitivity).to_csv(R/'sensitivity.csv',index=False)
    pd.DataFrame(contributions).to_csv(R/'concentration.csv',index=False)
    primary=holm(tab.iloc[:2].drop(columns='holm').copy())
    primary['passed']=(primary.holm<.05)&(primary.low>0)&(primary.boot_low>0)
    primary.to_csv(R/'primary.csv',index=False)
    print(primary.to_string(index=False))
    forecast()
if __name__=='__main__':review()
