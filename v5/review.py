"""Paired tests and return reconciliation; no model selection."""
import numpy as np,pandas as pd
from simulation import D,V,R,ROOT,SCENARIOS,PRIMARY,jobs
from analysis import test,holm,ic
from scipy.stats import rankdata
def forecast_stats():
    s=dict(np.load(D/'scores.npz'));dates=s.pop('dates');l=dict(np.load(D/'legs.npz'))
    v4=np.load(V/'panel.npz');rows=v4['date']>=20240101
    old=np.full_like(s['Daily'],np.nan)
    old[v4['day'][rows]-v4['day'][rows].min(),v4['stock'][rows]]=np.load(V/'raw.npy')[rows,1]
    groups=[]
    for key in ['total','day1','night1','day3','night3']:
        j=['day1','night1','day3','night3','total'].index(key)
        y=old[:-4] if j==4 else l['raw'][:-(j+1),:,j]
        for model in (s if j==4 else ['Split','Control','Tree','Net']):
            x=s[model][:len(y)] if j==4 else l[model][:len(y),:,j]
            # Form groups before checking future labels. No replacement for missing outcomes.
            ranks=rankdata(-x,axis=1,method='ordinal',nan_policy='omit')
            bench=np.nanmean(y,axis=1,keepdims=True)
            top=ranks<=30
            z=y-bench
            v=ic(x,y)
            err=np.where(np.isfinite(y),x,np.nan)
            err-=np.nanmean(err,axis=1,keepdims=True)
            sd=np.nanstd(err,axis=1)
            groups.append(pd.DataFrame(dict(model=model,metric=key,date=dates[:len(y)],ic=v,
                top30=np.nanmean(np.where(top,z,np.nan),1)*1e4,miss=(top&~np.isfinite(y)).sum(1),
                slope=np.nanmean(err*z,1)/sd*1e4,score_sd=sd)))
    a=pd.concat(groups,ignore_index=True)
    a.to_csv(R/'alpha_daily.csv.gz',index=False)
    a['year']=a.date//10000
    cols=['ic','top30','slope','score_sd']
    a.groupby(['metric','model','year'])[cols].mean().to_csv(R/'alpha_year.csv')
    a.groupby(['metric','model'])[cols].mean().to_csv(R/'alpha.csv')
    tests=[]
    for metric,g in a.groupby('metric'):
        for k in ('ic','top30'):
            z=g.pivot(index='date',columns='model',values=k)
            for name in z:
                if name=='Split':continue
                tests.append(dict(metric=metric,variable=k,model='Split',base=name,**test(z.Split,z[name])))
    th=holm(pd.DataFrame(tests));th.to_csv(R/'alpha_tests.csv',index=False)
    return th[(th.metric=='total')&(th.variable=='ic')&(th.base=='Control')].iloc[0].to_dict()
def statistics(f):
    z=f.active;te=z.std()*np.sqrt(252)
    nav=(1+f.net).cumprod()/(1+f.passive).cumprod()
    res=dict(days=len(f),active=z.mean()*252,te_active=te,ir=z.mean()*252/te if te>0 else np.nan,
             excess_price=(f.net-f['index']).mean()*252,dd=(nav/nav.cummax().clip(lower=1)-1).min(),
             turnover=f.turnover.mean()*252,cash=f.cash.mean(),names=f.holdings.mean(),fees=f.fee.mean()*252,
             pred_te=np.sqrt((f.te**2).mean()),name_days=(f.live_name>.010001).sum(),sector_days=(f.live_sector>.020001).sum(),
             beta_days=(f.live_beta>.050001).sum(),relaxed=f.relaxed.sum(),outside_end=f.outside.iloc[-1],
             participation=(f.cap_buy+f.cap_sell).sum(),blocked=f.blocked.sum(),missing=(f.missing_buy+f.missing_sell).sum())
    for col in ['gross','overnight','intraday','timing','action','fee']:res['delta_'+col]=f['delta_'+col].mean()*252
    assert abs(res['active']-(res['delta_gross']-res['delta_fee']))<1e-8
    return res
def review():
    primal=forecast_stats()
    rows=[];years=[];tests=[];daily=[]
    for g in SCENARIOS:
        models=[name for scenario,name in jobs() if scenario==g]
        frames={}
        for name in models:
            f=pd.read_csv(R/'runs'/f'{g}_{name}.csv.gz')
            assert len(f)==702 and f.date.is_monotonic_increasing and f.date.is_unique and (f.signal<f.date).all()
            assert np.allclose(f.net,f.overnight+f.intraday+f.timing+f.action-f.fee,atol=1e-10)
            frames[name]=f
            if name=='Passive':passive=f
            assert f.date.equals(passive.date)
            f['passive']=passive.net;f['active']=f.net-f.passive
            for col in ['gross','overnight','intraday','timing','action','fee']:f['delta_'+col]=f[col]-passive[col]
            rows.append(dict(scenario=g,model=name,**statistics(f)))
            for yr,df in f.groupby(f.date//10000):
                years.append(dict(scenario=g,model=name,year=yr,**statistics(df)))
            daily.append(f)
        for name in models:
            if name!='Passive':
                tests.append(dict(scenario=g,model=name,base='Passive',**test(frames[name].net,passive.net,252)))
        for name in models:
            if name not in ('Split_2','Passive'):
                tests.append(dict(scenario=g,model='Split_2',base=name,**test(frames['Split_2'].net,frames[name].net,252)))
    f=pd.concat(daily,ignore_index=True);f.to_csv(R/'daily.csv.gz',index=False)
    pd.DataFrame(rows).to_csv(R/'portfolio.csv',index=False)
    pd.DataFrame(years).to_csv(R/'portfolio_year.csv',index=False)
    pt=holm(pd.DataFrame(tests));pt.to_csv(R/'portfolio_tests.csv',index=False)
    port=pt[(pt.model=='Split_2')&(pt.scenario=='main')&(pt.base=='Control_2')].iloc[0].to_dict()
    holm(pd.DataFrame([primal,port]).drop(columns='holm')).to_csv(R/'primary.csv',index=False)
    print(pd.read_csv(R/'primary.csv').to_string(index=False))
if __name__=='__main__':review()
