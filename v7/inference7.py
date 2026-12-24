"""Familywise diagnostics for the V7 search. No selection or alpha tuning here."""
import json
import numpy as np,pandas as pd
from scipy.stats import false_discovery_control
from base7 import R
from evaluate import paired
from analysis import holm
from stats_utils import newey_west_tstat,moving_block_bootstrap_ci

def diagnostics():
    tables=[]
    for file in ['comparisons','risk_tests','stress_tests']:
        g=pd.read_csv(R/(file+'.csv'))
        tables.append(g.drop(columns='holm').assign(family=file))
    paths=pd.concat([pd.read_csv(R/f).query("case=='guard'") for f in ['daily.csv.gz','risk_daily.csv.gz']],ignore_index=True)
    v=paths.pivot(index='date',columns='model',values='active')
    tables.append(pd.DataFrame([paired(v.Shift,'Shift_vs_Passive')]).assign(family='timing'))
    u=holm(pd.concat(tables,ignore_index=True))
    u['bonferroni']=np.minimum(1.,u.p*len(u));u['BH']=false_discovery_control(u.p.to_numpy())
    u.to_csv(R/'all_tests.csv',index=False)
    tests={row.case+'_'+row.name:dict(t_stat=row.t_stat,n_periods=row.n) for row in u.itertuples()}
    assert len(tests)==len(u) and np.isfinite(u.p).all()
    (R/'tests.json').write_text(json.dumps(tests,indent=2)+'\n')
    print('V7 portfolio contrasts',len(u),'raw < 5%',sum(u.p<.05),'Holm',sum(u.holm<.05),'BH',sum(u.BH<.05))
    selected=v.Open5Guard
    sens=[];influence=[]
    for name,ret in [('passive',selected),('V6_early',selected-v.Early),('V6_late',selected-v.Late),
                     ('same_signal_before_risk',selected-v.Open5),('same_risk_V6_signal',selected-v.ShiftGuard)]:
        for lag in [5,10,20]:
            h=newey_west_tstat(ret*252,lag);bt=moving_block_bootstrap_ci(ret*252,lag*2,3000)
            sens.append(dict(base=name,lag=lag,block=2*lag,mean=h['mean'],p=h['p_value'],
                             low=h['ci95_low'],high=h['ci95_high'],boot_low=bt['ci95_low'],boot_high=bt['ci95_high']))
        for yr in [2024,2025,2026]:
            influence.append(dict(base=name,omit=str(yr),annual=ret[ret.index//10000!=yr].mean()*252))
        influence.append(dict(base=name,omit='five_best_days',annual=ret.drop(ret.nlargest(5).index).mean()*252))
    pd.DataFrame(sens).to_csv(R/'candidate_ci.csv',index=False)
    pd.DataFrame(influence).to_csv(R/'candidate_influence.csv',index=False)
    # Jointly resample the same blocks across all 12 actually tested active paths.
    # Use the pooled maximum of absolute HAC-scaled, centered deviations, including
    # both passive and V6 benchmarks. Fixed standard errors from the original sample.
    a=v.drop(columns=['Passive','Late','Early'])
    assert len(a.columns)==12 and not a.isna().any().any()
    a.corr().to_csv(R/'path_correlation.csv')
    both=pd.concat([a.add_suffix('_passive'),a.sub(v.Early,axis=0).add_suffix('_V6')],axis=1)
    dif=both.to_numpy();n=len(dif)
    se=np.array([newey_west_tstat(x,10)['hac_se'] for x in dif.T])
    observed=dif.mean(0)/se
    centered=dif-dif.mean(0)
    maxima=[]
    rng=np.random.default_rng(4901)
    for _ in range(100):
        starts=rng.integers(0,n,size=(100,(n+19)//20))
        ix=((starts[:,:,None]+np.arange(20))%n).reshape(100,-1)[:,:n]
        z=centered[ix].mean(axis=1)/se
        maxima.extend(abs(z).max(axis=1))
    maxima=np.asarray(maxima)
    result=pd.DataFrame(dict(comparison=both.columns,observed_t=observed,
                       adjusted_p=(1+(maxima[:,None]>=abs(observed)).sum(0))/(len(maxima)+1)))
    result.to_csv(R/'max_stat.csv',index=False)
    print(result[result.comparison.str.contains('Open5Guard')].to_string(index=False))
    print('positive monthly active',sum(selected.groupby(selected.index//100).sum()>0),'of',len(np.unique(selected.index//100)))
if __name__=='__main__':diagnostics()
