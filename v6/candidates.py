"""Exact signal matching across exposure to costs, time window and initial size."""
import sys
import numpy as np
import pandas as pd
from build import R,D
from concurrent.futures import ProcessPoolExecutor
import timing as tm
from timing import pf,summary
from analysis import test,holm

def run(case):
    tm.load();tm.apply('open')
    f,w=pf.path(tm.s['NightOnly'],True,*pf.CASES[case])
    if case=='guard':
        archived=tm.read('open','NightOnly_dynamic')
        assert np.allclose(f[['net','cash','fee','turnover']],archived[['net','cash','fee','turnover']],rtol=0,atol=1e-10)
        np.savez_compressed(D/'weights_night_morning.npz',date=f.date,codes=pf.m['codes'],weights=w.astype('f4'))
    else:f.to_csv(R/'runs'/f'open_{case}_NightOnly_dynamic.csv.gz',index=False)
def read(case,mode,k):
    if case=='guard':return tm.read(mode,k)
    if mode=='open' and k!='NightOnly_dynamic':return pf.read(case,k)
    return pd.read_csv(R/'runs'/f'{mode}_{case}_{k}.csv.gz')
def review():
    rows=[];paired=[];annual=[];logs=[];daily={}
    for case in pf.CASES:
        for mode in ['open','late']:
            g=read(case,mode,'NightOnly_dynamic')
            p=read(case,mode,'Passive')
            assert np.array_equal(g.date,p.date) and np.array_equal(g.signal,p.signal) and len(g)==702
            assert (g.cash>=-1e-9).all() and np.allclose(g.nav,(1+g.net).cumprod()*pf.CASES[case][0])
            assert np.allclose(g.net,g.overnight+g.intraday+g.timing+g.action-g.fee,atol=1e-10)
            if case=='guard':
                name='weights_night_morning.npz' if mode=='open' else 'weights_late.npz'
                w=np.load(D/name)
                assert np.array_equal(w['date'],g.date) and (w['weights']>=-1e-9).all()
                assert np.allclose(w['weights'].sum(1)+g.cash,1,rtol=0,atol=1e-6)
            rows.append(dict(case=case,window=mode,**summary(g,p)))
            for year,idx in g.groupby(g.date//10000).groups.items():
                annual.append(dict(case=case,window=mode,year=year,net=(g.net-p.net).loc[idx].mean()*252))
            for k in ['V5','V5_dynamic','Passive']:
                v=read(case,mode,k)
                assert np.array_equal(v.date,g.date)
                paired.append(dict(case=case,window=mode,base=k,**test(g.net,v.net,252)))
            daily[mode]=g.net-p.net
            logs.append(g.assign(case=case,window=mode,active=g.net-p.net,passive_net=p.net))
        paired.append(dict(case=case,window='late',base='open_same_signal_active',**test(daily['late'],daily['open'],252)))
    df=pd.DataFrame(rows);t=holm(pd.DataFrame(paired))
    df.to_csv(R/'candidate_stress.csv',index=False)
    t.to_csv(R/'candidate_tests.csv',index=False)
    pd.DataFrame(annual).to_csv(R/'candidate_year.csv',index=False)
    pd.concat(logs,ignore_index=True).to_csv(R/'candidate_daily.csv.gz',index=False)
    print(df[['case','window','net','ir','turnover','name_gt1']].round(6).to_string(index=False))
    print('PASS: six scenario comparisons with the same overnight signal')
if __name__=='__main__':
    if '--run' in sys.argv:
        with ProcessPoolExecutor(3) as pool:list(pool.map(run,list(pf.CASES)))
    review()
