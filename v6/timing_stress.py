"""Stress and year breakdown for the exploratory delayed rebalance, without re-tuning."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from build import R,D
import timing as tm
from timing import pf,summary
from analysis import test,holm
NAMES=['Passive','V5','V5_dynamic','NightOnly_dynamic']
def load():
    tm.load();tm.apply('late')
def run(job):
    case,k=job;cap,impact=pf.CASES[case]
    if k=='Passive':
        f,w=pf.sim.path(pf.m,pf.e,None,lot_guard=True,capital=cap,impact=impact)
    else:
        x=tm.s['NightOnly'] if k.startswith('Night') else pf.old['SlowOverlay']
        f,w=pf.path(x,k.endswith('dynamic'),cap,impact)
    if case=='guard':
        saved=tm.read('late',k)
        assert np.allclose(f[['net','cash','fee','turnover']],saved[['net','cash','fee','turnover']],rtol=0,atol=1e-10)
        np.savez_compressed(D/'weights_late.npz',date=f.date,codes=pf.m['codes'],weights=w.astype('f4'))
    else:
        f.to_csv(R/'runs'/f'late_{case}_{k}.csv.gz',index=False)
    return job
def review():
    stats=[];pairs=[];yearly=[]
    for case in pf.CASES:
        fs={}
        for k in NAMES:
            f=fs[k]=tm.read('late',k) if case=='guard' else pd.read_csv(R/'runs'/f'late_{case}_{k}.csv.gz')
            p=fs['Passive']
            assert len(f)==702 and np.array_equal(f.date,p.date)
            assert (f.cash>=-1e-9).all() and np.allclose(f.nav,(1+f.net).cumprod()*pf.CASES[case][0])
            assert np.allclose(f.net,f.overnight+f.intraday+f.timing+f.action-f.fee,atol=1e-10)
            stats.append(dict(case=case,model=k,**summary(f,p)))
            for yr,g in f.groupby(f.date//10000):
                yearly.append(dict(case=case,model=k,year=yr,net=(g.net-p.net.loc[g.index]).mean()*252,
                                   turnover=g.turnover.mean()*252))
        a=fs['NightOnly_dynamic'];am=pf.read(case,'V5');amp=pf.read(case,'Passive')
        for name,g in [('late_passive',p.net),('late_V5',fs['V5'].net),('late_V5_dynamic',fs['V5_dynamic'].net),
                       ('morning_V5_active',am.net-amp.net+p.net)]:
            pairs.append(dict(case=case,base=name,**test(a.net,g,252)))
    frames=pd.DataFrame(stats);tests=holm(pd.DataFrame(pairs))
    frames.to_csv(R/'late_stress.csv',index=False)
    tests.to_csv(R/'late_tests.csv',index=False)
    pd.DataFrame(yearly).to_csv(R/'late_year.csv',index=False)
    g=tm.read('late','NightOnly_dynamic')
    w=np.load(D/'weights_late.npz')
    assert np.array_equal(w['date'],g.date) and np.allclose(w['weights'].sum(1)+g.cash,1,atol=1e-6,rtol=0)
    print(frames.query("model=='NightOnly_dynamic'").round(5).to_string(index=False))
    print(tests.query("case=='guard'").round(5).to_string(index=False))
    print('PASS: matched afternoon baselines, 702-day candidate repeat, higher costs and capital')
if __name__=='__main__':
    if '--run' in sys.argv:
        todo=[(c,k) for c in pf.CASES for k in NAMES if c!='guard' or k=='NightOnly_dynamic']
        with ProcessPoolExecutor(5,initializer=load) as pool:
            for job in pool.map(run,todo):print('done',job,flush=True)
    review()
