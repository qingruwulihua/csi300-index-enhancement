"""Risk ablation in isolated solver modules without changing V5/V6."""
import importlib.util
from types import FunctionType,SimpleNamespace
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys
from replay import load,read,pf,CASES
from base7 import ROOT,D,R
from evaluate import summary,frame,paired
from analysis import holm
import pandas as pd

VARIANTS=('Guard','Protect')
ANCHORS=('Shift','Main','Open5')

def constrained(mode):
    # New globals for V6's original solver functions. Bind only within this process.
    spec=importlib.util.spec_from_file_location('friction_experiment',ROOT/'v6/friction.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.SECTOR=.01
    s=np.array([4.,4.,1.])
    ratio=1. if mode=='Guard' else 5/3
    module.TE=.06*np.sqrt(ratio)
    def target(alpha,eligible,w,base,risk,initial=False,*,stats,t,nav,impact=0.):
        M=risk.factors.copy()
        M[:,1:4]/=s
        adjusted=replace(risk,styles=risk.styles*s,factors=M*np.sqrt(ratio),specific=risk.specific*ratio)
        v=module.target(alpha,eligible,w,base,adjusted,initial,stats=stats,t=t,nav=nav,impact=impact)
        dev=v-base
        assert abs(risk.exposures(dev)[0]*np.sqrt(ratio)-adjusted.exposures(dev)[0])<1e-10
        assert np.max(abs(dev@risk.styles[:,:2]))<=.050003
        assert risk.exposures(dev)[2]<=.010003
        return v
    env=dict(pf.path.__globals__)
    env['friction']=SimpleNamespace(target=target)
    return FunctionType(pf.path.__code__,env,pf.path.__name__,pf.path.__defaults__)
def job(args):
    case,k,mode=args
    name=k+mode
    path=constrained(mode)
    score=np.load(D/'signals7.npz')[k]
    f,w=path(score,True,*CASES[case])
    assert np.allclose(w.sum(1)+f.cash,1,rtol=0,atol=1e-8)
    assert len(f)==702 and np.array_equal(f.date,pf.dates[1:])
    f.rename(columns={'signal':'prior_close'},inplace=True)
    f['decision']=f.date if k!='Shift' else f.prior_close
    f['decision_hhmm']=940 if k!='Shift' else 1500
    f.to_csv(R/'runs'/f'{case}_{name}.csv.gz',index=False)
    if case=='guard':
        np.savez_compressed(D/f'weights_{name}.npz',weights=w.astype('f4'),date=f.date,codes=pf.m['codes'])
    return args
def run(jobs):
    with ProcessPoolExecutor(min(len(jobs),5),initializer=load) as pool:
        for j in pool.map(job,jobs):print('PASS',*j,flush=True)
def review():
    results=[];ts=[];annual=[];daily=[]
    for mode in VARIANTS:
        for k in ANCHORS:
            name=k+mode
            f=frame('guard',name)
            results.append(dict(model=name,**summary(f)))
            daily.append(f)
            for yr,g in f.groupby(f.date//10000):annual.append(dict(model=name,year=yr,**summary(g)))
            for prev in ['Passive','Early',k]+(['Shift'+mode] if k!='Shift' else []):
                base=frame('guard',prev)
                assert np.array_equal(f.date,base.date)
                ts.append(paired(f.active-base.active,name+'_vs_'+prev))
    z=pd.DataFrame(results)
    z.to_csv(R/'risk.csv',index=False)
    pd.DataFrame(annual).to_csv(R/'risk_years.csv',index=False)
    pd.concat(daily,ignore_index=True).to_csv(R/'risk_daily.csv.gz',index=False)
    holm(pd.DataFrame(ts)).to_csv(R/'risk_tests.csv',index=False)
    print(z[['model','active','te','ir','turn','dd','industry_days','adjusted']].round(5).to_string(index=False))
if __name__=='__main__':
    if '--run' in sys.argv:
        load()
        for mode in VARIANTS:
            f,w=constrained(mode)(np.load(D/'signals7.npz')['Main'],True,*CASES['guard'],limit=10)
            assert f.bought.sum()>0 and (f.cash>=0).all()
        run([('guard',k,m) for k in ANCHORS for m in VARIANTS])
    review()
