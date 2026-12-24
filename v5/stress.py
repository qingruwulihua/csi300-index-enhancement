"""Hold the signal and rounding policy fixed. Stress fees and account size."""
import sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from overlay import variants
from lot_check import MODELS
import simulation as sim
from simulation import R
from analysis import test,holm

CASES={'guard':dict(penalty=.0005),'cost5':dict(impact=.0005),
       'large':dict(penalty=.0005,capital=1e8),'plain':{}}

def run(job):
    case,k=job
    signal=None if k=='Passive' else variants()[k][:,None]
    f,_=sim.path(sim.m,sim.e,signal,lot_guard=True,**CASES[case])
    f.to_csv(R/'runs'/f'{case}_{k}.csv.gz',index=False)

def check():
    table=[];tests=[];paths={}
    for case,options in CASES.items():
        for k in MODELS:
            source='guard' if k=='Passive' and case=='plain' else case
            f=paths[case,k]=pd.read_csv(R/'runs'/f'{source}_{k}.csv.gz')
            p=paths[case,'Passive']
            assert np.array_equal(f.date,paths['guard','Passive'].date) and len(f)==702
            assert (f.cash>=-1e-9).all() and np.allclose(f.nav,(1+f.net).cumprod()*options.get('capital',1e7))
            assert np.allclose(f.net,f.overnight+f.intraday+f.timing+f.action-f.fee,atol=1e-10)
            a=f.net-p.net
            te=a.std()*252**.5
            z={field:(f[field]-p[field]).mean()*252 for field in ('overnight','intraday','timing','action','fee','gross')}
            table.append(dict(case=case,model=k,net=a.mean()*252,te=te,ir=a.mean()*252/te if te else np.nan,
                           turnover=f.turnover.mean()*252,cash=f.cash.mean(),name_gt1=(f.live_name>.010001).sum(),
                           sector_gt2=(f.live_sector>.020001).sum(),beta_gt005=(f.live_beta>.050001).sum(),**z))
        for base in ('SlowRV','Passive'):
            tests.append(dict(case=case,model='SlowOverlay',base=base,
                              **test(paths[case,'SlowOverlay'].net,paths[case,base].net,252)))
    for k in MODELS[1:]:
        tests.append(dict(case='guard',model=k,base='plain_'+k,**test(paths['guard',k].net,paths['plain',k].net,252)))
    res=pd.DataFrame(table)
    assert np.allclose(res.net,res.gross-res.fee)
    res.to_csv(R/'guard_stress.csv',index=False)
    t=holm(pd.DataFrame(tests));t.to_csv(R/'guard_tests.csv',index=False)
    print(res.round(5).to_string(index=False))
    print(t.round(5).to_string(index=False))
    print('PASS: four scenario comparisons, 11 unique paths with guarded orders')

if __name__=='__main__':
    if '--run' in sys.argv:
        todo=[(c,k) for c in CASES for k in MODELS if c!='guard' and (c,k)!=('plain','Passive')]
        with ProcessPoolExecutor(5,initializer=sim.load) as pool:
            list(pool.map(run,todo))
    check()
