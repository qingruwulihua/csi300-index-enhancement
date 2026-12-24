"""Exploratory check of order rounding. Signal and optimizer parameters are fixed."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import simulation as sim
from simulation import R,D
from execution import guard_order
from overlay import variants
from analysis import test,holm

MODELS=('Passive','SlowRV','SlowOverlay')

def small():
    # Per-lot NAV fractions. Catch infeasible oversales, unavailable quotes,
    # liquidations, overly expensive shares and unnecessary additions.
    args=[np.array(v) for v in (
        [0,.026,0,0,0,.009,.03], [.004,.019,.003,.003,.004,.001,0],
        [.012,.011,.011,.009,.010,.0005,.003], [.018,.016,.025,.016,.02,.012,.02],
        [0.]*7,[0.,0,0,0,0,0,1],[True,True,True,False,True,True,True])]
    up,down=guard_order(*args)
    assert np.array_equal(np.where(up)[0],[0]) and np.array_equal(np.where(down)[0],[1])
    print('PASS: both sides, no unnecessary, unpriced or infeasible lots')

def run(k):
    signal=None if k=='Passive' else variants()[k][:,None]
    f,w=sim.path(sim.m,sim.e,signal,penalty=.0005,lot_guard=True)
    f.to_csv(R/'runs'/f'guard_{k}.csv.gz',index=False)
    np.savez_compressed(D/f'guard_{k}.npz',date=f.date,codes=sim.m['codes'],weights=w.astype('f4'))

def compare():
    sim.load()
    d=sim.m['dates'];b=sim.m['base'][d>=20240101][1:]
    out=[];stats=[];counts=[];years=[]
    for mode in ['floor','guard']:
        paths={}
        for k in MODELS:
            prefix='guard_' if mode=='guard' else ('main_' if k=='Passive' else 'overlay_hurdle_')
            f=paths[k]=pd.read_csv(R/'runs'/f'{prefix}{k}.csv.gz')
            name=('guard_' if mode=='guard' else 'hold_')+k+'.npz'
            # The original smoothed control has a trading log but no weight archive.
            if name!='hold_SlowRV.npz':
                w=np.load(D/name)
                assert np.array_equal(w['date'],f.date) and np.array_equal(w['codes'],sim.m['codes'])
                weights=w['weights'].astype(float)
                assert (weights>=-1e-9).all() and np.allclose(weights.sum(1)+f.cash,1,rtol=0,atol=1e-6)
                diff=weights-b
                for day,(old,_,_) in sim.EVENTS.items():
                    assert not weights[w['date']>=day,list(w['codes']).index(old)].any()
                assert np.allclose(abs(diff).max(1),f.live_name,atol=1e-7)
                if k=='SlowOverlay':
                    j=abs(diff).argmax(1)
                    counts.append(pd.DataFrame(dict(mode=mode,date=f.date,code=sim.m['codes'][j],
                                  deviation=diff[np.arange(len(j)),j],max_name=f.live_name)))
            assert len(f)==702 and np.array_equal(f.date,d[d>=20240101][1:])
            assert (f.cash>=-1e-9).all() and np.allclose(f.nav,(1+f.net).cumprod()*1e7)
            assert np.allclose(f.net,f.overnight+f.intraday+f.timing+f.action-f.fee,atol=1e-10)
            p=paths['Passive'];a=f.net-p.net
            nav=(1+f.net).cumprod()/(1+p.net).cumprod()
            te=a.std()*np.sqrt(252)
            out.append(dict(mode=mode,model=k,net=a.mean()*252,te=te,ir=a.mean()*252/te if te else np.nan,
                     turnover=f.turnover.mean()*252,cash=f.cash.mean(),name_gt1=(f.live_name>.010001).sum(),
                     sector_gt2=(f.live_sector>.020001).sum(),beta_gt005=(f.live_beta>.050001).sum(),
                     dd=(nav/nav.cummax().clip(lower=1)-1).min(),max_name=f.live_name.max(),
                     cash_sensitivity=(a-(p.cash-f.cash).shift(fill_value=0)*f['index']).mean()*252))
            for yr,ix in f.groupby(f.date//10000).groups.items():
                years.append(dict(mode=mode,model=k,year=yr,net=a.loc[ix].mean()*252))
        for k in ['SlowRV','Passive']:
            stats.append(dict(mode=mode,model='SlowOverlay',base=k,**test(paths['SlowOverlay'].net,paths[k].net,252)))
    frame=pd.DataFrame(out);t=holm(pd.DataFrame(stats))
    frame.to_csv(R/'rounding.csv',index=False)
    pd.DataFrame(years).to_csv(R/'rounding_year.csv',index=False)
    t.to_csv(R/'rounding_tests.csv',index=False)
    c=pd.concat(counts,ignore_index=True)
    c.to_csv(R/'largest_deviation.csv',index=False)
    print(frame.round(5).to_string(index=False));print(t.round(5).to_string(index=False))
    print(c.loc[c.max_name>.010001].groupby(['mode','code']).size().to_string())
    print('PASS: dates, holdings, budgets, returns and realized active weights')

if __name__=='__main__':
    import sys
    small()
    if '--run' in sys.argv:
        with ProcessPoolExecutor(3,initializer=sim.load) as pool:
            list(pool.map(run,MODELS))
    compare()
