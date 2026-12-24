"""Same V6 inventory model. A d-1 member exit stays irrevocable at the opening."""
import numpy as np,pandas as pd
import sys
from concurrent.futures import ProcessPoolExecutor
from base7 import ROOT,B,C,D,R
sys.path.insert(0,str(ROOT/'v6'))
import portfolio6 as pf
import candidates as old
from friction import prepare
CASES=pf.CASES
PROFILES=['Passive','Shift','Prior5','Open5','Fast','NewOnly','Main']
def load():
    global original
    pf.load()
    w=dict(np.load(D/'windows.npz'))
    for k in ['dates','codes']:assert np.array_equal(w[k],pf.m[k])
    original=np.load(C/'signals6.npz')['NightOnly'][:-1]
    pf.e.update(w)
    pf.q=prepare(pf.m,pf.e)
    assert np.allclose(w['exit_ratio'][1:],np.where(pf.e['member'][:-1],w['sell_ratio'][1:],pf.e['open_ratio'][1:]),equal_nan=True)
def read(case,name):
    if name in ('Early','EarlyPassive','Late','LatePassive'):
        return old.read(case,'open' if name.startswith('Early') else 'late',
                        'Passive' if name.endswith('Passive') else 'NightOnly_dynamic')
    return pd.read_csv(R/'runs'/f'{case}_{name}.csv.gz')
def execute(job):
    case,k=job;cap,impact=CASES[case]
    if k=='Passive':
        f,w=pf.sim.path(pf.m,pf.e,None,lot_guard=True,capital=cap,impact=impact)
    else:
        alpha=original if k=='Shift' else np.load(D/'signals7.npz')[k]
        f,w=pf.path(alpha,True,cap,impact)
    assert np.array_equal(f.date,pf.dates[1:]) and np.array_equal(f.signal,pf.dates[:-1])
    f.rename(columns={'signal':'prior_close'},inplace=True)
    f['decision']=f.date if k not in ['Passive','Shift'] else f.prior_close
    f['decision_hhmm']=940 if k not in ['Passive','Shift'] else 1500
    f.to_csv(R/'runs'/f'{case}_{k}.csv.gz',index=False)
    if case=='guard':
        np.savez_compressed(D/f'weights_{k}.npz',weights=w.astype('f4'),date=f.date,codes=pf.m['codes'])
    return (case,k,len(f))
def jobs():
    return [(c,k) for c in CASES for k in (PROFILES if c=='guard' else ['Passive','Shift','Main'])]
def smoke():
    load()
    f,w=pf.path(original,True,*CASES['guard'],limit=12)
    assert (f.cash>=0).all() and f.bought.sum()>0 and np.allclose(w.sum(1)+f.cash,1.)
    print('PASS: new execution windows, 12-day test, inventory and cash')
def run(todo):
    with ProcessPoolExecutor(min(5,len(todo)),initializer=load) as pool:
        for j in pool.map(execute,todo):print('PASS',*j,flush=True)
if __name__=='__main__':
    if '--smoke' in sys.argv:smoke()
    else:
        todo=jobs()
        if '--prior' in sys.argv:todo=[j for j in todo if j[1] in ('Passive','Shift')]
        if '--models' in sys.argv:todo=[j for j in todo if j[1] not in ('Passive','Shift')]
        run(todo)
