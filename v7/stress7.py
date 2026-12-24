"""Stress a single selected candidate and its controls, with no tuning based on results."""
from concurrent.futures import ProcessPoolExecutor
import sys,importlib.util
import pandas as pd
import numpy as np
from base7 import ROOT,D,R
from replay import pf,load,read,CASES
from risk7 import constrained
from evaluate import paired,summary,frame
from analysis import holm
EXTRA={'delay10':(1e7,0.),'cost10':(1e7,.001)}
CAND='Open5Guard'
def delayed_windows():
    spec=importlib.util.spec_from_file_location('later',ROOT/'v5/execution.py')
    win=importlib.util.module_from_spec(spec);spec.loader.exec_module(win)
    win.TIMES=np.array([1000,1005,1010,1015,1020,1025])*100000
    m,e=pf.sim.inputs();out={}
    for j,code in enumerate(m['codes']):
        raw=pd.read_parquet(win.RAW/'baostock_5m'/f'{code}.parquet')
        for k,v in win._windows(raw,m['dates'],code).items():
            if k not in out:out[k]=np.empty_like(m['open'])
            out[k][:,j]=v
        if j%83==0:
            a=np.flatnonzero(out['buy_amount'][:,j]>0)[-1]
            time=raw.time.astype('int64')
            x=raw[(time//10**9==m['dates'][a])&((time%10**9).between(100500000,102500000))]
            assert len(x)==5 and abs(x.amount.sum()/x.volume.sum()-out['buy_price'][a,j])<1e-6
    for side in ('buy','sell'):out[side+'_ratio']=out[side+'_price']*e['scale']
    prev=np.vstack([np.zeros_like(m['member'][:1]),m['member'][:-1]])
    out['exit_ratio']=np.where(prev,out['sell_ratio'],e['open_ratio'])
    win.check({**e,**out})
    np.savez_compressed(D/'delay10.npz',dates=m['dates'],codes=m['codes'],**out)
def init():
    global undelayed,delay,scores
    load()
    undelayed=pf.e.copy();delay=dict(np.load(D/'delay10.npz'))
    for key in ['dates','codes']:assert np.array_equal(pf.e[key],delay[key])
    scores=dict(np.load(D/'signals7.npz'))
def one(args):
    case,k=args
    cap,impact={**CASES,**EXTRA}[case]
    # Delays are unanticipated. Plan using original trailing volumes, fill 10 minutes later.
    pf.e=undelayed.copy()
    if case=='delay10':pf.e.update(delay)
    if k=='Passive':f,w=pf.sim.path(pf.m,pf.e,None,lot_guard=True,capital=cap,impact=impact)
    else:
        x=scores[k.replace('Guard','')]
        f,w=constrained('Guard')(x,True,cap,impact)
    assert (f.cash>=0).all() and np.allclose(w.sum(1)+f.cash,1,rtol=0,atol=1e-9)
    assert len(f)==702 and np.array_equal(f.date,pf.dates[1:])
    if case=='guard':
        existing=read(case,k)
        assert np.allclose(existing[['nav','fee','turnover','net']].to_numpy(float),
               f[['nav','fee','turnover','net']].to_numpy(float),rtol=1e-10,atol=1e-10)
        assert np.allclose(w,np.load(D/f'weights_{k}.npz')['weights'],rtol=0,atol=1e-7)
    else:
        f.rename(columns={'signal':'prior_close'},inplace=True)
        f['decision']=f.date if k==CAND else f.prior_close
        f['decision_hhmm']=940 if k==CAND else 1500
        f.to_csv(R/'runs'/f'{case}_{k}.csv.gz',index=False)
    return args
def stressjobs():
    return [('guard',CAND)]+[(c,k) for c in ('cost5','large',*EXTRA) for k in ('Passive','ShiftGuard',CAND)
        if c in EXTRA or k!='Passive']
def assess():
    rows=[];tests=[];saved=[];annual=[]
    original=CASES.copy()
    try:
        CASES.update(EXTRA)
        for c in CASES:
            ref=frame(c,'Passive')
            for k in ('ShiftGuard',CAND):
                f=frame(c,k)
                rows.append(dict(case=c,model=k,**summary(f)))
                saved.append(f)
                for yr,g in f.groupby(f.date//10000):
                    annual.append(dict(case=c,model=k,year=yr,**summary(g)))
                if k!=CAND or c=='guard':continue
                for b in ['Passive','ShiftGuard']+(['Early'] if c in original else []):
                    tests.append(paired(f.active-frame(c,b).active,k+'_vs_'+b,c))
        f=frame('guard',CAND)
        tests.append(paired(f.active-frame('guard','Late').active,CAND+'_vs_Late'))
        tests.append(paired(f.active-f.cash_effect,CAND+'_cash_adjusted'))
    finally:
        for k in EXTRA:del CASES[k]
    results=pd.DataFrame(rows);results.to_csv(R/'stress.csv',index=False)
    pd.DataFrame(annual).to_csv(R/'stress_years.csv',index=False)
    pd.concat(saved,ignore_index=True).to_csv(R/'stress_daily.csv.gz',index=False)
    holm(pd.DataFrame(tests)).to_csv(R/'stress_tests.csv',index=False)
    print(results[['case','model','active','te','ir','turn','dd','adjusted']].round(5).to_string(index=False))
    print('PASS: all stress windows, calendars, account budgets and P&L')
if __name__=='__main__':
    if '--build' in sys.argv:delayed_windows()
    if '--run' in sys.argv:
        init()
        pf.e.update(delay)
        x,_=constrained('Guard')(scores['Open5'],True,1e7,0.,limit=10)
        assert (x.cash>=0).all() and x.bought.sum()>0
        with ProcessPoolExecutor(5,initializer=init) as pool:
            for result in pool.map(one,stressjobs()):print('PASS: replay',*result,flush=True)
    assess()
