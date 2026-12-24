"""Exploratory, matched implementation of closing windows, excluding the final bar."""
import sys
import importlib.util
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import portfolio6 as pf
from build import ROOT,D,R
from study import summary
from analysis import test,holm
from friction import prepare

METHODS=['Passive','V5','V5_dynamic','Joint_dynamic','NightOnly_dynamic']
MODES=['open','delay_buy','late']
def build():
    # A private instance of the same window validator, with afternoon bar ends.
    spec=importlib.util.spec_from_file_location('closing_execution',ROOT/'v5/execution.py')
    window=importlib.util.module_from_spec(spec);spec.loader.exec_module(window)
    window.TIMES=np.array([1430,1435,1440,1445,1450,1455])*100000
    m,e=pf.sim.inputs();dates=m['dates'];out={}
    for j,code in enumerate(m['codes']):
        data=pd.read_parquet(ROOT/'data/raw/baostock_5m'/f'{code}.parquet')
        for k,v in window._windows(data,dates,code).items():
            if k not in out:out[k]=np.empty_like(m['open'])
            out[k][:,j]=v
        if j%83==0:
            # Independently recover a window using actual time stamps and raw volume.
            ix=np.flatnonzero(out['buy_amount'][:,j]>0)[-1]
            t=data.time.to_numpy(np.int64)
            same=t//10**9==dates[ix]
            a=data[same & (t%10**9>=143500000)&(t%10**9<=145500000)]
            assert len(a)==5 and np.isclose(a.amount.sum()/a.volume.sum(),out['buy_price'][ix,j])
    for side in ('sell','buy'):
        out[side+'_ratio']=out[side+'_price']*e['scale']
    prev=np.r_[np.zeros_like(m['member'][:1]),m['member'][:-1]]
    out['exit_ratio']=np.where(prev,out['sell_ratio'],e['open_ratio'])
    window.check({**e,**out})
    np.savez_compressed(D/'afternoon.npz',dates=dates,codes=m['codes'],**out)
    print('PASS: closing window coverage and six independent VWAP checks')
def load():
    global morning,closing,s
    pf.load()
    morning=pf.e.copy();closing=dict(np.load(D/'afternoon.npz'))
    for k in ['dates','codes']:assert np.array_equal(morning[k],closing[k])
    s=dict(np.load(D/'signals6.npz'))
def apply(mode):
    pf.e=morning.copy()
    if mode=='late':pf.e.update(closing)
    if mode=='delay_buy':pf.e.update({k:v for k,v in closing.items() if k.startswith('buy_')})
    pf.q=prepare(pf.m,pf.e)
def run(job):
    mode,k=job;apply(mode)
    if k=='Passive':
        f,_=pf.sim.path(pf.m,pf.e,None,lot_guard=True)
    else:
        front=k.split('_')[0]
        v=pf.old['SlowOverlay'] if front=='V5' else s[front]
        f,_=pf.path(v,k.endswith('_dynamic'),*pf.CASES['guard'])
    f.to_csv(R/'runs'/f'time_{mode}_{k}.csv.gz',index=False)
    return job
def read(mode,k):
    if mode=='open' and k!='NightOnly_dynamic':return pf.read('guard',k)
    return pd.read_csv(R/'runs'/f'time_{mode}_{k}.csv.gz')
def review():
    rows=[];tests=[];frames={}
    for mode in MODES:
        for k in METHODS:
            f=frames[mode,k]=read(mode,k);p=frames[mode,'Passive']
            assert len(f)==702 and np.array_equal(f.date,frames['open','Passive'].date)
            assert (f.cash>=-1e-9).all() and np.allclose(f.nav,(1+f.net).cumprod()*1e7)
            assert np.allclose(f.net,f.overnight+f.intraday+f.timing+f.action-f.fee,atol=1e-10)
            f['active']=f.net-p.net
            z={col:(f[col]-p[col]).mean()*252 for col in ['timing','overnight','intraday','gross','fee']}
            rows.append(dict(mode=mode,model=k,**summary(f,p),**z))
            if k!='Passive' and mode!='open':
                g=frames['open',k]
                tests.append(dict(mode=mode,model=k,base='open_same_model',**test(f.active,g.active,252)))
        for k in ['Joint_dynamic','NightOnly_dynamic']:
            tests.append(dict(mode=mode,model=k,base='same_time_V5_dynamic',
                              **test(frames[mode,k].net,frames[mode,'V5_dynamic'].net,252)))
    frame=pd.DataFrame(rows)
    frame.to_csv(R/'timing.csv',index=False);holm(pd.DataFrame(tests)).to_csv(R/'timing_tests.csv',index=False)
    print(frame[['mode','model','net','ir','turnover','timing','fee']].round(5).to_string(index=False))
    print('PASS: 15 matched paths including four reused for morning')
if __name__=='__main__':
    if '--build' in sys.argv:build()
    if '--run' in sys.argv:
        load();apply('late')
        t,_=pf.path(s['Joint'],True,*pf.CASES['guard'],limit=8)
        assert (t.cash>=0).all() and t.bought.sum()>0
        jobs=[(j,k) for j in MODES for k in METHODS if j!='open' or k=='NightOnly_dynamic']
        with ProcessPoolExecutor(5,initializer=load) as pool:
            for job in pool.map(run,jobs):print('done',job,flush=True)
    review()
