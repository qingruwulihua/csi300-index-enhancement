"""Close orders with next-day segregated sale/purchase windows. All returns in prior NAV."""
import sys,os,time
from pathlib import Path
import numpy as np,pandas as pd
from panel import ROOT,D,R,V
sys.path.insert(0,str(ROOT/'v4'))
import backtest as legacy
from portfolio import _fit_risk,_z
from execution import fill
from optimize import target
from concurrent.futures import ProcessPoolExecutor
EVENTS={20250317:('SH600837','SH601211',.62),20250916:('SH601989','SH600150',.1339),
        20261029:('SH601059','SH601995',.5210)}
def inputs():
    m=legacy.market(); e=dict(np.load(D/'execution.npz'))
    for k in ('dates','codes','member'):assert np.array_equal(e[k],m[k])
    close=pd.DataFrame(np.where(m['close']>0,m['close'],m['open'])).ffill().fillna(0.).to_numpy()
    growth=np.ones_like(close)
    growth[1:]=np.divide(close[1:],close[:-1],out=np.ones_like(close[1:]),where=close[:-1]>0)
    # V4 ETF proxy was marked with prior prices. Same known holdings, current close.
    b=m['base']*growth
    m['base']=b/np.maximum(b.sum(1,keepdims=True),1e-10)
    m['growth']=growth;m['mark']=close
    m['br']=m['bench'][1:]/m['bench'][:-1]-1
    m['amount']=np.maximum(np.nan_to_num(m['amount']),0)
    m['rawmark']=pd.DataFrame(e['raw_close']).ffill().to_numpy()
    return m,e
def events(v,m,d):
    dt=m['dates'][d]
    if dt not in EVENTS:return 0.
    old,new,qty=EVENTS[dt];i,j=[list(m['codes']).index(k) for k in [old,new]]
    assert not m['member'][d,i] and m['member'][d,j] and not np.isfinite(m['close'][d,i])
    mult=qty*m['rawmark'][d,j]/m['rawmark'][d,i]
    change=v[i]*(mult-1)
    v[j]+=v[i]*mult;v[i]=0.
    return change
def risk_at(m,t):
    return _fit_risk(m['growth'][t-59:t+1]-1,m['br'][t-60:t],m['amount'][t-19:t+1],
                     m['member'][t],m['industry'][t])
def path(m,e,steps,capital=1e7,mode='split_exit',impact=0.,limit=None,start=None,penalty=0.,lot_guard=False):
    if start is None:start=np.searchsorted(m['dates'],20240101)
    stop=len(m['dates'])-1 if limit is None else min(start+limit,len(m['dates'])-1)
    raw=np.zeros(len(m['codes']));nav=capital;rows=[];hold=[]
    for i,t in enumerate(range(start,stop)):
        d=t+1;w=raw; b=m['base'][t];risk=risk_at(m,t)
        eligible=m['member'][t]&(m['mark'][t]>0)
        if steps is None:goal=b
        else:
            goal=target(steps[i],eligible,w,b,risk,i==0,buy=.0005+impact+penalty,sell=.001+impact+penalty)
            if np.min(goal)<0 or abs(goal.sum()-1)>1e-7:raise ArithmeticError('budget')
        pred=risk.exposures(goal-b)
        assert np.all(np.array(pred)<=[.060003,.040003,.015003,.008003])
        assert np.max(abs((goal-b)@risk.styles))<=.200003
        diag={}
        units,cash,bought,sold,fee,_=fill(e,t,w,goal,nav,mode=mode,impact=impact,diagnostics=diag,
                                      lot_base=b if lot_guard else None)
        g=m['growth'][d];v=units*g
        action=events(v,m,d)
        total=v.sum()+cash
        assert total>0 and cash>=-1e-10 and min(v)>=-1e-10
        # Counterfactual fill at common opening, preserving actual executed quantities.
        op=np.where(np.isfinite(e['open_ratio'][d]),e['open_ratio'][d],1.)
        overnight=w@(op-1)
        intraday=units@(g-op)
        timing=(units-w)@op-(bought-sold)
        assert abs(total-1-(overnight+intraday+timing+action-fee))<1e-8
        if mode=='cash':assert bought<=max(0.,1-w.sum())+1e-8
        raw=v/total;nav*=total
        assert abs(raw.sum()+cash/total-1)<1e-8
        actual=risk.exposures(raw-m['base'][d])
        planned=np.abs(w-goal).sum()/2
        hold.append(raw)
        rows.append(dict(date=m['dates'][d],signal=m['dates'][t],net=total-1,gross=total-1+fee,nav=nav,
            index=m['br'][t],bought=bought,sold=sold,turnover=bought+sold,fee=fee,cash=cash/total,
            overnight=overnight,intraday=intraday,timing=timing,action=action,
            holdings=int((raw>1e-9).sum()),outside=raw[~m['member'][d]].sum(),target_turn=planned,
            relaxed=i>0 and planned>.10001,te=pred[0],beta=pred[1],sector=pred[2],name=pred[3],
            live_name=actual[3],live_sector=actual[2],live_beta=actual[1],**diag))
    return pd.DataFrame(rows),np.array(hold)
def load():
    global m,e,s,l
    m,e=inputs();s=dict(np.load(D/'scores.npz'));l=dict(np.load(D/'legs.npz'))
    assert np.array_equal(s['dates'],m['dates'][m['dates']>=20240101])
def steps_for(name):
    if name=='Passive':return None
    if name.endswith('_2'):
        v=l[name[:-2]]
        first=v[:,:,:2].sum(2)
        return np.stack([first,v[:,:,2:].sum(2)-first],axis=1)
    if name in l:return s[name][:,None,:]
    return .0015*np.stack([np.where(np.isfinite(x),_z(x,np.isfinite(x)),np.nan) for x in s[name]])[:,None,:]
SCENARIOS={'main':{},'slip5':{'impact':.0005},'cash':{'mode':'cash'},
           '1m':{'capital':1e6},'50m':{'capital':5e7},'100m':{'capital':1e8},'500m':{'capital':5e8}}
PRIMARY=['Passive','A1','Daily','Low60','RV5','Fusion','Control','Tree','Net','Split','Control_2','Split_2']
def worker(job):
    group,name=job
    a=time.time()
    f,w=path(m,e,steps_for(name),**SCENARIOS[group])
    f['scenario']=group;f['model']=name
    (R/'runs').mkdir(exist_ok=True)
    f.to_csv(R/'runs'/f'{group}_{name}.csv.gz',index=False)
    if group=='main':
        np.savez_compressed(D/f'hold_{name}.npz',date=f.date,codes=m['codes'],weights=w.astype('f4'))
    print(group,name,round(time.time()-a,1),flush=True)
    return len(f)
def jobs():
    return [(g,n) for g in SCENARIOS for n in (PRIMARY if g=='main' else ['Passive','Control_2','Split_2'])]
if __name__=='__main__':
    if '--smoke' in sys.argv:
        m,e=inputs()
        rng=np.random.default_rng(5)
        for j in (0,1,2):
            f,w=path(m,e,None if j==0 else rng.normal(0,.001,(10,j,len(m['codes']))),limit=10)
            print(j,len(f),f.fee.sum(),f.te.max(),f.nav.iloc[-1])
    else:
        todo=jobs()
        if '--missing' in sys.argv:
            todo=[(g,n) for g,n in todo if not (R/'runs'/f'{g}_{n}.csv.gz').exists()]
        with ProcessPoolExecutor(6,initializer=load) as pool:
            assert all(n==702 for n in pool.map(worker,todo))
