"""Compare new plans with the unchanged V5 execution engine and benchmark."""
import numpy as np
import pandas as pd
import sys
from concurrent.futures import ProcessPoolExecutor
from build import ROOT,D,B,R
sys.path.insert(0,str(ROOT/'v5'))
import simulation as sim
import friction
from execution import fill
from optimize import target as fixed
V5R=ROOT/'reports/v5/runs'
CASES={'guard':(1e7,0.),'cost5':(1e7,.0005),'large':(1e8,0.)}
NAMES=['Passive','SlowRV','V5','V5_dynamic','Joint','Joint_dynamic','NightOnly']
def load():
    global m,e,q,dates,old
    m,e=sim.inputs()
    q=friction.prepare(m,e)
    old=dict(np.load(B/'candidate_signals.npz'))
    dates=old['dates']
    assert np.array_equal(m['codes'],old['codes']) and np.array_equal(m['dates'][m['dates']>=20240101],dates)
def path(score,dynamic,capital,impact,limit=None):
    start=np.searchsorted(m['dates'],dates[0]);nav=capital
    w=np.zeros(len(m['codes']))
    rows=[];hold=[]
    for i,t in enumerate(range(start,start+(limit or len(dates)-1))):
        d=t+1; b=m['base'][t]; risk=sim.risk_at(m,t)
        elig=m['member'][t]&(m['mark'][t]>0)
        args=(score[i:i+1],elig,w,b,risk,i==0)
        if dynamic:
            goal=friction.target(*args,stats=q,t=t,nav=nav,impact=impact)
        else:
            extra=max(.0005,impact)
            goal=fixed(*args,buy=.0005+extra,sell=.001+extra)
        pred=risk.exposures(goal-b)
        assert np.min(goal)>=0 and abs(goal.sum()-1)<1e-7
        assert np.all(np.array(pred)<=[.060003,.040003,.015003,.008003])
        assert np.max(abs((goal-b)@risk.styles))<=.200003
        diag={}
        units,cash,bought,sold,fee,_=fill(e,t,w,goal,nav,mode='split_exit',impact=impact,
                                       diagnostics=diag,lot_base=b)
        g=m['growth'][d];v=units*g
        action=sim.events(v,m,d);total=v.sum()+cash
        op=np.where(np.isfinite(e['open_ratio'][d]),e['open_ratio'][d],1.)
        overnight=w@(op-1);intraday=units@(g-op);timing=(units-w)@op-(bought-sold)
        assert total>0 and cash>=-1e-10 and min(v)>=-1e-10
        assert abs(total-1-(overnight+intraday+timing+action-fee))<1e-8
        planned=np.abs(w-goal).sum()/2
        w=v/total;nav*=total
        assert abs(w.sum()+cash/total-1)<1e-8
        actual=risk.exposures(w-m['base'][d])
        hold.append(w)
        rows.append(dict(date=m['dates'][d],signal=m['dates'][t],net=total-1,gross=total-1+fee,nav=nav,
            index=m['br'][t],bought=bought,sold=sold,turnover=bought+sold,fee=fee,cash=cash/total,
            overnight=overnight,intraday=intraday,timing=timing,action=action,
            holdings=int((w>1e-9).sum()),outside=w[~m['member'][d]].sum(),target_turn=planned,
            relaxed=i>0 and planned>.10001,te=pred[0],beta=pred[1],sector=pred[2],name=pred[3],
            live_name=actual[3],live_sector=actual[2],live_beta=actual[1],**diag))
    return pd.DataFrame(rows),np.array(hold)
def original(case,model):
    name='SlowOverlay' if model=='V5' else model
    return pd.read_csv(V5R/f'{case}_{name}.csv.gz')
def read(case,model):
    if model in ['Passive','SlowRV','V5']:return original(case,model)
    return pd.read_csv(R/'runs'/f'{case}_{model}.csv.gz')
def jobs():
    return [(case,k) for case in CASES for k in NAMES[3:] if case=='guard' or k!='NightOnly']
def worker(job):
    case,k=job
    front=k.split('_')[0]
    score=old['SlowOverlay'] if front=='V5' else np.load(D/'signals6.npz')[front]
    f,h=path(score,k.endswith('_dynamic'),*CASES[case])
    assert np.array_equal(f.date,dates[1:])
    f.to_csv(R/'runs'/f'{case}_{k}.csv.gz',index=False)
    if case=='guard':
        np.savez_compressed(D/f'weights_{k}.npz',date=dates[1:],codes=m['codes'],weights=h.astype('f4'))
    return (case,k,len(f))
def smoke():
    load()
    for case in CASES:
        a,_=path(old['SlowOverlay'],False,*CASES[case],limit=12)
        b=original(case,'V5').iloc[:len(a)]
        assert np.allclose(a.to_numpy(float),b[a.columns].to_numpy(float),rtol=1e-9,atol=1e-10)
    a,_=path(old['SlowOverlay'],True,*CASES['guard'],limit=12)
    print('PASS: 3 scenarios x 12 days reproduce original records, dynamic simulation valid')
if __name__=='__main__':
    if '--smoke' in sys.argv:smoke()
    else:
        todo=jobs()
        if '--cost' in sys.argv:todo=[j for j in todo if j[1]=='V5_dynamic']
        if '--alpha' in sys.argv:todo=[j for j in todo if j[1]!='V5_dynamic']
        with ProcessPoolExecutor(min(5,len(todo)),initializer=load) as pool:
            for job in pool.map(worker,todo):print('PASS:',*job,flush=True)
