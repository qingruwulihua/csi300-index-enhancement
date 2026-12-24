"""Post-hoc experiment. Keep the V4 RV5 score and add only the new residual information."""
import simulation as sim
from simulation import D,R,ROOT
from analysis import test,holm,ic
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
def variants():
    old=sim.steps_for('RV5')[:,0]
    extra=sim.s['Split']-sim.s['Control']
    def sm(a):
        return np.where(np.isfinite(a),pd.DataFrame(a).ewm(span=3,adjust=False).mean().to_numpy(),np.nan)
    return {'RV5':old,'Overlay':old+extra,'SlowRV':sm(old),'SlowOverlay':sm(old+extra)}
cases={'same':dict(),'hurdle':dict(penalty=.0005),'100m':dict(capital=1e8,penalty=.0005),'slip5':dict(impact=.0005)}
def one(job):
    g,k=job
    if k=='RV5' and g=='same':
        f=pd.read_csv(R/'runs/main_RV5.csv.gz')
    else:
        f,w=sim.path(sim.m,sim.e,variants()[k][:,None],**cases[g])
    f['model']=k;f['scenario']=g
    f.to_csv(R/"runs"/f"overlay_{g}_{k}.csv.gz",index=False)
    return f
def run():
    todo=[(g,k) for g in cases for k in (['RV5','Overlay','SlowRV','SlowOverlay'] if g=='same' else ['SlowRV','SlowOverlay'])]
    with ProcessPoolExecutor(5,initializer=sim.load) as ex:
        fs=dict(zip(todo,ex.map(one,todo)))
    sim.load();alpha=variants()
    raw=np.load(sim.V/'raw.npy')[:,1];p=np.load(sim.V/'panel.npz')
    y=np.full_like(sim.m['open'],np.nan);y[p['day'],p['stock']]=raw
    y=y[sim.m['dates']>=20240101][:-4]
    icv={k:pd.Series(ic(v[:-4],y)) for k,v in alpha.items()}
    pd.concat(icv,axis=1).assign(date=sim.s['dates'][:-4]).to_csv(R/'overlay_ic.csv',index=False)
    summary=[];tests=[];annual=[]
    for (g,k),f in fs.items():
        case={'same':'main','hurdle':'main'}.get(g,g)
        passive=pd.read_csv(R/'runs'/f'{case}_Passive.csv.gz')
        assert np.array_equal(passive.date,f.date)
        f['active']=f.net-passive.net
        f['relative_gross']=f.gross-passive.gross
        f['extra_fee']=f.fee-passive.fee
        a=f.active
        summary.append(dict(scenario=g,model=k,rankic=icv[k].mean(),net=a.mean()*252,te=a.std()*252**.5,ir=a.mean()/a.std()*252**.5,
            gross=f.relative_gross.mean()*252,fees=f.extra_fee.mean()*252,turnover=f.turnover.mean()*252,cash=f.cash.mean(),
            p_passive=test(f.net,passive.net,252)['p'],excess_price=(f.net-f['index']).mean()*252))
        for year,v in f.groupby(f.date//10000):
            annual.append(dict(scenario=g,model=k,year=year,active=v.active.mean()*252,turnover=v.turnover.mean()*252))
        if 'Overlay' in k:
            base='SlowRV' if k=='SlowOverlay' else 'RV5'
            tests.append(dict(scenario=g,model=k,base=base,metric='net',**test(f.net,fs[g,base].net,252)))
            if g=='same':
                tests.append(dict(scenario=g,model=k,base=base,metric='ic',**test(icv[k],icv[base])))
    pd.concat(fs.values(),ignore_index=True).to_csv(R/'overlay_daily.csv.gz',index=False)
    pd.DataFrame(summary).to_csv(R/'overlay.csv',index=False)
    pd.DataFrame(annual).to_csv(R/'overlay_year.csv',index=False)
    holm(pd.DataFrame(tests)).to_csv(R/'overlay_tests.csv',index=False)
    print(pd.DataFrame(summary).round(5).to_string(index=False))
if __name__=='__main__':run()
