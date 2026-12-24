"""Independent, small and falsifiable regressions, in addition to execution.py tests."""
import numpy as np,pandas as pd
from scipy.stats import spearmanr
import simulation as sim
from simulation import D,V,R
from signals import data,forecast
from retrieve import verify
from analysis import ic,test,holm
def check():
    verify()
    sim.load()
    p,t,x=data()
    net=np.load(D/'net5.npz')['pred'];tree=np.load(D/'tree5.npz')['pred']
    assert np.array_equal(np.load(D/'feat5.npz')['date'],p['date'])
    assert np.all(np.isfinite(net)==(p['date'][:,None]>=20230101))
    for j in range(4):
        ix=np.arange(0,len(x),83)
        assert (p['end'][ix,j]==np.r_[sim.m['dates'],99999999][np.minimum(len(sim.m['dates']),p['day'][ix]+j+1)]).all()
    logs=pd.read_csv(R/'calibration.csv.gz')
    assert (logs.last_end<logs.date).all() and len(logs)==703*16
    print('PASS: input hashes, row keys, CNN forecasts, maturity dates, 11248 rolling regressions')
    # Disturb unknown returns and future predictions, then recompute an overlapping prefix.
    cutoff=20250102
    t['raw'][p['end']>=cutoff]=99
    for v in (net,tree,x):v[p['date']>cutoff]=np.nan
    _,out,_=forecast(p,t,x,tree,net,until=cutoff)
    dates=sim.s['dates']
    take=(p['date']>=20240101)&(p['date']<=cutoff)
    for name,y in out.items():
        assert np.allclose(sim.l[name][np.searchsorted(dates,p['date'][take]),p['stock'][take]],y[take],atol=1e-12)
    print('PASS: forecasts to 20250102 unchanged after future prediction and outcome perturbations')
    alpha=pd.read_csv(R/'alpha_daily.csv.gz')
    raw=np.load(V/'raw.npy')[:,1]
    for i in range(0,699,21):
        rows=p['date']==dates[i]
        for name in ['RV5','Split','Fusion','Control']:
            r=spearmanr(sim.s[name][i,p['stock'][rows]],raw[rows],nan_policy='omit').statistic
            assert abs(alpha.query("model==@name & metric=='total' & date==@dates[@i]").ic.item()-r)<1e-7
    f=pd.read_csv(R/'daily.csv.gz')
    for (case,name),g in f.groupby(['scenario','model']):
        assert len(g)==702 and (g.signal.to_numpy()==dates[:-1]).all()
        assert np.allclose(g.nav.to_numpy(),(1+g.net).cumprod()*sim.SCENARIOS[case].get('capital',1e7))
        assert (g.cash>=-1e-9).all()
        assert np.allclose(g.active,g.delta_gross-g.delta_fee)
        assert np.allclose(g.gross,g.overnight+g.intraday+g.timing+g.action)
        if case=='main':
            w=np.load(D/f'hold_{name}.npz')
            assert np.allclose(w['weights'].sum(1)+g.cash,1,atol=1e-6)
            for day,(old,new,_) in sim.EVENTS.items():
                i=np.where(sim.m['codes']==old)[0][0]
                assert not w['weights'][w['date']>=day,i].any()
    print('PASS: 136 independent Spearman checks, 30 paths, NAV, action transfers and attribution')
    steps=sim.steps_for('Split_2')
    short,_=sim.path(sim.m,sim.e,steps,limit=15)
    full=f.query("scenario=='main' & model=='Split_2'").iloc[:15]
    assert np.allclose(short.net,full.net,atol=1e-10)
    start=np.searchsorted(sim.m['dates'],20240101)
    sim.m['growth'][start+15]*=1.2
    sim.m['member'][start+15]=False
    changed,_=sim.path(sim.m,sim.e,steps,limit=15)
    assert np.allclose(short[['bought','sold','fee']],changed[['bought','sold','fee']])
    print('PASS: 15-day truncation and execution-day close/member perturbation')
def extra_tests():
    vals=[]
    for j in [0,1,2,3]:
        y=sim.l['raw'][:-(j+1),:,j]
        ref=pd.Series(ic(sim.l['Split'][:len(y),:,j],y))
        for k in ['A1','Daily','Fusion','RV5','Low60']:
            vals2=pd.Series(ic(sim.s[k][:len(y)],y))
            vals.append(dict(label=['day1','night1','day3','night3'][j],base=k,split_ic=ref.mean(),base_ic=vals2.mean(),**test(ref,vals2)))
    holm(pd.DataFrame(vals)).to_csv(R/'leg_baselines.csv',index=False)
if __name__=='__main__':
    check()
    extra_tests()
