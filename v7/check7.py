"""Audits on archived inputs and prefixes; no network, retraining or data update."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from base7 import ROOT,R,B,C,D,rows
from labels7 import HORIZONS
from combine7 import inputs,compute
from cloud7 import run
import replay as rp
from replay import pf
from friction import prepare
from morning import self_test
from stats_utils import newey_west_tstat

def validate():
    run('verify');self_test()
    m,i,t,d,s=rows();w=np.load(D/'windows.npz')
    a=np.load(D/'panel7.npz');y=np.load(D/'realized.npz');q=np.load(D/'pred7.npz')
    date=m['dates'][d];end=a['end']
    assert np.array_equal(date,q['date']) and np.array_equal(a['stock'],q['stock'])
    assert np.all(np.isfinite(q['pred'])==(date[:,None]>=20230101))
    assert q['audit'].shape==(16,6)
    for yr,key,n,last,first,ntest in q['audit']:
        j=[0,1,2,1][key]
        tr=(end[:,j]<yr*10000+101)&np.isfinite(a['y'][:,j])
        assert (date[tr]<end[tr,j]).all() and tr.sum()==n and last==end[tr,j].max()<yr*10000+101<=first
        assert (date//10000==yr).sum()==ntest
    print('PASS: 4 model specifications x 4 years, label maturity and row keys')
    rp.load();e=pf.e
    assert np.allclose(e['exit_ratio'][1:],np.where(m['member'][:-1],w['sell_ratio'][1:],e['open_ratio'][1:]),equal_nan=True)
    for j,h in enumerate(HORIZONS):
        k=np.arange(0,len(d),47);k=k[d[k]+h<len(m['dates'])]
        b=d[k];u=s[k];f=b+h
        prices=pf.m['mark'][f-1,u]*w['sell_ratio'][f,u]/(pf.m['mark'][b-1,u]*w['buy_ratio'][b,u])-1
        assert np.allclose(prices,y['ret'][k,j],equal_nan=True,atol=2e-10,rtol=0)
        assert np.array_equal(m['dates'][f],end[k,j])
    print('PASS: independently marked VWAP entry, three subsequent exits and preassigned removals')
    s7=np.load(D/'signals7.npz')
    assert np.array_equal(s7['date'],pf.dates[1:])
    args=inputs();stop=20250102
    args[-1][date>stop]=999
    args[4][args[0]>stop]=999
    prefix=compute(*args,stop=stop)
    for k,z in prefix.items():np.testing.assert_allclose(z,s7[k][:len(z)],rtol=0,atol=1e-12,equal_nan=True)
    morning=np.load(D/'morning.npz')
    mask=~morning['ready'][np.searchsorted(m['dates'],s7['date'])]
    np.testing.assert_array_equal(s7['Main'][mask],s7['Shift'][mask])
    assert np.array_equal(np.isfinite(s7['Main']),np.isfinite(rp.original))
    print('PASS: future perturbation, same-day gate, fallback scores and no outcome selection')
    for c,k in rp.jobs():
        f=rp.read(c,k)
        assert np.array_equal(f.date,pf.dates[1:]) and np.array_equal(f.prior_close,pf.dates[:-1])
        assert (f.cash>=-1e-10).all() and np.allclose(f.nav,rp.CASES[c][0]*(1+f.net).cumprod(),rtol=1e-10)
        if c=='guard':
            b=np.load(D/f'weights_{k}.npz');wt=b['weights']
            assert np.array_equal(b['date'],f.date) and np.array_equal(b['codes'],m['codes'])
            assert np.allclose(wt.sum(1)+f.cash,1,atol=1e-6,rtol=0) and wt.min()>=-1e-9
            for day,(old,_,_) in pf.sim.EVENTS.items():
                assert not wt[f.date>=day,list(m['codes']).index(old)].any()
    print('PASS: 13 portfolio paths, budgets, inventory, conversions, net returns')
    n=15
    obs=rp.read('guard','Main').iloc[:n]
    g,hold=pf.path(s7['Main'],True,*rp.CASES['guard'],limit=n)
    assert np.allclose(g.net,obs.net,atol=1e-10,rtol=0)
    assert np.allclose(hold,np.load(D/'weights_Main.npz')['weights'][:n],rtol=0,atol=1e-7)
    k=np.searchsorted(m['dates'],pf.dates[n])
    e2=e.copy()
    for key in ['buy_amount','sell_amount']:
        e2[key]=e[key].copy();e2[key][k:]*=.001
    pf.q=prepare(pf.m,e2)
    pf.m['growth'][k]*=1.25;pf.m['member'][k]=False
    alt,_=pf.path(s7['Main'],True,*rp.CASES['guard'],limit=n)
    cols=['bought','sold','fee']
    assert np.allclose(alt[cols],obs[cols],rtol=0,atol=1e-10)
    print('PASS: truncated replay and unknown execution-day close, membership and liquidity perturbations')
    raw=pd.read_csv(R/'daily.csv.gz').query("case=='guard'").pivot(index='date',columns='model',values='active')
    primary=pd.read_csv(R/'primary.csv')
    for j,v in enumerate((raw.Main,raw.Main-raw.Early)):
        stats=newey_west_tstat(v*252,10)
        assert abs(stats['p_value']-primary.p.iloc[j])<1e-9 and abs(stats['mean']-primary.delta.iloc[j])<1e-10
    print('PASS: primary paired excess returns and HAC p-values')
if __name__=='__main__':validate()
