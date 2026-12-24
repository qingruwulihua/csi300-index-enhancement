"""Validate time alignment, independent IC, projection, replay, and future perturbations."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,rankdata
from build import D,A,B,R,ROOT
from remote6 import action
import signals6 as sg
import portfolio6 as pf
import friction

def verify():
    action('verify')
    a,b=np.load(D/'b6.npz'),np.load(D/'pred6.npz')
    audit=b['audit']
    assert audit.shape==(16,6)
    date=a['date'];end=a['end'];labels=a['y']
    for year,j,n,last,first,ntest in audit:
        ix=[0,1,2,0][j]
        tr=(end[:,ix]<year*10000+101)&np.isfinite(labels[:,ix])
        assert last==end[tr,ix].max()<year*10000+101<=first and n==tr.sum()
        test=date//10000==year
        assert test.sum()==ntest and date[test].min()==first
        assert np.isfinite(b['pred'][test,j]).all()
    print('PASS: 16 model/year blocks, maturity, coverage, 2 seeds each')
    pf.load()
    m=pf.m; s=np.load(D/'signals6.npz')
    p,z,daily,prev,pred,real=sg.inputs()
    ix=np.arange(0,len(date),43)
    t=p['day'][ix];stock=p['stock'][ix];ok=t+4<len(m['dates'])
    t=t[ok];stock=stock[ok]
    assert np.array_equal(m['dates'][t+4],end[ix[ok],0])
    raw=sum(m['open'][t+i+1,stock]-m['close'][t+i,stock] for i in [1,2,3])/m['open'][t+1,stock]
    assert np.allclose(raw,z['raw'][ix[ok],3],atol=1e-12,equal_nan=True)
    ad=pd.read_csv(R/'alpha_daily.csv.gz')
    assert np.array_equal(date,p['date'])
    for i,dt in enumerate(s['dates'][:-4:17]):
        g=np.flatnonzero(date==dt);j=p['stock'][g];y=z['raw'][g,3]
        yy=(rankdata(y,nan_policy='omit')-.5)/np.isfinite(y).sum()
        assert np.allclose(labels[g,0],(yy-.5)*12**.5,equal_nan=True,atol=1e-6)
        for k in ('Night','Base3','Full3','NightResidual'):
            r=spearmanr(s[k][i*17,j],y,nan_policy='omit').statistic
            ic=ad.query("date==@dt & metric=='night3' & model==@k").ic.item()
            assert abs(r-ic)<1e-8
    print('PASS: independently reconstructed held gaps, training labels, 168 Spearman checks')
    # No unreleased outcomes or future features can drive the estimated tilt.
    cutoff=20250102
    z['raw'][p['end']>=cutoff]=999
    real[p['end'][:,3]>=cutoff]=999
    for x in (prev,daily,pred):x[date>cutoff]=123.
    out,log=sg.calculate(p,z,daily,prev,pred,real,stop=cutoff)
    rows=(date>=20240101)&(date<=cutoff)
    observed=s['dates']<=cutoff
    for name in ['Joint','NightOnly']:
        v=np.full_like(s[name][observed],np.nan)
        v[np.searchsorted(s['dates'],date[rows]),p['stock'][rows]]=out[name][rows]
        filtered=pd.DataFrame(v).ewm(span=5,adjust=False).mean().to_numpy()
        score=np.where(np.isfinite(v),filtered,np.nan)+pf.old['SlowOverlay'][observed]
        np.testing.assert_allclose(score,s[name][observed],atol=1e-11,rtol=0,equal_nan=True)
    l=pd.read_csv(R/'rolling.csv.gz')
    assert (l.last_mature<l.date).all() and len(l)==1406
    print('PASS: 1,406 rolling fits, maturity cutoff and future-label perturbation through 20250102')
    for case,k in pf.jobs():
        f=pf.read(case,k)
        assert np.array_equal(f.date,s['dates'][1:]) and np.array_equal(f.signal,s['dates'][:-1])
        assert np.allclose(f.net,f.overnight+f.intraday+f.timing+f.action-f.fee,atol=1e-10)
        assert np.allclose(f.nav,(1+f.net).cumprod()*pf.CASES[case][0],rtol=1e-10)
        if case=='guard':
            w=np.load(D/f'weights_{k}.npz')
            assert np.array_equal(w['date'],f.date) and np.array_equal(w['codes'],m['codes'])
            assert (w['weights']>=-1e-9).all()
            np.testing.assert_allclose(w['weights'].sum(1)+f.cash,1,rtol=0,atol=1e-6)
            for day,(old,_,_) in pf.sim.EVENTS.items():
                assert not w['weights'][w['date']>=day,list(w['codes']).index(old)].any()
    print('PASS: 10 new paths, full NAV accounting, main holdings including conversions')
    k='Joint_dynamic';n=14
    f=pf.read('guard',k).iloc[:n]
    predicted=s['Joint']
    target,hold=pf.path(predicted,True,*pf.CASES['guard'],limit=n)
    assert np.allclose(f.net,target.net,rtol=0,atol=1e-10)
    assert np.allclose(hold,np.load(D/f'weights_{k}.npz')['weights'][:n],rtol=0,atol=1e-7)
    d=np.searchsorted(m['dates'],s['dates'][n])
    m['growth'][d]*=1.07
    # Alter future liquidity information for planning only, holding actual fills fixed.
    e2=dict(pf.e)
    for side in ['buy_amount','sell_amount']:
        e2[side]=e2[side].copy();e2[side][d:]*=.0001
    pf.q=friction.prepare(m,e2)
    m['member'][d]=False
    altered,_=pf.path(predicted,True,*pf.CASES['guard'],limit=n)
    cols=['bought','sold','fee']
    np.testing.assert_allclose(f[cols],altered[cols],rtol=0,atol=1e-10)
    print('PASS: independent 14-day replay and unseen price, membership, projected liquidity perturbations')
if __name__=='__main__':verify()
