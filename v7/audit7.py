"""Validate frozen V7 ledgers and reproduce the candidate statistics independently."""
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from base7 import D,R
from replay import CASES,read,jobs
from risk7 import ANCHORS,VARIANTS
from stress7 import EXTRA,stressjobs


def validate():
    scenarios={**CASES,**EXTRA}
    todo=jobs()+[('guard',k+v) for k in ANCHORS for v in VARIANTS]
    todo.extend(j for j in stressjobs() if j[0]!='guard')
    assert len(set(todo))==len(todo)==29
    sig=np.load(D/'signals7.npz')
    dates=sig['date']
    assert len(dates)==702 and tuple(dates[[0,-1]])==(20240103,20261127)
    assert (np.diff(dates)>0).all()
    stress=pd.read_csv(R/'stress.csv').set_index(['case','model'])
    for case,key in todo:
        f=read(case,key)
        assert np.array_equal(f.date,dates) and np.array_equal(f.prior_close.iloc[1:],dates[:-1])
        early=key in ('Passive','Shift','ShiftGuard','ShiftProtect')
        assert (f.decision_hhmm==(1500 if early else 940)).all()
        assert np.array_equal(f.decision,f.prior_close if early else f.date)
        assert (f.cash>=-1e-10).all() and (f.fee>=0).all() and (f.turnover>=0).all()
        np.testing.assert_allclose(f.nav,scenarios[case][0]*np.cumprod(1+f.net),rtol=1e-10)
        np.testing.assert_allclose(f.net,f.overnight+f.intraday+f.timing+f.action-f.fee,atol=1e-10)
        if case=='guard':
            b=np.load(D/f'weights_{key}.npz')
            assert np.array_equal(b['date'],dates) and np.array_equal(b['codes'],sig['codes'])
            assert b['weights'].min()>=-1e-9
            np.testing.assert_allclose(b['weights'].sum(1)+f.cash,1,rtol=0,atol=1e-6)
        if (case,key) in stress.index:
            ref=read(case,'Passive')
            assert np.array_equal(ref.date,dates)
            np.testing.assert_allclose(252*(f.net-ref.net).mean(),stress.loc[(case,key),'active'],atol=1e-10)
    print('PASS: 29 ledgers, 702 days, budgets, timestamps, attribution and stress excess returns')
    daily=pd.read_csv(R/'comparison_daily.csv.gz')
    assert np.array_equal(daily.date,dates)
    for k in ('Early','Main','Open5Guard'):
        a,b=read('guard',k),read('guard','EarlyPassive' if k=='Early' else 'Passive')
        assert np.array_equal(a.date,dates) and np.array_equal(b.date,dates)
        np.testing.assert_allclose(daily[k+'_active'],a.net-b.net,atol=1e-12)
        np.testing.assert_allclose(daily[k+'_relative'],a.nav/b.nav-1,atol=1e-10)
    ref=pd.read_csv(R/'candidate_ci.csv').query('lag==10').set_index('base')
    x=daily.Open5Guard_active.to_numpy()
    for base,diff in [('passive',x),('V6_early',x-daily.Early_active.to_numpy())]:
        n=len(diff)
        # Overlapping 11-day sums with zero padding exactly reproduce the Bartlett kernel.
        sums=np.convolve(diff-diff.mean(),np.ones(11),mode='full')
        se=np.linalg.norm(sums)/np.sqrt(11)/n
        p=2*t.sf(abs(diff.mean()/se),df=n-1)
        np.testing.assert_allclose([252*diff.mean(),p],ref.loc[base,['mean','p']],rtol=0,atol=1e-10)
        print('HAC10',base,'annual',round(diff.mean()*252,8),'p',round(p,8))
    tests=pd.read_csv(R/'all_tests.csv')
    assert len(tests)==63 and tests.n.eq(len(dates)).all()
    p=tests.sort_values('p')
    adj=np.minimum(1,np.maximum.accumulate(p.p.to_numpy()*np.arange(len(p),0,-1)))
    np.testing.assert_allclose(adj,p.holm,atol=1e-10)
    gate=json.loads((R/'multiplicity.json').read_text())
    assert gate['n_tests']==len(p) and gate['bh_fdr_significant_count']==sum(p.BH<.05)
    assert gate['bonferroni_significant_count']==sum(p.bonferroni<.05)
    for row in p.itertuples():
        item=gate['per_test'][row.case+'_'+row.name]
        assert abs(item['t_stat']-row.t_stat)<1e-5 and abs(item['p_value']-row.p)<1e-5
    print('PASS: independent HAC10, Holm, graph data and recorded multiplicity report agree')
    print('Statistical verdict:',gate['verdict'],'| Holm < 0.05:',sum(p.holm<.05),'of',len(p))


if __name__=='__main__':
    validate()
