"""Cross-file verification, pre-trade invariance, and calibrated direction diagnostics."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import simulation as sim
from simulation import R,D
from overlay import variants
from analysis import test

def run():
    sim.load()
    a=variants()
    ref=pd.read_csv(R/'runs/guard_SlowOverlay.csv.gz')
    ctrl=pd.read_csv(R/'runs/guard_SlowRV.csv.gz')
    bench=pd.read_csv(R/'runs/guard_Passive.csv.gz')
    assert len(ref)==702 and np.array_equal(ref.signal,sim.s['dates'][:-1])
    assert np.array_equal(ref.date,ctrl.date) and np.array_equal(ref.date,bench.date)
    for name,g in [('SlowOverlay',ref),('SlowRV',ctrl)]:
        f,w=sim.path(sim.m,sim.e,a[name][:,None],limit=15,penalty=.0005,lot_guard=True)
        assert np.allclose(g.net[:15],f.net,rtol=0,atol=1e-10)
        assert np.allclose(w,np.load(D/f'guard_{name}.npz')['weights'][:15],rtol=0,atol=1e-7)
    # Changing a later observation must leave all preceding smoothed signals intact.
    sim.s['Split'][200:]=99
    assert np.allclose(a['SlowOverlay'][:200],variants()['SlowOverlay'][:200],equal_nan=True)
    start=np.searchsorted(sim.m['dates'],20240101)
    sim.m['growth'][start+15]*=1.2
    sim.m['member'][start+15]=False
    f,_=sim.path(sim.m,sim.e,a['SlowOverlay'][:,None],limit=15,penalty=.0005,lot_guard=True)
    assert np.allclose(f[['bought','sold','fee']],ref[['bought','sold','fee']].iloc[:15],rtol=0,atol=1e-10)
    print('PASS: guarded positions and fills, truncated replay, unknown future perturbations')
    vals=[]
    for k,b in [('SlowRV',ctrl),('Passive',bench)]:
        for year,idx in [('all',ref.index),*ref.groupby(ref.date//10000).groups.items()]:
            gap={v:(ref.loc[idx,v]-b.loc[idx,v]).mean()*252 for v in
                 ['overnight','intraday','timing','action','gross','fee','net','turnover']}
            assert abs(gap['net']-gap['gross']+gap['fee'])<1e-10
            vals.append(dict(base=k,year=year,days=len(idx),**gap))
    pd.DataFrame(vals).to_csv(R/'guard_attribution.csv',index=False)
    t=pd.read_csv(R/'guard_tests.csv')
    z=test(ref.net,ctrl.net,252)
    row=t.query("case=='guard' & base=='SlowRV'").iloc[0]
    for k in z:assert abs(row[k]-z[k])<1e-10
    # The shared coefficients enter both 3-day legs via the same regressors.
    # Tree and Net regressors differ by leg and are deliberately excluded.
    c=pd.read_csv(R/'calibration.csv.gz')
    s=c.query("model=='Split' and leg>=2").groupby('date')[['daily','short','rv5','low60']].sum()
    out=[]
    for year,g in s.groupby(s.index//10000):
        for name,y in g.items():
            out.append(dict(year=year,feature=name,mean_bp=y.mean()*1e4,negative_share=(y<0).mean()))
    pd.DataFrame(out).to_csv(R/'calibration_by_year.csv',index=False)
    yy=np.load(sim.V/'raw.npy')[:,1]
    p=np.load(sim.V/'panel.npz')
    check=pd.read_csv(R/'overlay_ic.csv')
    assert len(check)==699 and np.array_equal(check.date,sim.s['dates'][:-4])
    for i in range(0,699,17):
        match=p['date']==check.date.iloc[i]
        for name in ['SlowOverlay','SlowRV']:
            r=spearmanr(a[name][i,p['stock'][match]],yy[match],nan_policy='omit').statistic
            assert abs(check[name].iloc[i]-r)<1e-7
    print('PASS: guarded paired test, leg attribution, 84 direct smoothed signal RankIC checks')

if __name__=='__main__':run()
