"""Export the full historical cross-section and aligned account comparisons."""
import pandas as pd
import numpy as np
import simulation as sim
from simulation import D,R
from overlay import variants

def run():
    sim.load()
    v=variants()
    dates=sim.s['dates']
    assigned=np.isfinite(v['RV5'])
    for k in v:
        assert np.array_equal(assigned,np.isfinite(v[k]))
    assert not (assigned & ~sim.m['member'][sim.m['dates']>=20240101]).any()
    delta=sim.s['Split']-sim.s['Control']
    assert np.allclose((v['Overlay']-v['RV5'])[assigned],delta[assigned],rtol=0,atol=1e-12)
    np.savez_compressed(D/'candidate_signals.npz',dates=dates,codes=sim.m['codes'],
                        increment=delta,**v)
    out=pd.DataFrame({'signal':dates[:-1],'date':dates[1:]})
    for k in ['Passive','SlowRV','SlowOverlay']:
        f=pd.read_csv(R/'runs'/f'guard_{k}.csv.gz')
        assert np.array_equal(f.date,out.date) and np.array_equal(f.signal,out.signal)
        for key in ['net','nav','cash','turnover','fee','live_name','live_sector','live_beta']:
            out[k+'_'+key]=f[key]
    out['active']=out.SlowOverlay_net-out.Passive_net
    out['increment']=out.SlowOverlay_net-out.SlowRV_net
    out['relative_return']=out.SlowOverlay_nav/out.Passive_nav-1
    out.to_csv(R/'candidate_daily.csv.gz',index=False)
    data=pd.read_csv(R/'candidate_daily.csv.gz')
    tab=pd.read_csv(R/'guard_tests.csv').query("case=='guard'").set_index('base')
    assert np.isclose(data.active.mean()*252,tab.loc['Passive','delta'])
    assert np.isclose(data.increment.mean()*252,tab.loc['SlowRV','delta'])
    print('PASS: exported candidate scores and daily account comparison',assigned.sum(),len(out))

if __name__=='__main__':run()
