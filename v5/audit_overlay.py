"""Reconcile exploratory paths, examine cash mismatch and isolate turnover hurdle."""
import sys
import numpy as np
import pandas as pd
import simulation as sim
from simulation import R,D
from overlay import variants,cases
from analysis import test,holm

def audit(replay=False):
    o=pd.read_csv(R/'overlay_daily.csv.gz')
    stats=pd.read_csv(R/'overlay.csv').set_index(['scenario','model'])
    groups={k:g.reset_index(drop=True) for k,g in o.groupby(['scenario','model'])}
    assert len(groups)==len(stats)==10
    result=[]
    for (case,method),g in groups.items():
        baseline=case if case in ('100m','slip5') else 'main'
        b=pd.read_csv(R/'runs'/f'{baseline}_Passive.csv.gz')
        assert len(g)==702 and g.date.is_unique and np.array_equal(b.date,g.date)
        assert np.array_equal(g.signal.iloc[1:],g.date.iloc[:-1])
        assert np.allclose(g.net,g.gross-g.fee,rtol=0,atol=1e-11)
        assert np.allclose(g.gross,g.intraday+g.overnight+g.timing+g.action,rtol=0,atol=1e-11)
        assert np.allclose(g.nav,(1+g.net).cumprod()*cases[case].get('capital',1e7),rtol=1e-10)
        assert (g.cash>=-1e-9).all() and np.allclose(g.active,g.net-b.net,atol=1e-11)
        assert abs(g.active.mean()*252-stats.loc[(case,method),'net'])<1e-10
        relative=(1+g.net).cumprod()/(1+b.net).cumprod()
        # First opening starts entirely in cash on both sides. For sensitivity
        # only, attribute previous close cash differences at price index returns.
        cash_proxy=(b.cash-g.cash).shift(fill_value=0)*g['index']
        result.append(dict(scenario=case,model=method,passive_cash=b.cash.mean(),cash=g.cash.mean(),
             cash_proxy=cash_proxy.mean()*252,adjusted_net=(g.active-cash_proxy).mean()*252,
             max_dd=(relative/relative.cummax().clip(lower=1)-1).min(),relative_return=relative.iloc[-1]-1,
             avg_names=g.holdings.mean(),name_gt_1pp=(g.live_name>.010001).sum(),
             sector_gt_2pp=(g.live_sector>.020001).sum(),beta_gt_005=(g.live_beta>.050001).sum(),
             max_name=g.live_name.max(),max_sector=g.live_sector.max(),max_beta=g.live_beta.max(),
             median_name=g.live_name.median(),target_name=g.name.max(),soft_turn_days=g.relaxed.sum()))
    print('PASS: 10 overlay rows, dated passive matching, cash, NAV, performance and attribution')
    df=pd.DataFrame(result)
    df.to_csv(R/'overlay_diagnostics.csv',index=False)
    print(df.query("scenario=='hurdle'").round(5).to_string(index=False))
    records=[]
    for m in ['SlowOverlay','SlowRV']:
        g=groups['hurdle',m];b=groups['same',m]
        z={k:(g[k]-b[k]).mean()*252 for k in ('turnover','gross','fee','overnight','intraday','timing','action')}
        records.append(dict(model=m,**z,**test(g.net,b.net,252)))
    res=holm(pd.DataFrame(records))
    print(res.round(6).to_string(index=False))
    res.to_csv(R/'hurdle_tests.csv',index=False)
    g=groups['hurdle','SlowOverlay']
    fn=D/'hold_SlowOverlay.npz'
    if replay:
        sim.load()
        f,w=sim.path(sim.m,sim.e,variants()['SlowOverlay'][:,None],**cases['hurdle'])
        assert np.array_equal(f.date,g.date)
        assert np.allclose(f[['net','cash','turnover','fee']],g[['net','cash','turnover','fee']],atol=1e-10,rtol=0)
        np.savez_compressed(fn,date=f.date,codes=sim.m['codes'],weights=w.astype('f4'))
        print('PASS: full 702-day candidate replay')
    with np.load(fn) as w:
        assert np.array_equal(w['date'],g.date)
        assert np.allclose(w['weights'].sum(1)+g.cash,1,rtol=0,atol=1e-6)
        assert (w['weights']>=-1e-9).all()
        for day,(old,new,_) in sim.EVENTS.items():
            assert not w['weights'][w['date']>=day,list(w['codes']).index(old)].any()
        print('PASS: daily holdings and cash, merger exits')
if __name__=='__main__':
    audit('--replay' in sys.argv)
