"""Post hoc timing decomposition. Reprice recorded changes in inventory, never the fills."""
from argparse import ArgumentParser
from pathlib import Path
from types import FunctionType
import sys
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
cli=ArgumentParser()
cli.add_argument('--root',type=Path,default=here.parents[1])
cli.add_argument('--smoke',action='store_true')
args=cli.parse_args()
root=args.root.resolve()
sys.path[:0]=[str(root/'v7'),str(root/'src')]
from replay import pf, load
from stats_utils import newey_west_tstat, moving_block_bootstrap_ci
from morning import bars
load()
m,e=pf.m,pf.e
dates=m['dates']
# Reuse the V7 validity filters. For 09:45, shift only the timestamp of that
# bar into the slot checked by bars(); no signals or fills are changed.
marks={k:np.full_like(e['scale'],np.nan) for k in (940,945)}
for j,code in enumerate(m['codes']):
    frame=pd.read_parquet(root/'data/raw/baostock_5m'/f'{code}.parquet')
    t=frame.time.to_numpy(np.int64)
    for k in marks:
        sel=(t%10**9==k*100000)
        sub=frame.loc[sel].copy()
        sub['time']=t[sel]-(k-940)*100000
        marks[k][:,j]=bars(sub,dates,code)[:,1,5]*e['scale'][:,j]
print('Loaded marks', {k:int(np.isfinite(v).sum()) for k,v in marks.items()},flush=True)
n=12 if args.smoke else 702
def replay_one(name):
    recorded=[]
    def collect(ee,t,w,goal,nav,**kw):
        ans=pf.fill(ee,t,w,goal,nav,**kw)
        units,_,bought,sold,_,_=ans
        d=t+1
        delta=units-w
        op=np.where(np.isfinite(ee['open_ratio'][d]),ee['open_ratio'][d],1.)
        ordinary=ee['member'][t]
        traded=ordinary & (np.abs(delta)>1e-12)
        row={'date':dates[d],'open':delta@op-(bought-sold),'ordinary':traded.sum()}
        for k,v in marks.items():
            good=np.isfinite(v[d])&(v[d]>0)
            mark=np.where(ordinary&good,v[d],op)
            row[f'miss{k}']=(traded&~good).sum()
            row[f'pre{k}']=delta@(op-mark)
            row[f'post{k}']=delta@mark-(bought-sold)
            assert abs(row['open']-row[f'pre{k}']-row[f'post{k}'])<1e-12
        recorded.append(row)
        return ans
    # Only this local copy observes fill outputs. Keep frozen modules intact.
    fn=pf.path
    path=FunctionType(fn.__code__,dict(fn.__globals__,fill=collect),fn.__name__,fn.__defaults__)
    sim,weights=path(np.load(root/'data/v7/signals7.npz')[name],True,1e7,0.,limit=n)
    ledger=pd.read_csv(root/f'reports/v7/runs/guard_{name}.csv.gz').iloc[:n]
    detail=pd.DataFrame(recorded)
    np.testing.assert_array_equal(ledger.date,detail.date)
    for key in ['net','bought','sold','fee','overnight','intraday','timing','action','cash']:
        np.testing.assert_allclose(sim[key],ledger[key],rtol=0,atol=1e-10)
    np.testing.assert_allclose(detail.open,ledger.timing,rtol=0,atol=1e-10)
    np.testing.assert_allclose(weights,np.load(root/f'data/v7/weights_{name}.npz')['weights'][:n],rtol=0,atol=1e-7)
    detail['net']=sim.net
    print(name,'PASS',n,detail[['ordinary','miss940','miss945']].sum().to_dict(),flush=True)
    return detail.set_index('date')
o=replay_one('Open5')
p=replay_one('Prior5')
if args.smoke: sys.exit()
diff=o-p
diff['other']=diff.net-diff.open
book=pd.concat([pd.read_csv(root/'reports/v7'/z).query("case=='guard'") for z in ('daily.csv.gz','risk_daily.csv.gz')])
a=book.pivot(index='date',columns='model',values='active')
diff['interaction']=(a.Open5Guard-a.ShiftGuard)-(a.Open5-a.Shift)
np.testing.assert_allclose(diff.net,a.Open5-a.Prior5,atol=1e-10)
out=[]
labels={'open':'开盘至成交','pre940':'开盘至 09:40','post940':'09:40 至成交','pre945':'开盘至 09:45','post945':'09:45 至成交','other':'除时点外各项','net':'净收益差','interaction':'约束与信号交互'}
for key in labels:
    z=diff[key]*252*100
    h=newey_west_tstat(z,10)
    b=moving_block_bootstrap_ci(z,20,3000,42)
    out.append(dict(key=key,pp=h['mean'],p=h['p_value'],lo=h['ci95_low'],hi=h['ci95_high'],
                    boot_lo=b['ci95_low'],boot_hi=b['ci95_high'],**{str(y):g.mean() for y,g in z.groupby(z.index//10000)}))
res=pd.DataFrame(out)
ix=res.p.to_numpy().argsort()
res.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(res.p.to_numpy()[ix]*np.arange(len(ix),0,-1)))
print(res.to_string(index=False),flush=True)
(here/'tables').mkdir(exist_ok=True)
res.to_csv(here/'tables/decision.csv',index=False)
o.add_prefix('Open5_').join(p.add_prefix('Prior5_')).to_csv(here/'tables/decision_daily.csv',float_format='%.16g')
def prob(p):
    return r'$<0.001$' if p<.001 else f'{p:.3f}'
def interval(lo,hi):
    return f'$[{lo:.3f},\\,{hi:.3f}]$'
lines=[]
for i,row in res.iterrows():
    if i in (1,3,5):lines.append(r'\midrule')
    vals=[labels[row.key],'$%.3f$'%row.pp,interval(row.lo,row.hi),interval(row.boot_lo,row.boot_hi),prob(row.p),prob(row.holm)]
    lines.append(' & '.join(vals)+r' \\')
(here/'tables/decision.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
# Sensitivity for the text: exclude affected dates only in this diagnostic.
for k,days,expected in [(940,3,.0533128988),(945,1,.0036684011)]:
    missing=o[f'miss{k}']+p[f'miss{k}']>0
    post=(o[f'post{k}']-p[f'post{k}'])*25200.
    assert missing.sum()==days
    assert np.isclose(post[~missing].mean(),expected,atol=1e-8)
    print('Excluding incomplete reference dates',k,days,post[~missing].mean())
assert np.isclose(diff.pre940.mean()/diff.open.mean(),.8963,atol=.0001)
