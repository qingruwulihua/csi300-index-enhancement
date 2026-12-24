"""Additional diagnostics for non-overlap, simple histories and payoff definitions."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from build import D,A,B,R
from study import spearman
from analysis import test,holm

def run():
    m=np.load(A/'market.npz')
    s=np.load(D/'signals6.npz');d=s['dates'][:-4]
    date=m['dates'];idx=np.searchsorted(date,d)
    o=m['open'];c=m['close']
    score=s['Night'][:-4];base=np.load(B/'candidate_signals.npz')['SlowOverlay'][:-4]
    y=np.load(B/'legs.npz')['raw'][:-4,:,3]
    feasible=np.isfinite(score)
    assert np.array_equal(feasible,np.isfinite(base))
    logy=sum(np.log(o[idx+i+1]/c[idx+i]) for i in (1,2,3))
    rawic=pd.Series(spearman(score,y))
    v5ic=pd.Series(spearman(base,y))
    logic=pd.Series(spearman(score,logy))
    results=[]
    def row(label,pred,ctrl):
        results.append(dict(sample=label,night=pred.mean(),base=ctrl.mean(),**test(pred,ctrl)))
    row('raw_vs_v5',rawic,v5ic)
    for j in range(3):
        row(f'nonoverlap_{j}',rawic[j::3],v5ic[j::3])
    row('sum_log_vs_v5',logic,pd.Series(spearman(base,logy)))
    f=np.load(D/'night_features.npz')
    rows=(f['date']>=d[0])&(f['date']<=d[-1])
    ix=np.searchsorted(d,f['date'][rows]);stock=f['stock'][rows]
    def grid(x):
        ret=np.full_like(score,np.nan);ret[ix,stock]=x[rows]
        fill=np.nanmedian(ret,axis=1,keepdims=True)
        return np.where(feasible,np.where(np.isfinite(ret),ret,fill),np.nan)
    simple={k:grid(f['x'][:,f['names'].tolist().index(k)]) for k in
        ('gap_mean_20','gap_mean_60','gap_up_share_60','gap_excess_mean_60','gap_std_60')}
    for k,x in simple.items():
        row('raw_vs_'+k,rawic,pd.Series(spearman(-x if 'std' in k else x,y)))
    # Use the same valid pairs for both outcomes. The data restriction is for
    # diagnostic label comparison only. No model or trading decision uses it.
    raw_close=np.load(B/'execution.npz')['raw_close'][idx]
    t=np.load(B/'targets.npz')
    styles=[grid(z) for z in t['style'].T]
    industry=grid(t['industry'])
    partial=[]
    for i,dt in enumerate(d):
        ok=feasible[i]&np.isfinite(y[i])
        cats=np.unique(industry[i,ok],return_inverse=True)[1]
        # Rank each variable inside the day's observed pairs. Price, styles,
        # stock gap histories, and historical V5 rank are controls.
        factors=np.column_stack([np.nan_to_num(raw_close[i,ok]),*[z[i,ok] for z in styles],
                  *[z[i,ok] for z in simple.values()],base[i,ok]])
        controls=np.column_stack([rankdata(factors,axis=0)/ok.sum(),np.eye(cats.max()+1)[cats]])
        a=rankdata(np.column_stack([score[i,ok],y[i,ok]]),axis=0)
        resid=a-controls@np.linalg.lstsq(controls,a,rcond=None)[0]
        partial.append(np.corrcoef(resid.T)[0,1])
    row('partial_IC_vs_zero',pd.Series(partial),pd.Series(np.zeros(len(d))))
    z=holm(pd.DataFrame(results))
    z.to_csv(R/'robust_ic.csv',index=False)
    pd.DataFrame(dict(date=d,ic=rawic,v5=v5ic,log_ic=logic,partial_ic=partial)).to_csv(R/'robust_daily.csv',index=False)
    print(z[['sample','night','base','delta','n','p','holm']].to_string(index=False))
    a=np.load(D/'pred6.npz')
    names=['Alpha158_'+str(j+1) for j in range(158)]+np.load(B/'feat5.npz')['names'].tolist()+[
            'RV5','vol60','vol20','ret20','log_amt20','beta60']+f['names'].tolist()
    src=['Alpha158']*158+['existing_minutes']*48+['style']*6+['added']*len(f['names'])
    g=a['gain'][:,0].sum(0)
    assert len(names)==len(g)==len(src)
    pd.DataFrame(dict(feature=names,origin=src,train_gain_share=g/g.sum())).sort_values('train_gain_share',ascending=False).to_csv(R/'gain.csv',index=False)
if __name__=='__main__':run()
