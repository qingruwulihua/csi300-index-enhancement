from backtest import *
from scipy.stats import spearmanr
from analysis import newey_west_tstat
def check():
    scores=dict(np.load(D/'scores.npz'))
    p=np.load(D/'panel.npz');m=market()
    dates=scores.pop('dates'); d=p['day'];s=p['stock']; raw=np.load(D/'raw.npy')
    end=p['end']
    for j,h in enumerate([1,3,5,10]):
        ix=np.where(d+h+1<len(m['dates']))[0][::79]
        assert (m['dates'][d[ix]+h+1]==end[ix,j]).all()
        assert np.allclose(raw[ix,j],m['open'][d[ix]+h+1,s[ix]]/m['open'][d[ix]+1,s[ix]]-1,equal_nan=True)
    # Independent scipy rank correlations and causal execution regression.
    a=pd.read_csv(R/'alpha_daily.csv')
    for di in range(0,len(dates)-4,25):
        ix=p['date']==dates[di]
        for k in ['A3','Fusion','Daily']:
            rho=spearmanr(scores[k][di,s[ix]],raw[ix,1],nan_policy='omit').statistic
            assert abs(a.loc[(a.model==k)&(a.date==dates[di])&(a.h==3),'ic'].item()-rho)<1e-6
    audit=pd.read_csv(D/'weights_audit.csv')
    for k in ['price_date','published','pcf','industry_update']:assert (audit[k]<audit.date).all()
    table=pd.read_csv(R/'portfolio_daily.csv.gz')
    socp=pd.read_csv(R/'socp_daily.csv.gz');socp['mode']='socp'
    for mode in ['top','buffer','risk','cost','socp']:
        z=np.full_like(m['open'],np.nan);z[m['dates']>=20240101]=scores['Fusion']
        idx=np.searchsorted(m['dates'],20240201)
        short={k:v[:idx].copy() if k!='codes' else v for k,v in m.items() if not k.startswith('_')}
        f,w=run(short,z[:idx],mode)
        ref=(socp if mode=='socp' else table)
        ref=ref[(ref.model=='Fusion')&(ref['mode']==mode)]
        assert np.allclose(f.net,ref.net.iloc[:len(f)],atol=1e-8)
        short['close'][-1]*=1.3;short['member'][-1]=False;z[idx-1]=0
        after,_=run(short,z[:idx],mode)
        assert np.allclose(f[['bought','sold']],after[['bought','sold']])
    combined=pd.concat([table,socp],ignore_index=True)
    rows=[]
    for (k,mode),f in combined.groupby(['model','mode']):
        assert len(f)==702 and f.date.is_monotonic_increasing
        assert np.allclose(f.net,f.gross-f.bought*.0005-f.sold*.001)
        for year,g in [('all',f),*f.groupby(f.date//10000)]:
            a=g.net-g.passive
            rows.append(dict(model=k,mode=mode,year=year,**summary(g),active_ir=a.mean()/a.std()*np.sqrt(252),p_active=newey_west_tstat(a)['p_value'],
                live_industry_breach=(g.close_industry>.020001).mean(),live_beta_breach=(g.close_beta>.050001).mean(),live_name_breach=(g.close_name>.010001).mean(),blocked=g.blocked_orders.sum()))
    pd.DataFrame(rows).to_csv(R/'all_metrics.csv',index=False)
    # Additive arithmetic active attribution against the passive execution.
    passive=pd.read_csv(R/'passive.csv')
    base=combined[(combined.model=='A1')&(combined['mode']=='risk')].reset_index(drop=True)
    cost=combined[(combined.model=='A1')&(combined['mode']=='cost')].reset_index(drop=True)
    attr=pd.DataFrame(dict(date=base.date,gross=cost.gross-base.gross,savings=base.fee-cost.fee,net=cost.net-base.net))
    assert np.allclose(attr.net,attr.gross+attr.savings)
    attr.groupby(attr.date//10000)[['gross','savings','net']].mean().mul(252).to_csv(R/'a1_cost_attribution.csv')
    print('PASS: labels, date availability, cross-sectional IC, truncated reruns, order timing, fee reconciliation and attribution')
if __name__=='__main__':check()
