from backtest import *
from concurrent.futures import ProcessPoolExecutor
def solve_one(name):
    m=market()
    z=np.load(D/'scores.npz')
    s=np.full_like(m['open'],np.nan)
    s[m['dates']>=20240101]=z[name]
    f,w=run(m,s,'socp')
    assert np.allclose(w.sum(1)+f.cash,1) and w.min()>=0
    assert (f[['pred_te','target_beta','target_industry','target_name']].max().to_numpy()<=[.060001,.050001,.020001,.010001]).all()
    np.savez_compressed(D/('socp_'+name+'.npz'),weights=w,date=f.date,codes=m['codes'])
    f['model']=name
    return f
if __name__=='__main__':
    names=['A1','A3','Daily','Fusion','ResCNN','TCN']
    with ProcessPoolExecutor(4) as ex:frames=list(ex.map(solve_one,names))
    passive=pd.read_csv(R/'passive.csv')
    metrics=[]
    for f in frames:
        assert f.date.equals(passive.date)
        f['passive']=passive.net;f['proxy']=passive.proxy
        metrics.append(dict(model=f.model.iloc[0],**summary(f)))
    pd.concat(frames).to_csv(R/'socp_daily.csv.gz',index=False)
    pd.DataFrame(metrics).to_csv(R/'socp.csv',index=False)
    pd.concat([holm(pd.DataFrame([dict(model=f.model.iloc[0],base=b,**test(f.net,v,252)) for f in frames if f.model.iloc[0]!=b])) for b,v in [('A1',frames[0].net),('Daily',frames[2].net),('passive',passive.net)]]).to_csv(R/'socp_tests.csv',index=False)
