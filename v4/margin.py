"""Exploratory live-exposure buffers. No change to original mandate or primary scores."""
import exact
from backtest import *
from concurrent.futures import ProcessPoolExecutor
def buffered(key):
    name,smooth=key
    exact.NAME=.008
    exact.INDUSTRY=.015
    exact.BETA=.04
    m=market()
    z=np.load(D/'scores.npz')[name]
    if smooth:
        u=pd.DataFrame(z).ewm(span=3,adjust=False).mean().to_numpy(copy=True)
        u[~np.isfinite(z)]=np.nan
        z=u
    s=np.full_like(m['open'],np.nan);s[m['dates']>=20240101]=z
    f,w=run(m,s,'socp')
    assert np.allclose(w.sum(1)+f.cash,1) and w.min()>=0
    assert (f[['pred_te','target_beta','target_industry','target_name']].max().to_numpy()<=[.060001,.040001,.015001,.008001]).all()
    f['model']=name;f['smooth']=smooth
    return f
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:frames=list(ex.map(buffered,[(k,s) for s in (False,True) for k in ('A1','Daily','Fusion')]))
    passive=pd.read_csv(R/'passive.csv')
    metrics=[]
    for f in frames:
        assert f.date.equals(passive.date)
        f['passive']=passive.net;f['proxy']=passive.proxy
        metrics.append(dict(model=f.model.iloc[0],smooth=f.smooth.iloc[0],**summary(f),live_name=(f.close_name>.010001).sum(),live_sector=(f.close_industry>.020001).sum(),live_beta=(f.close_beta>.050001).sum(),**test(f.net,f.passive,252)))
    pd.concat(frames).to_csv(R/'margin_daily.csv.gz',index=False)
    holm(pd.DataFrame(metrics)).to_csv(R/'margin.csv',index=False)
