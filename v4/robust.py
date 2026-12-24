"""Independent seed and expanded-channel sensitivity. Keep primary model fixed."""
import numpy as np,torch
import deep
from pathlib import Path
p=dict(np.load('panel.npz'))
dev='cuda' if torch.cuda.is_available() else 'cpu'
deep.SEEDS=(202,302,402)
deep.run(p,dev,Path('replica.npz'),'replica-v1')
# Alternative channels constructed within each daily cross-section:
# adjusted return, cumulative amount-weighted close displacement, return magnitude.
bars=p['bars'].astype('f4')
r=bars[:,:,0]
for first,count in zip(*np.unique(p['day'],return_index=True,return_counts=True)[1:]):
    sl=slice(first,first+count)
    r[sl]-=np.nanmean(r[sl],0)
path=bars[:,:,2]
weight=np.maximum(1/48+bars[:,:,1],1e-5)
disp=path-np.cumsum(path*weight,1)/np.cumsum(weight,1)
p['bars']=np.stack([r,np.abs(r)*.02,disp],axis=-1)
deep.SEEDS=(42,102)
deep.run(p,dev,Path('alternate.npz'),'alt-v1')
