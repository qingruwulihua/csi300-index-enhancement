import numpy as np,pandas as pd
from pathlib import Path
root=Path(__file__).resolve().parents[1]
f=pd.read_parquet(root/'data/processed/intraday_factors_v2.parquet').sort_values(['date','instrument'])
p=np.load(root/'data/v4/panel.npz')
assert (f.date.str.replace('-','').astype(int)==p['date']).all()
assert (f.instrument==np.load(root/'data/v4/market.npz')['codes'][p['stock']]).all()
np.save(root/'data/v4/fac.npy',f[['tail_ret_orth','tail_amt_abn_20d','tail_shock_x_abn_vol','tail_ret_ewma_5d','tail_ret_dev_5d','tail_vol_ratio']].to_numpy('f4'))
