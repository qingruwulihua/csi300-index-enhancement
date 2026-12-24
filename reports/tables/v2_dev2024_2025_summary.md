# V2 + V3 Dev Walk-Forward Summary (2024 & 2025, 2026 Untouched)

- Kept V2 orthogonal features: `['tail_ret_orth', 'tail_amt_abn_20d', 'tail_shock_x_abn_vol', 'tail_ret_ewma_5d', 'tail_ret_dev_5d', 'tail_vol_ratio']`
- Total dev candidates evaluated: `23` | Selected Freeze Winner: **`Res_Cond_3D_g0.75`**
- Best GBDT Residual: `Res_Cond_3D_g0.75` | Best CNN1D Residual: `Res_CNN1D_3D_g0.75`

## Pooled 2024–2025 Key Comparison

| Model | Avg 3D RankIC | ΔIC vs A3 | Avg D10 (bps) | Avg Net Excess | ΔNet vs A3 | Min Fold Net Excess |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1_Daily1D | 0.0385 | +0.00326 | +12.34 | 7.49% | +2.27% | 4.94% |
| A3_Daily3D | 0.0352 | +0.00000 | +14.58 | 5.44% | +0.00% | -4.38% |
| Joint_3D | 0.0385 | +0.00331 | +12.71 | 7.93% | +2.51% | -0.17% |
| Res_Cond_3D_g0.75 | 0.0419 | +0.00668 | +15.77 | 9.94% | +3.99% | -1.79% |
| Res_CNN1D_3D_g0.75 | 0.0487 | +0.01347 | +6.08 | 1.93% | -4.25% | -14.36% |
