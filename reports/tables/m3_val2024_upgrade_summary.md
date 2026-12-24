# M3 2024 Validation Single-Variable Upgrade Summary (2025 Untouched)

- Aligned samples: Train `144,524` | Val `71,897` | Backtest `2024-01-03`..`2024-12-31`
- C2 Train-only screening kept `['tail_ret_30m', 'intraday_pv_corr', 'close_vwap_dev']`, dropped `[{'factor': 'tail_amt_ratio_30m', 'reason': 'failed_ic_gate (train_ic=0.0064, icir=0.058)'}, {'factor': 'open_ret_30m', 'reason': 'failed_ic_gate (train_ic=0.0047, icir=0.029)'}, {'factor': 'up_down_vol_asym', 'reason': 'failed_ic_gate (train_ic=-0.0070, icir=-0.047)'}, {'factor': 'smart_amt_ret', 'reason': 'failed_ic_gate (train_ic=-0.0032, icir=-0.021)'}]` (duplicate=False)

## 2024 Validation Model Comparison (5-Seed Ensemble, T+1 Board-Aware Open)

| Model | RankIC | ICIR | 10D-1D (bps) | Ann Excess (wo Cost) | Ann Excess (w Cost) | IR (w Cost) | MaxDD | Turnover |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Group_A_Alpha158 | 0.0431 | 0.312 | 23.17 | 8.39% | 3.52% | 0.423 | -6.88% | 6163.9% |
| Group_B_2Tail | 0.0486 | 0.349 | 30.86 | 16.79% | 11.46% | 1.246 | -7.33% | 6264.4% |
| Group_C1_All7 | 0.0512 | 0.369 | 30.94 | 23.00% | 17.38% | 1.746 | -5.05% | 6282.5% |
| Group_C2_Screened | 0.0489 | 0.353 | 28.06 | 12.38% | 7.28% | 0.831 | -6.47% | 6226.4% |
| Group_D_Rolling2Y_Group_C1_All7 | 0.0487 | 0.305 | 27.80 | 16.78% | 11.49% | 1.248 | -5.96% | 6216.4% |
| Group_D_Expanding_Group_C1_All7 | 0.0516 | 0.335 | 28.86 | 12.42% | 7.37% | 0.905 | -7.23% | 6167.2% |

- **Selected for M4 Freeze**: feature_group=`Group_C1_All7` (7 intraday factors: `['tail_ret_30m', 'tail_amt_ratio_30m', 'open_ret_30m', 'intraday_pv_corr', 'up_down_vol_asym', 'close_vwap_dev', 'smart_amt_ret']`), schedule=`static`
