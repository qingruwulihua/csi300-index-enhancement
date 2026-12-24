# M2 2024 Validation MVP Summary (2025 Untouched)

- Aligned samples: Train `144,524` | Val `71,897` | Backtest `2024-01-03`..`2024-12-31`

## Primary A/B Comparison (5-Seed Ensemble, T+1 Board-Aware Open)

| Group | RankIC | ICIR | 10D-1D Spread (bps) | Ann Excess (wo Cost) | Ann Excess (w Cost) | IR (w Cost) | MaxDD (Excess) | Ann Turnover |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Group A (Alpha158) | 0.0431 | 0.312 | 23.17 | 8.39% | 3.52% | 0.423 | -6.88% | 6163.9% |
| Group B (+2 Tail Factors) | 0.0486 | 0.349 | 30.86 | 16.79% | 11.46% | 1.246 | -7.33% | 6264.4% |

- Paired IC diff (B - A): `+0.00557` (t = `2.07`, win rate = `57.5%`)
- Tail factor Gain ranks (out of 160): `{'tail_ret_30m': 2, 'tail_amt_ratio_30m': 19}`, shares: `{'tail_ret_30m': 0.01641, 'tail_amt_ratio_30m': 0.01125}`
- Qlib `$change` leak impact on Group B (default_qlib_open vs board_aware_open): `9.71%` vs `11.46%`
