# M4 2025 Out-of-Sample Final Evaluation (Frozen Config)

- Refit (2022–2024 purged): `217,021` rows | 2025 Test: `72,110` rows | Backtest `2025-01-03`..`2025-12-31`

## 1. Primary 2025 OOS Comparison (3Y Refit, 5-Seed Ensemble, T+1 Board-Aware Open)

| Model | RankIC | ICIR | 10D-1D (bps) | Ann Excess (wo Cost) | Ann Excess (w Cost) | IR (w Cost) | MaxDD | Turnover |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Group_A_Alpha158 | 0.0318 | 0.226 | 17.39 | 14.56% | 8.45% | 1.046 | -7.18% | 7348.8% |
| Group_B_2Tail | 0.0372 | 0.257 | 20.42 | 7.11% | 1.46% | 0.211 | -8.50% | 7258.8% |
| Group_C1_All7 | 0.0362 | 0.248 | 20.37 | 9.12% | 3.36% | 0.415 | -7.16% | 7267.0% |

- Paired IC diff B - A: `+0.00537` (t = `1.65`)
- Paired IC diff C1 - A: `+0.00439` (t = `1.27`)
- Qlib `$change` leak on C1 (default_qlib_open vs board_aware_open): `5.46%` vs `3.36%`

## 2. 2025 OOS Robustness (2Y Refit 2023–2024)

| Model | RankIC | ICIR | Ann Excess (w Cost) | IR (w Cost) |
| :--- | ---: | ---: | ---: | ---: |
| Group_A_Alpha158 (2Y) | 0.0228 | 0.148 | 4.35% | 0.551 |
| Group_B_2Tail (2Y) | 0.0293 | 0.193 | 2.66% | 0.353 |
| Group_C1_All7 (2Y) | 0.0297 | 0.195 | 3.36% | 0.421 |
