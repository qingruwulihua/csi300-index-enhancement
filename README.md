# CSI 300 Index Enhancement and Intraday Alpha

Cross-sectional return prediction for CSI 300 constituents from five-minute
price/volume data, and a matched-account test of whether the prediction
survives transaction costs, trading windows, and risk constraints.

中文说明见 [README.zh.md](README.zh.md). The full research reports (Chinese)
are under `reports/`; a working paper (Chinese, PDF + LaTeX source) is under
`论文/`. Figures are PNG/PDF files in `reports/figs/`, `reports/v4/`–`v7/`
(`results.png`) and `论文/`; they are described in text here rather than
embedded, so this README also reads correctly in a text-only checkout.

## Headline results (historical backtest, not live trading)

All numbers below are taken from the summary tables in this repository and
can be recomputed with `python3 scripts/verify_headline_metrics.py`
(standard library only).

| Claim | Result | Source in this repo |
|---|---|---|
| Adding 39 overnight price/volume features to a LightGBM model (same training days, labels, seeds, parameters), expanding-window evaluation over 699 trading days | Three-night RankIC 0.1402 → 0.1700 (+21.2%); Holm-adjusted p = 1.78e-11 across the 26 prediction comparisons in the table | `reports/v6/alpha.csv` (`night3`, Base3 vs Full3), `reports/v6/alpha_tests.csv`, `reports/v6/研究报告.md` |
| Pre-specified main portfolio vs a matched passive account (same trading window, fees, capital), 702 trading days, 2024-01-03 to 2026-11-27, CNY 10m initial capital | Annualized net excess return 2.43%, information ratio 1.08 (prior early-session strategy: 2.08%, IR 1.01; +34 bp) | `reports/v7/portfolio.csv` (`guard` case, Main vs Early), `reports/v7/研究报告.md` |
| Exploratory five-day candidate with tighter industry/liquidity/momentum limits (Open5Guard), signal held fixed | Days with industry weight more than 2 pp from benchmark: 39 → 3; annualized net excess 2.72% → 3.17% | `reports/v7/portfolio.csv` (Open5), `reports/v7/risk.csv` (Open5Guard) |
| Execution-price attribution for two five-day models | Annualized timing-contribution gap 50.2 bp at the open reference price → 5.2 bp at the 09:40 decision price | `论文/源码/tables/decision.csv` (`open` vs `post940`) |
| C++17 rolling-factor kernel (pybind11, 8 threads) vs NumPy/pandas | 112.4 ms → 11.8 ms (9.5×) on 361,333 stock-days / 422 stocks, excluding I/O | `reports/tables/v2_cpp_benchmark.json`, `src/cpp_accel/` |

### Honest disclosure on significance

The prediction gain above survives multiple-testing correction. The
portfolio-return gains do **not**:

- Main vs prior early-session strategy: raw p = 0.686
  (`reports/v7/primary.csv`).
- Open5Guard vs Open5 (the risk-constraint change): raw p = 0.236
  (`reports/v7/risk_tests.csv`).
- Open5Guard vs the early-session baseline: +1.09 pp, raw p = 0.296,
  mostly from 2025; vs passive, raw p = 0.033 becomes 0.224 after
  candidate-selection correction. Across the 63 return comparisons in
  `reports/v7/all_tests.csv`, none survives Holm/Bonferroni/BH correction
  (`reports/v7/multiplicity.json`).

These are repeatedly studied historical samples. There is no independent
out-of-sample or live-trading conclusion yet; a forward-validation protocol
is fixed in `v7/forward.md`. Annualized net excess is 252 × the mean daily
after-fee return difference versus the matched passive account, whose
weights are estimated from public holdings / creation-redemption lists of
ETF 510310 (see `v4/weights.md`) — it is not excess return versus the
official CSI 300 total-return index and must not be read as expected live
performance.

## Method in brief

- **Universe**: reconstructed historical CSI 300 membership (422 stocks ever
  in the index over the study window), so delisted/removed names are not
  silently dropped; removed names exit at the first tradable open.
- **Features**: daily Alpha158-style factors plus intraday five-minute
  features; V6 adds 39 overnight gap/reversal/volatility/amount features.
  Features are cross-sectionally rank-encoded per day; label-maturity
  cutoffs are enforced so training labels are fully realized before each
  expanding-window boundary.
- **Models**: LightGBM (multi-horizon 1/5/10-day signals combined 20/40/40
  in the V7 main scheme), with earlier branches for conditional residual
  trees (V2) and a 1D-CNN over 48 five-minute bars (V3) kept as recorded
  comparisons, including their failures.
- **Portfolio**: second-order cone optimization with industry, beta,
  volatility, liquidity (turnover amount) and momentum exposure limits,
  transaction costs inside the optimizer, board-aware price-limit and
  trading-window execution simulation, and a passive account traded in the
  same window as the benchmark for every comparison.
- **Inference**: paired daily differences with Newey–West (10 lags)
  standard errors, 20-day moving-block bootstrap, and Holm / max-statistic
  multiple-testing corrections, reported whether or not they pass.

Version-by-version rationale, dead ends and protocol changes are in
`docs/研究演进.md` (V1–V7) and `docs/V1-V3实验记录.md`.

## Data sources (data not included)

No market data, daily ledgers, model caches or credentials are in this
repository (see `data/README.md`). The original study used, and a
reproduction must independently obtain under the providers' terms:

- Five-minute bars and quarterly CSRC industry classifications via BaoStock
  (`src/02_fetch_5m_baostock.py`, `v5/industry.py`); alternative-source
  fetchers in `src/02b_fetch_5m_alt_sources.py` read API tokens only from
  environment variables (`GM_TOKEN`, `TUSHARE_TOKEN`).
- Qlib China daily data release `2026-11-29` for daily prices/adjustment
  (`src/00_prepare_qlib.py`, `configs/`), with a locally corrected
  open-price matching rule (`src/05_qlib_open_exchange.py`).
- Public holdings and creation/redemption (PCF) lists of ETF 510310 for
  benchmark-weight estimation (`v4/weights*.py`, `v4/weights.md`).

## Reproducing

Verify the headline numbers from the included summary tables:

```sh
python3 scripts/verify_headline_metrics.py
```

Full rebuild is **not** one-command from this checkout: it requires
re-acquiring the data above and regenerating the local caches under
`data/` (git-ignored), then following the per-version instructions in
`v4/README.md` … `v7/README.md` and `论文/README.md`. Python 3.12;
dependencies are pinned in `pyproject.toml` (baostock, lightgbm, numpy,
pandas, pyarrow, pybind11, pyqlib, PyYAML; some stages also used scipy,
cvxpy/clarabel and matplotlib — see the version READMEs). The C++ kernel
rebuilds via `src/cpp_accel/build_cpp.py`. Note that
`v7/reproduce.sh --check` additionally expects the unpublished daily
accounts and checksum manifests, so it will not pass on this public
checkout alone.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | V1–V3 pipeline: universe, five-minute fetch/QC, factor construction, Qlib open matching, M2–M4/V2 runs, CNN training, C++ acceleration (`src/cpp_accel/`) |
| `configs/` | Frozen experiment configurations (YAML) |
| `v4/`–`v7/` | Later research stages: code, protocols (`protocol.md`), per-version README |
| `reports/` | Chinese research reports (`v4/`–`v7/研究报告.md`), summary tables (CSV/JSON), figures (PNG) |
| `docs/` | Research evolution and V1–V3 experiment record |
| `论文/` | Working paper PDF, LaTeX source, summary tables and vector figures |
| `scripts/` | `verify_headline_metrics.py` (summary-table check) |
| `data/` | Placeholder only — see `data/README.md` |

Summary-level result tables are included; per-day / per-stock detail
tables, daily account ledgers (`*.csv.gz`), logs and checksum manifests
from the original archive are intentionally omitted.

## Limitations

- Historical simulation only; execution is a window-VWAP scenario model,
  not a reconstruction of real fills, and market impact beyond the stated
  fee/liquidity assumptions is not modeled.
- Benchmark weights are an ETF-based proxy, not official index weights;
  industry classifications are historical snapshots and remain exposed to
  vendor restatement risk.
- The sample has been studied repeatedly across V1–V7; corrections cover
  the comparisons in each table, not every historical exploration.
- Adding 10 bp per side of extra cost nearly erases the exploratory
  candidate's advantage over its same-constraint control
  (`reports/v7/stress.csv`, V7 report §4).

## License

MIT — see `LICENSE` (author: Xingyu Guo; pending final confirmation by the
author before publication).
