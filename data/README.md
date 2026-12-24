# Data (not included)

This repository contains code, documentation and summary-level results only.
No market data is distributed here.

The original study used five-minute bars and industry classifications from
BaoStock, Qlib China daily data (release 2026-11-29), and public holdings /
creation-redemption lists of ETF 510310 for benchmark-weight estimation.
To reproduce, obtain equivalent data under each provider's terms and place
regenerated caches under `data/raw/`, `data/processed/` and `data/v4/`–`v7/`
(all git-ignored), following `src/00_prepare_qlib.py`,
`src/01_fetch_universe.py`, `src/02_fetch_5m_baostock.py` and the
per-version READMEs in `v4/`–`v7/`. API tokens, where a fetcher needs one,
are read from environment variables only.
