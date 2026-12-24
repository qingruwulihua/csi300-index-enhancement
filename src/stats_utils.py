from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
from scipy import stats


def newey_west_tstat(series: pd.Series | np.ndarray, max_lags: int = 10) -> dict:
    """Bartlett-kernel Newey-West HAC mean, t-stat, two-sided Student-t p-value, and 95% CI."""
    arr = np.asarray(series, dtype="float64")
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return {"n": int(n), "mean": np.nan, "hac_se": np.nan, "t_stat": np.nan, "p_value": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}

    mean = float(arr.mean())
    centered = arr - mean
    lags = min(int(max_lags), n - 1)

    gamma0 = float(np.dot(centered, centered) / n)
    var_hac = gamma0
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        cov = float(np.dot(centered[lag:], centered[:-lag]) / n)
        var_hac += 2.0 * weight * cov

    # Guard against tiny numerical negatives
    var_hac = max(var_hac, 0.0)
    se = math.sqrt(var_hac / n)
    t_stat = mean / se if se > 1e-15 else 0.0
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)) if se > 1e-15 else 1.0
    crit = float(stats.t.ppf(0.975, df=n - 1))
    return {
        "n": int(n),
        "mean": mean,
        "hac_se": se,
        "t_stat": float(t_stat),
        "p_value": p_val,
        "ci95_low": float(mean - crit * se),
        "ci95_high": float(mean + crit * se),
    }


def moving_block_bootstrap_ci(
    series: pd.Series | np.ndarray,
    block_len: int = 20,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    """Moving-block bootstrap 95% CI and P(mean <= 0)."""
    arr = np.asarray(series, dtype="float64")
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return {"n": int(n), "ci95_low": np.nan, "ci95_high": np.nan, "p_le_zero": np.nan}

    b = max(1, min(int(block_len), n))
    n_blocks = int(math.ceil(n / b))
    rng = np.random.default_rng(seed)
    max_start = n - b + 1
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(b)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :n]
    boot_means = arr[idx].mean(axis=1)
    return {
        "n": int(n),
        "block_len": int(b),
        "n_boot": int(n_boot),
        "ci95_low": float(np.quantile(boot_means, 0.025)),
        "ci95_high": float(np.quantile(boot_means, 0.975)),
        "p_le_zero": float(np.mean(boot_means <= 0.0)),
    }


def decile_decomposition(pred: pd.Series, raw_ret: pd.Series, q: int = 10) -> tuple[dict, pd.DataFrame]:
    """Daily D1 and D10 excess returns (relative to equal-weight evaluated cross-section, in bps)."""
    df = pd.DataFrame({"p": pred, "y": raw_ret}).dropna()

    def _per_day(g: pd.DataFrame) -> pd.Series:
        if len(g) < q * 2:
            return pd.Series({"d1_bps": np.nan, "d10_bps": np.nan, "spread_bps": np.nan})
        ew = float(g["y"].mean())
        ranks = g["p"].rank(method="first")
        bins = pd.qcut(ranks, q, labels=False)
        d1 = float((g.loc[bins == 0, "y"].mean() - ew) * 10000.0)
        d10 = float((g.loc[bins == q - 1, "y"].mean() - ew) * 10000.0)
        return pd.Series({"d1_bps": d1, "d10_bps": d10, "spread_bps": d10 - d1})

    daily = df.groupby(level="datetime").apply(_per_day).dropna()
    summary = {
        "days": int(len(daily)),
        "d1_excess_bps": float(daily["d1_bps"].mean()) if len(daily) else np.nan,
        "d10_excess_bps": float(daily["d10_bps"].mean()) if len(daily) else np.nan,
        "d10_minus_d1_bps": float(daily["spread_bps"].mean()) if len(daily) else np.nan,
    }
    return summary, daily


def paired_decile_diff(
    daily_model: pd.DataFrame,
    daily_base: pd.DataFrame,
    max_lags: int = 10,
) -> dict:
    joined = daily_model.join(daily_base, lsuffix="_m", rsuffix="_b", how="inner")
    d1_diff = joined["d1_bps_m"] - joined["d1_bps_b"]
    d10_diff = joined["d10_bps_m"] - joined["d10_bps_b"]
    sp_diff = joined["spread_bps_m"] - joined["spread_bps_b"]
    sp_mean = float(sp_diff.mean()) if len(sp_diff) else np.nan
    d10_mean = float(d10_diff.mean()) if len(d10_diff) else np.nan
    d1_contrib = float(-d1_diff.mean()) if len(d1_diff) else np.nan
    return {
        "days": int(len(joined)),
        "d10_diff_bps": newey_west_tstat(d10_diff, max_lags=max_lags),
        "d1_diff_bps": newey_west_tstat(d1_diff, max_lags=max_lags),
        "spread_diff_bps": newey_west_tstat(sp_diff, max_lags=max_lags),
        "d10_share_of_spread_diff": (d10_mean / sp_mean) if sp_mean and abs(sp_mean) > 1e-9 else np.nan,
        "d1_share_of_spread_diff": (d1_contrib / sp_mean) if sp_mean and abs(sp_mean) > 1e-9 else np.nan,
    }


def _self_test() -> None:
    rng = np.random.default_rng(123)
    # 1. IID zero-mean series: HAC SE should match sample SE closely
    x_iid = rng.normal(0.0, 1.0, size=500)
    res_iid = newey_west_tstat(x_iid, max_lags=10)
    naive_se = float(x_iid.std(ddof=1) / math.sqrt(len(x_iid)))
    assert abs(res_iid["hac_se"] / naive_se - 1.0) < 0.15

    # 2. AR(1) series with rho=0.7: HAC SE should be substantially larger than naive SE
    n = 600
    x_ar = np.empty(n)
    x_ar[0] = rng.normal()
    for i in range(1, n):
        x_ar[i] = 0.7 * x_ar[i - 1] + rng.normal()
    res_ar = newey_west_tstat(x_ar, max_lags=10)
    naive_se_ar = float(x_ar.std(ddof=1) / math.sqrt(n))
    assert res_ar["hac_se"] > 1.8 * naive_se_ar, f"expected HAC SE > 1.8x naive SE, got {res_ar['hac_se']} vs {naive_se_ar}"

    # 3. Block bootstrap on positive-mean AR(1)
    boot = moving_block_bootstrap_ci(x_ar + 0.5, block_len=20, n_boot=1000, seed=42)
    assert boot["ci95_low"] < 0.5 < boot["ci95_high"] and boot["p_le_zero"] < 0.05

    # 4. Decile decomposition
    dates = pd.bdate_range("2024-01-02", periods=5)
    idx = pd.MultiIndex.from_product([dates, [f"S{i:03d}" for i in range(40)]], names=["datetime", "instrument"])
    p = pd.Series(np.tile(np.arange(40, dtype=float), 5), index=idx)
    y = pd.Series(np.tile(np.linspace(-0.02, 0.02, 40), 5), index=idx)
    dec, daily = decile_decomposition(p, y)
    assert dec["days"] == 5 and dec["d10_excess_bps"] > 0 and dec["d1_excess_bps"] < 0
    assert abs(dec["d10_minus_d1_bps"] - (dec["d10_excess_bps"] - dec["d1_excess_bps"])) < 1e-9
    print("[PASS] stats_utils self-test passed (iid, AR(1) HAC, block bootstrap, decile decomposition).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        _self_test()
