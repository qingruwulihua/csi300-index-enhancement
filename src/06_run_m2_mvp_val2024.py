from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import qlib
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D

from common import DEFAULT_CONFIG, PROCESSED, QLIB, ROOT, load_config, write_json

qlib_open_ex = importlib.import_module("05_qlib_open_exchange")
run_qlib_backtest = qlib_open_ex.run_qlib_backtest

SEEDS = [42, 102, 202, 302, 402]
MVP_FACTORS = ["tail_ret_30m", "tail_amt_ratio_30m"]
HORIZONS = [
    ("label_overnight", "Overnight (T_c -> T+1_o)"),
    ("label_t1_intraday", "T+1 Intraday (T+1_o -> T+1_c)"),
    ("label_1d_open", "1D Open (T+1_o -> T+2_o)"),
    ("label_5d_open", "5D Open (T+1_o -> T+6_o)"),
    ("label_1d_close", "1D Close (T+1_c -> T+2_c)"),
]


def cs_winsorize_and_zscore(df: pd.DataFrame, cols: list[str], clip_std: float = 5.0) -> pd.DataFrame:
    out = df[cols].copy()
    dates = out.index.get_level_values("datetime")
    for col in cols:
        s = out[col].astype("float64")
        med = s.groupby(dates).transform("median")
        mad = (s - med).abs().groupby(dates).transform("median")
        scale = 1.4826 * mad
        upper = med + clip_std * scale
        lower = med - clip_std * scale
        clipped = np.where(scale > 1e-12, s.clip(lower=lower, upper=upper), s)
        cs = pd.Series(clipped, index=s.index)
        mean = cs.groupby(dates).transform("mean")
        std = cs.groupby(dates).transform("std")
        z = np.where(std > 1e-12, (cs - mean) / std, 0.0)
        out[col] = pd.Series(z, index=s.index).fillna(0.0).astype("float32")
    return out


def cs_zscore_series(s: pd.Series) -> pd.Series:
    dates = s.index.get_level_values("datetime")
    mean = s.groupby(dates).transform("mean")
    std = s.groupby(dates).transform("std")
    z = np.where(std > 1e-12, (s - mean) / std, 0.0)
    return pd.Series(z, index=s.index, name=s.name).fillna(0.0)


def daily_spearman_ic(pred: pd.Series, target: pd.Series) -> pd.Series:
    df = pd.DataFrame({"p": pred, "y": target}).dropna()
    if df.empty:
        return pd.Series(dtype="float64")

    def _ic(g: pd.DataFrame) -> float:
        if len(g) < 10 or g["p"].nunique() < 2 or g["y"].nunique() < 2:
            return np.nan
        return float(g["p"].corr(g["y"], method="spearman"))

    return df.groupby(level="datetime").apply(_ic).dropna()


def ic_stats(ic: pd.Series) -> dict:
    if len(ic) == 0:
        return {"days": 0, "mean": np.nan, "std": np.nan, "icir": np.nan, "pos_rate": np.nan}
    std = float(ic.std(ddof=1))
    mean = float(ic.mean())
    return {
        "days": int(len(ic)),
        "mean": mean,
        "std": std,
        "icir": float(mean / std) if std > 0 else 0.0,
        "pos_rate": float((ic > 0).mean()),
    }


def decile_spread_bps(pred: pd.Series, raw_ret: pd.Series, q: int = 10) -> float:
    df = pd.DataFrame({"p": pred, "y": raw_ret}).dropna()

    def _spread(g: pd.DataFrame) -> float:
        if len(g) < q * 2:
            return np.nan
        ranks = g["p"].rank(method="first")
        bins = pd.qcut(ranks, q, labels=False)
        return float((g.loc[bins == q - 1, "y"].mean() - g.loc[bins == 0, "y"].mean()) * 10000.0)

    daily = df.groupby(level="datetime").apply(_spread).dropna()
    return float(daily.mean()) if len(daily) else np.nan


def make_lgb_params(seed: int, colsample_bytree: float) -> dict:
    return dict(
        objective="regression",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=colsample_bytree,
        reg_alpha=10.0,
        reg_lambda=50.0,
        n_jobs=-1,
        verbose=-1,
        random_state=seed,
    )


def train_and_predict_ensemble(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val_raw: pd.Series,
    seeds: list[int],
    colsample_bytree: float,
) -> tuple[pd.Series, list[float], pd.Series]:
    preds = []
    seed_ics = []
    gains = np.zeros(X_train.shape[1], dtype="float64")
    for seed in seeds:
        model = lgb.LGBMRegressor(**make_lgb_params(seed, colsample_bytree))
        model.fit(X_train, y_train)
        raw_p = pd.Series(model.predict(X_val), index=X_val.index, dtype="float64")
        z_p = cs_zscore_series(raw_p)
        preds.append(z_p)
        seed_ics.append(float(daily_spearman_ic(z_p, y_val_raw).mean()))
        gains += model.booster_.feature_importance(importance_type="gain")
    ens = pd.concat(preds, axis=1).mean(axis=1)
    ens.name = "score"
    gain_series = pd.Series(gains / len(seeds), index=X_train.columns).sort_values(ascending=False)
    return ens, seed_ics, gain_series


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M2 2024 validation MVP A/B experiment (strictly no 2025 data).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--qlib-dir", type=Path, default=QLIB)
    parser.add_argument("--factors", type=Path, default=PROCESSED / "intraday_factors_mvp.parquet")
    args = parser.parse_args()

    config = load_config(args.config)
    train_start, train_end = [str(x) for x in config["periods"]["train"]]
    val_start, val_end = [str(x) for x in config["periods"]["validation"]]
    if train_end >= val_start or val_end >= "2025-01-01":
        raise ValueError("M2 lockout violated: validation must end before 2025-01-01")

    qlib.init(provider_uri=str(args.qlib_dir), region="cn")

    # 1. Load Alpha158 raw expressions strictly up to val_end (2024-12-31)
    feat_exprs, feat_names = Alpha158DL.get_feature_config(
        {"kbar": {}, "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]}, "rolling": {}}
    )
    instruments = D.instruments("csi300_verified")
    raw_feat = D.features(instruments, feat_exprs, start_time=train_start, end_time=val_end)
    raw_feat.columns = feat_names

    # 2. Load labels strictly up to val_end (2024-12-31)
    label_exprs = [
        "Ref($open, -1)/$close - 1",
        "Ref($close, -1)/Ref($open, -1) - 1",
        "Ref($open, -2)/Ref($open, -1) - 1",
        "Ref($open, -6)/Ref($open, -1) - 1",
        "Ref($close, -2)/Ref($close, -1) - 1",
    ]
    label_names = [h[0] for h in HORIZONS]
    labels = D.features(instruments, label_exprs, start_time=train_start, end_time=val_end)
    labels.columns = label_names

    # 3. Load MVP 5-minute factors strictly <= val_end
    mvp = pd.read_parquet(args.factors)
    mvp = mvp.loc[mvp["date"] <= val_end].copy()
    mvp["datetime"] = pd.to_datetime(mvp["date"])
    mvp = mvp.set_index(["datetime", "instrument"])[MVP_FACTORS]

    # Align on exact same (datetime, instrument) universe
    panel = raw_feat.join(mvp, how="inner").join(labels, how="inner")
    if list(panel.index.names) != ["datetime", "instrument"]:
        panel = panel.reorder_levels(["datetime", "instrument"])
    panel = panel.sort_index()

    # Cross-sectional preprocessing per day (zero cross-day leakage)
    all_feat_cols = feat_names + MVP_FACTORS
    X_all = cs_winsorize_and_zscore(panel, all_feat_cols)

    # Strict label-maturity purging at Train/Val boundary using trading calendar <= 2024-12-31
    cal = [d.strftime("%Y-%m-%d") for d in D.calendar(start_time=train_start, end_time=val_end)]
    train_cal = [d for d in cal if train_start <= d <= train_end]
    val_cal = [d for d in cal if val_start <= d <= val_end]
    train_1d_cutoff = pd.Timestamp(train_cal[-3])  # exclude last 2 days whose T+2 falls in 2024
    train_5d_cutoff = pd.Timestamp(train_cal[-7])  # exclude last 6 days for 5D diagnostic
    val_1d_cutoff = pd.Timestamp(val_cal[-3])      # exclude last 2 days whose T+2 falls in 2025
    val_5d_cutoff = pd.Timestamp(val_cal[-7])

    dt_idx = panel.index.get_level_values("datetime")
    valid_common = (
        panel["label_1d_open"].notna()
        & panel["tail_ret_30m"].notna()
        & panel["tail_amt_ratio_30m"].notna()
    )
    train_mask = valid_common & (dt_idx <= train_1d_cutoff)
    val_mask = valid_common & (dt_idx >= pd.Timestamp(val_start)) & (dt_idx <= val_1d_cutoff)

    assert dt_idx[train_mask].max() <= train_1d_cutoff
    assert dt_idx[val_mask].max() <= val_1d_cutoff
    assert dt_idx.max() <= pd.Timestamp(val_end)

    print(
        f"Aligned samples (strictly <= {val_end}): "
        f"Train={int(train_mask.sum()):,} ({dt_idx[train_mask].min().date()}..{dt_idx[train_mask].max().date()}), "
        f"Val={int(val_mask.sum()):,} ({dt_idx[val_mask].min().date()}..{dt_idx[val_mask].max().date()})"
    )

    # --- Analysis 1: Univariate IC decay & Alpha158 redundancy ---
    decay_rows = []
    for fac in MVP_FACTORS:
        for h_col, h_label in HORIZONS:
            t_cut = train_5d_cutoff if h_col == "label_5d_open" else train_1d_cutoff
            v_cut = val_5d_cutoff if h_col == "label_5d_open" else val_1d_cutoff
            t_m = valid_common & (dt_idx <= t_cut) & panel[h_col].notna()
            v_m = valid_common & (dt_idx >= pd.Timestamp(val_start)) & (dt_idx <= v_cut) & panel[h_col].notna()
            t_ic = ic_stats(daily_spearman_ic(panel.loc[t_m, fac], panel.loc[t_m, h_col]))
            v_ic = ic_stats(daily_spearman_ic(panel.loc[v_m, fac], panel.loc[v_m, h_col]))
            decay_rows.append({
                "factor": fac,
                "horizon": h_label,
                "train_ic": t_ic["mean"],
                "train_icir": t_ic["icir"],
                "val_ic": v_ic["mean"],
                "val_icir": v_ic["icir"],
                "val_pos_rate": v_ic["pos_rate"],
            })

    redundancy = {}
    train_raw_feat = panel.loc[train_mask, feat_names]
    train_mvp = panel.loc[train_mask, MVP_FACTORS]
    for fac in MVP_FACTORS:
        corrs = train_raw_feat.apply(lambda col: col.corr(train_mvp[fac], method="spearman")).abs().dropna()
        redundancy[fac] = {
            "max_abs_spearman_vs_alpha158": round(float(corrs.max()), 4),
            "top_correlated_feature": str(corrs.idxmax()),
            "median_abs_spearman_vs_alpha158": round(float(corrs.median()), 4),
        }

    # --- Analysis 2: Primary A/B (5 seeds, colsample=0.8) ---
    y_train_1d = cs_zscore_series(panel.loc[train_mask, "label_1d_open"])
    y_val_raw_1d = panel.loc[val_mask, "label_1d_open"]

    X_train_A = X_all.loc[train_mask, feat_names]
    X_val_A = X_all.loc[val_mask, feat_names]
    X_train_B = X_all.loc[train_mask, all_feat_cols]
    X_val_B = X_all.loc[val_mask, all_feat_cols]

    pred_A, seeds_A, gain_A = train_and_predict_ensemble(X_train_A, y_train_1d, X_val_A, y_val_raw_1d, SEEDS, 0.8)
    pred_B, seeds_B, gain_B = train_and_predict_ensemble(X_train_B, y_train_1d, X_val_B, y_val_raw_1d, SEEDS, 0.8)

    ic_A = daily_spearman_ic(pred_A, y_val_raw_1d)
    ic_B = daily_spearman_ic(pred_B, y_val_raw_1d)
    ic_diff = (ic_B - ic_A).dropna()
    diff_tstat = float(ic_diff.mean() / (ic_diff.std(ddof=1) / np.sqrt(len(ic_diff)))) if len(ic_diff) > 1 else 0.0

    # Backtest starts on 2024-01-03 so T=2024-01-02 signal trades at T+1=2024-01-03 Open
    bt_start, bt_end = val_cal[1], val_cal[-1]
    bt_A, curve_A = run_qlib_backtest(pred_A, bt_start, bt_end, exchange_mode="board_aware_open")
    bt_B, curve_B = run_qlib_backtest(pred_B, bt_start, bt_end, exchange_mode="board_aware_open")

    gain_ranks = {col: int(gain_B.index.get_loc(col)) + 1 for col in MVP_FACTORS}
    gain_shares = {col: float(gain_B[col] / gain_B.sum()) for col in MVP_FACTORS}

    # --- Analysis 3: Sensitivity checks (2024 Val) ---
    # S1: colsample_bytree=1.0, seed=42
    pred_A_cs1, _, _ = train_and_predict_ensemble(X_train_A, y_train_1d, X_val_A, y_val_raw_1d, [42], 1.0)
    pred_B_cs1, _, _ = train_and_predict_ensemble(X_train_B, y_train_1d, X_val_B, y_val_raw_1d, [42], 1.0)
    bt_A_cs1, _ = run_qlib_backtest(pred_A_cs1, bt_start, bt_end, exchange_mode="board_aware_open")
    bt_B_cs1, _ = run_qlib_backtest(pred_B_cs1, bt_start, bt_end, exchange_mode="board_aware_open")

    # S2: T+1 Close execution
    y_train_close = cs_zscore_series(panel.loc[train_mask, "label_1d_close"])
    y_val_raw_close = panel.loc[val_mask, "label_1d_close"]
    pred_A_cls, _, _ = train_and_predict_ensemble(X_train_A, y_train_close, X_val_A, y_val_raw_close, SEEDS, 0.8)
    pred_B_cls, _, _ = train_and_predict_ensemble(X_train_B, y_train_close, X_val_B, y_val_raw_close, SEEDS, 0.8)
    bt_A_cls, _ = run_qlib_backtest(pred_A_cls, bt_start, bt_end, exchange_mode="default_qlib_close")
    bt_B_cls, _ = run_qlib_backtest(pred_B_cls, bt_start, bt_end, exchange_mode="default_qlib_close")

    # S3: Qlib default $change leak impact on pred_B
    bt_B_def_open, curve_B_def = run_qlib_backtest(pred_B, bt_start, bt_end, exchange_mode="default_qlib_open")

    # --- Save Tables & Charts ---
    tables_dir = ROOT / "reports" / "tables"
    figs_dir = ROOT / "reports" / "figs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "scope": {"train": [train_start, str(dt_idx[train_mask].max().date())],
                  "val": [val_start, str(dt_idx[val_mask].max().date())],
                  "backtest": [bt_start, bt_end],
                  "train_rows": int(train_mask.sum()),
                  "val_rows": int(val_mask.sum()),
                  "test_2025_untouched": True},
        "univariate_ic_decay": decay_rows,
        "alpha158_redundancy": redundancy,
        "primary_ab_2024": {
            "Group_A_Alpha158": {
                "seed_ics": [round(x, 5) for x in seeds_A],
                "ensemble_ic": ic_stats(ic_A),
                "decile_spread_bps": decile_spread_bps(pred_A, y_val_raw_1d),
                "backtest": bt_A,
            },
            "Group_B_Alpha158_Plus_2Tail": {
                "seed_ics": [round(x, 5) for x in seeds_B],
                "ensemble_ic": ic_stats(ic_B),
                "decile_spread_bps": decile_spread_bps(pred_B, y_val_raw_1d),
                "tail_gain_ranks_out_of_160": gain_ranks,
                "tail_gain_shares": {k: round(v, 5) for k, v in gain_shares.items()},
                "backtest": bt_B,
            },
            "paired_ic_diff_B_minus_A": {
                "mean": float(ic_diff.mean()),
                "t_stat": diff_tstat,
                "win_rate": float((ic_diff > 0).mean()),
            },
        },
        "sensitivity_2024": {
            "S1_colsample1_Group_A": {"ic": ic_stats(daily_spearman_ic(pred_A_cs1, y_val_raw_1d))["mean"], "backtest": bt_A_cs1},
            "S1_colsample1_Group_B": {"ic": ic_stats(daily_spearman_ic(pred_B_cs1, y_val_raw_1d))["mean"], "backtest": bt_B_cs1},
            "S2_close_exec_Group_A": {"ic": ic_stats(daily_spearman_ic(pred_A_cls, y_val_raw_close))["mean"], "backtest": bt_A_cls},
            "S2_close_exec_Group_B": {"ic": ic_stats(daily_spearman_ic(pred_B_cls, y_val_raw_close))["mean"], "backtest": bt_B_cls},
            "S3_default_qlib_open_leak_on_pred_B": bt_B_def_open,
        },
    }
    write_json(summary, tables_dir / "m2_val2024_mvp_summary.json")

    md_lines = [
        "# M2 2024 Validation MVP Summary (2025 Untouched)",
        "",
        f"- Aligned samples: Train `{int(train_mask.sum()):,}` | Val `{int(val_mask.sum()):,}` | Backtest `{bt_start}`..`{bt_end}`",
        "",
        "## Primary A/B Comparison (5-Seed Ensemble, T+1 Board-Aware Open)",
        "",
        "| Group | RankIC | ICIR | 10D-1D Spread (bps) | Ann Excess (wo Cost) | Ann Excess (w Cost) | IR (w Cost) | MaxDD (Excess) | Ann Turnover |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, blk in [
        ("Group A (Alpha158)", summary["primary_ab_2024"]["Group_A_Alpha158"]),
        ("Group B (+2 Tail Factors)", summary["primary_ab_2024"]["Group_B_Alpha158_Plus_2Tail"]),
    ]:
        bt = blk["backtest"]
        md_lines.append(
            f"| {name} | {blk['ensemble_ic']['mean']:.4f} | {blk['ensemble_ic']['icir']:.3f} | "
            f"{blk['decile_spread_bps']:.2f} | {bt['ann_excess_wo_cost_comp']*100:.2f}% | "
            f"{bt['ann_excess_w_cost_comp']*100:.2f}% | {bt['ir_w_cost']:.3f} | "
            f"{bt['max_dd_excess_w_cost']*100:.2f}% | {bt['ann_turnover']*100:.1f}% |"
        )
    md_lines += [
        "",
        f"- Paired IC diff (B - A): `{ic_diff.mean():+.5f}` (t = `{diff_tstat:.2f}`, win rate = `{(ic_diff > 0).mean()*100:.1f}%`)",
        f"- Tail factor Gain ranks (out of 160): `{gain_ranks}`, shares: `{summary['primary_ab_2024']['Group_B_Alpha158_Plus_2Tail']['tail_gain_shares']}`",
        f"- Qlib `$change` leak impact on Group B (default_qlib_open vs board_aware_open): "
        f"`{bt_B_def_open['ann_excess_w_cost_comp']*100:.2f}%` vs `{bt_B['ann_excess_w_cost_comp']*100:.2f}%`",
    ]
    (tables_dir / "m2_val2024_mvp_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Plot 1: IC Decay across horizons
    decay_df = pd.DataFrame(decay_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, fac in zip(axes, MVP_FACTORS):
        sub = decay_df.loc[decay_df["factor"] == fac]
        x = np.arange(len(sub))
        w = 0.36
        ax.bar(x - w / 2, sub["train_ic"] * 100, width=w, label="Train (2022-2023)")
        ax.bar(x + w / 2, sub["val_ic"] * 100, width=w, label="Val (2024)")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["Overnight", "T+1 Intra", "1D Open", "5D Open", "1D Close"], rotation=20)
        ax.set_title(fac)
        ax.set_ylabel("Mean Daily RankIC (%)")
        ax.legend()
    fig.suptitle("Univariate RankIC Decay Across Horizons (Train vs 2024 Val)")
    fig.tight_layout()
    fig.savefig(figs_dir / "m2_val2024_ic_decay.png", dpi=150)
    plt.close(fig)

    # Plot 2: 2024 Cumulative Excess Return & Drawdown
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for label, cdf, style in [
        ("Group A: Alpha158 (Board-Aware Open)", curve_A, "-"),
        ("Group B: +2 Tail (Board-Aware Open)", curve_B, "-"),
        ("Group B: Default Qlib Open (Leak)", curve_B_def, "--"),
    ]:
        ex_r = cdf["return"] - cdf["cost"] - cdf["bench"]
        nav = (1.0 + ex_r).cumprod()
        dd = nav / nav.cummax() - 1.0
        ax1.plot(nav.index, (nav - 1.0) * 100, linestyle=style, label=label)
        ax2.plot(dd.index, dd * 100, linestyle=style, label=label)
    ax1.axhline(0, color="black", linewidth=0.7)
    ax1.set_ylabel("Cumulative Net Excess (%)")
    ax1.set_title("2024 Validation Cumulative Excess Return vs SH000300 (After Cost)")
    ax1.legend()
    ax2.set_ylabel("Excess Drawdown (%)")
    ax2.set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(figs_dir / "m2_val2024_excess_curve.png", dpi=150)
    plt.close(fig)

    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
