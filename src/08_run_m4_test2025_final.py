from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import qlib
import yaml
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D

from common import DEFAULT_CONFIG, PROCESSED, QLIB, ROOT, write_json

qlib_open_ex = importlib.import_module("05_qlib_open_exchange")
m2_mod = importlib.import_module("06_run_m2_mvp_val2024")
m3_mod = importlib.import_module("07_run_m3_upgrade_val2024")

run_qlib_backtest = qlib_open_ex.run_qlib_backtest
cs_winsorize_and_zscore = m2_mod.cs_winsorize_and_zscore
cs_zscore_series = m2_mod.cs_zscore_series
daily_spearman_ic = m2_mod.daily_spearman_ic
ic_stats = m2_mod.ic_stats
decile_spread_bps = m2_mod.decile_spread_bps
train_and_predict_ensemble = m2_mod.train_and_predict_ensemble

MVP_FACTORS = ["tail_ret_30m", "tail_amt_ratio_30m"]
FULL_FACTORS = [
    "tail_ret_30m",
    "tail_amt_ratio_30m",
    "open_ret_30m",
    "intraday_pv_corr",
    "up_down_vol_asym",
    "close_vwap_dev",
    "smart_amt_ret",
]
COST_TIERS = [
    ("0_0bps", 0.0, 0.0),
    ("3_8bps", 0.0003, 0.0008),
    ("5_10bps", 0.0005, 0.0010),
    ("10_15bps", 0.0010, 0.0015),
    ("15_20bps", 0.0015, 0.0020),
]


def evaluate_2025_group(
    name: str,
    pred: pd.Series,
    y_test_raw: pd.Series,
    bt_start: str,
    bt_end: str,
    open_cost: float,
    close_cost: float,
    pred_A: pd.Series | None = None,
    ic_A: pd.Series | None = None,
    seed_ics: list[float] | None = None,
    gain_series: pd.Series | None = None,
    extra_factors: list[str] | None = None,
) -> tuple[dict, pd.DataFrame]:
    ic = daily_spearman_ic(pred, y_test_raw)
    stats = ic_stats(ic)
    spread = decile_spread_bps(pred, y_test_raw)
    bt, curve = run_qlib_backtest(
        pred,
        bt_start,
        bt_end,
        open_cost=open_cost,
        close_cost=close_cost,
        exchange_mode="board_aware_open",
    )

    ex_net = curve["return"] - curve["cost"] - curve["bench"]
    monthly = ex_net.groupby(ex_net.index.to_period("M")).apply(lambda r: float((1.0 + r).prod() - 1.0))
    monthly_dict = {str(k): round(float(v), 6) for k, v in monthly.items()}

    out = {
        "name": name,
        "seed_ics": [round(x, 5) for x in seed_ics] if seed_ics else None,
        "ensemble_ic": stats,
        "decile_spread_bps": spread,
        "backtest": bt,
        "monthly_net_excess": monthly_dict,
        "monthly_win_rate_vs_bench": float((monthly > 0).mean()),
    }
    if ic_A is not None and pred_A is not None:
        ic_diff = (ic - ic_A).dropna()
        t_stat = float(ic_diff.mean() / (ic_diff.std(ddof=1) / np.sqrt(len(ic_diff)))) if len(ic_diff) > 1 else 0.0
        out["paired_ic_diff_vs_A"] = {
            "mean": float(ic_diff.mean()),
            "t_stat": t_stat,
            "win_rate": float((ic_diff > 0).mean()),
        }
    if gain_series is not None and extra_factors:
        out["intraday_gain_ranks"] = {c: int(gain_series.index.get_loc(c)) + 1 for c in extra_factors}
        out["intraday_gain_shares"] = {c: round(float(gain_series[c] / gain_series.sum()), 5) for c in extra_factors}
    return out, curve


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M4 one-shot 2025 out-of-sample evaluation from frozen config.")
    parser.add_argument("--frozen-config", type=Path, default=ROOT / "configs" / "frozen_m4_config.yaml")
    parser.add_argument("--qlib-dir", type=Path, default=QLIB)
    parser.add_argument("--factors", type=Path, default=PROCESSED / "intraday_factors_full.parquet")
    parser.add_argument("--m3-summary", type=Path, default=ROOT / "reports" / "tables" / "m3_val2024_upgrade_summary.json")
    args = parser.parse_args()

    frozen = yaml.safe_load(args.frozen_config.read_text(encoding="utf-8"))
    train_start = str(frozen["periods"]["train"][0])
    val_end = str(frozen["periods"]["validation"][1])
    test_start, test_end = [str(x) for x in frozen["periods"]["test"]]
    seeds = [int(s) for s in frozen["selected_model"]["seeds"]]
    colsample = float(frozen["selected_model"]["lgb_params"]["colsample_bytree"])
    ex_cfg = frozen["exchange"]
    st_cfg = frozen["strategy"]

    qlib.init(provider_uri=str(args.qlib_dir), region="cn")

    feat_exprs, feat_names = Alpha158DL.get_feature_config(
        {"kbar": {}, "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]}, "rolling": {}}
    )
    instruments = D.instruments(frozen["instruments"])
    raw_feat = D.features(instruments, feat_exprs, start_time=train_start, end_time=test_end)
    raw_feat.columns = feat_names

    labels = D.features(instruments, ["Ref($open, -2)/Ref($open, -1) - 1"], start_time=train_start, end_time=test_end)
    labels.columns = ["label_1d_open"]

    full = pd.read_parquet(args.factors)
    full["datetime"] = pd.to_datetime(full["date"])
    full = full.set_index(["datetime", "instrument"])[FULL_FACTORS]

    panel = raw_feat.join(full, how="inner").join(labels, how="inner")
    if list(panel.index.names) != ["datetime", "instrument"]:
        panel = panel.reorder_levels(["datetime", "instrument"])
    panel = panel.sort_index()

    all_feat_cols = feat_names + FULL_FACTORS
    X_all = cs_winsorize_and_zscore(panel, all_feat_cols)

    cal = [d.strftime("%Y-%m-%d") for d in D.calendar(start_time=train_start, end_time=test_end)]
    pretest_cal = [d for d in cal if train_start <= d <= val_end]
    test_cal = [d for d in cal if test_start <= d <= test_end]

    refit_cutoff = pd.Timestamp(pretest_cal[-3])  # exclude 2024-12-30, 2024-12-31
    test_ic_cutoff = pd.Timestamp(test_cal[-3])   # exclude 2025-12-30, 2025-12-31

    dt_idx = panel.index.get_level_values("datetime")
    valid_common = panel["label_1d_open"].notna()
    for c in FULL_FACTORS:
        valid_common = valid_common & panel[c].notna()

    refit_mask = valid_common & (dt_idx <= refit_cutoff)
    refit_2y_mask = valid_common & (dt_idx >= pd.Timestamp("2023-01-03")) & (dt_idx <= refit_cutoff)
    test_mask = valid_common & (dt_idx >= pd.Timestamp(test_start)) & (dt_idx <= test_ic_cutoff)

    assert dt_idx[refit_mask].max() <= refit_cutoff
    assert dt_idx[test_mask].min() >= pd.Timestamp(test_start)
    assert dt_idx[test_mask].max() <= test_ic_cutoff

    print(
        f"Aligned 2025 OOS samples: Refit(2022-2024)={int(refit_mask.sum()):,} "
        f"({dt_idx[refit_mask].min().date()}..{dt_idx[refit_mask].max().date()}), "
        f"Test(2025)={int(test_mask.sum()):,} ({dt_idx[test_mask].min().date()}..{dt_idx[test_mask].max().date()})"
    )

    y_refit = cs_zscore_series(panel.loc[refit_mask, "label_1d_open"])
    y_test_raw = panel.loc[test_mask, "label_1d_open"]
    bt_start, bt_end = test_cal[1], test_cal[-1]  # 2025-01-03 .. 2025-12-31

    groups_spec = [
        ("Group_A_Alpha158", feat_names, []),
        ("Group_B_2Tail", feat_names + MVP_FACTORS, MVP_FACTORS),
        ("Group_C1_All7", feat_names + FULL_FACTORS, FULL_FACTORS),
    ]

    primary_results = {}
    primary_curves = {}
    primary_preds = {}
    pred_A = None
    ic_A = None

    for gname, cols, extra in groups_spec:
        pred, s_ics, gain = train_and_predict_ensemble(
            X_all.loc[refit_mask, cols],
            y_refit,
            X_all.loc[test_mask, cols],
            y_test_raw,
            seeds,
            colsample,
        )
        primary_preds[gname] = pred
        if gname == "Group_A_Alpha158":
            pred_A = pred
            ic_A = daily_spearman_ic(pred_A, y_test_raw)
            res, curve = evaluate_2025_group(
                gname, pred, y_test_raw, bt_start, bt_end,
                float(ex_cfg["open_cost"]), float(ex_cfg["close_cost"]), seed_ics=s_ics,
            )
        else:
            res, curve = evaluate_2025_group(
                gname, pred, y_test_raw, bt_start, bt_end,
                float(ex_cfg["open_cost"]), float(ex_cfg["close_cost"]),
                pred_A=pred_A, ic_A=ic_A, seed_ics=s_ics, gain_series=gain, extra_factors=extra,
            )
        primary_results[gname] = res
        primary_curves[gname] = curve

    # --- Diagnostic 1: 2Y Rolling Window (2023-2024 -> 2025) Robustness ---
    y_refit_2y = cs_zscore_series(panel.loc[refit_2y_mask, "label_1d_open"])
    win2y_results = {}
    pred_A_2y = None
    ic_A_2y = None
    for gname, cols, extra in groups_spec:
        pred_2y, s_ics_2y, gain_2y = train_and_predict_ensemble(
            X_all.loc[refit_2y_mask, cols],
            y_refit_2y,
            X_all.loc[test_mask, cols],
            y_test_raw,
            seeds,
            colsample,
        )
        if gname == "Group_A_Alpha158":
            pred_A_2y = pred_2y
            ic_A_2y = daily_spearman_ic(pred_A_2y, y_test_raw)
            res_2y, _ = evaluate_2025_group(
                gname, pred_2y, y_test_raw, bt_start, bt_end,
                float(ex_cfg["open_cost"]), float(ex_cfg["close_cost"]), seed_ics=s_ics_2y,
            )
        else:
            res_2y, _ = evaluate_2025_group(
                gname, pred_2y, y_test_raw, bt_start, bt_end,
                float(ex_cfg["open_cost"]), float(ex_cfg["close_cost"]),
                pred_A=pred_A_2y, ic_A=ic_A_2y, seed_ics=s_ics_2y, gain_series=gain_2y, extra_factors=extra,
            )
        win2y_results[gname] = res_2y

    # --- Diagnostic 2: Transaction Cost Sensitivity on frozen 2025 predictions ---
    cost_sens = {}
    for gname, pred in primary_preds.items():
        cost_sens[gname] = {}
        for tier_name, oc, cc in COST_TIERS:
            bt_t, _ = run_qlib_backtest(
                pred, bt_start, bt_end, open_cost=oc, close_cost=cc, exchange_mode="board_aware_open"
            )
            cost_sens[gname][tier_name] = bt_t

    # --- Diagnostic 3: Turnover sensitivity (n_drop=3 vs n_drop=5) ---
    ndrop3_sens = {}
    for gname, pred in primary_preds.items():
        bt_n3, _ = run_qlib_backtest(
            pred, bt_start, bt_end,
            topk=int(st_cfg["topk"]), n_drop=3,
            open_cost=float(ex_cfg["open_cost"]), close_cost=float(ex_cfg["close_cost"]),
            exchange_mode="board_aware_open",
        )
        ndrop3_sens[gname] = bt_n3

    # --- Diagnostic 4: Qlib $change leak impact on 2025 ---
    bt_c1_def_open, curve_c1_def_open = run_qlib_backtest(
        primary_preds["Group_C1_All7"], bt_start, bt_end,
        open_cost=float(ex_cfg["open_cost"]), close_cost=float(ex_cfg["close_cost"]),
        exchange_mode="default_qlib_open",
    )

    # --- Diagnostic 5: Cross-regime 7-factor Univariate IC Stability (Train / Val / Test) ---
    m3_data = importlib.import_module("json").loads(args.m3_summary.read_text(encoding="utf-8"))
    m3_uni = {r["factor"]: r for r in m3_data["univariate_7factors"]}
    regime_ic = []
    for fac in FULL_FACTORS:
        t25 = ic_stats(daily_spearman_ic(panel.loc[test_mask, fac], panel.loc[test_mask, "label_1d_open"]))
        regime_ic.append({
            "factor": fac,
            "train_2022_2023_ic": m3_uni[fac]["train_ic"],
            "val_2024_ic": m3_uni[fac]["val_ic"],
            "test_2025_ic": t25["mean"],
            "test_2025_icir": t25["icir"],
        })

    # --- Save Tables & Charts ---
    tables_dir = ROOT / "reports" / "tables"
    figs_dir = ROOT / "reports" / "figs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "scope": {
            "refit_3y": [train_start, str(dt_idx[refit_mask].max().date())],
            "refit_2y": ["2023-01-03", str(dt_idx[refit_2y_mask].max().date())],
            "test_2025_ic": [test_start, str(dt_idx[test_mask].max().date())],
            "test_2025_backtest": [bt_start, bt_end],
            "refit_3y_rows": int(refit_mask.sum()),
            "refit_2y_rows": int(refit_2y_mask.sum()),
            "test_rows": int(test_mask.sum()),
        },
        "primary_2025_3y_refit": primary_results,
        "robustness_2025_2y_refit": win2y_results,
        "cost_sensitivity_2025": cost_sens,
        "ndrop3_sensitivity_2025": ndrop3_sens,
        "qlib_change_leak_on_C1_2025": bt_c1_def_open,
        "cross_regime_univariate_ic": regime_ic,
    }
    write_json(summary, tables_dir / "m4_test2025_final_summary.json")

    md_lines = [
        "# M4 2025 Out-of-Sample Final Evaluation (Frozen Config)",
        "",
        f"- Refit (2022–2024 purged): `{int(refit_mask.sum()):,}` rows | 2025 Test: `{int(test_mask.sum()):,}` rows | Backtest `{bt_start}`..`{bt_end}`",
        "",
        "## 1. Primary 2025 OOS Comparison (3Y Refit, 5-Seed Ensemble, T+1 Board-Aware Open)",
        "",
        "| Model | RankIC | ICIR | 10D-1D (bps) | Ann Excess (wo Cost) | Ann Excess (w Cost) | IR (w Cost) | MaxDD | Turnover |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ["Group_A_Alpha158", "Group_B_2Tail", "Group_C1_All7"]:
        r = primary_results[key]
        bt = r["backtest"]
        md_lines.append(
            f"| {r['name']} | {r['ensemble_ic']['mean']:.4f} | {r['ensemble_ic']['icir']:.3f} | "
            f"{r['decile_spread_bps']:.2f} | {bt['ann_excess_wo_cost_comp']*100:.2f}% | "
            f"{bt['ann_excess_w_cost_comp']*100:.2f}% | {bt['ir_w_cost']:.3f} | "
            f"{bt['max_dd_excess_w_cost']*100:.2f}% | {bt['ann_turnover']*100:.1f}% |"
        )
    md_lines += [
        "",
        f"- Paired IC diff B - A: `{primary_results['Group_B_2Tail']['paired_ic_diff_vs_A']['mean']:+.5f}` (t = `{primary_results['Group_B_2Tail']['paired_ic_diff_vs_A']['t_stat']:.2f}`)",
        f"- Paired IC diff C1 - A: `{primary_results['Group_C1_All7']['paired_ic_diff_vs_A']['mean']:+.5f}` (t = `{primary_results['Group_C1_All7']['paired_ic_diff_vs_A']['t_stat']:.2f}`)",
        f"- Qlib `$change` leak on C1 (default_qlib_open vs board_aware_open): `{bt_c1_def_open['ann_excess_w_cost_comp']*100:.2f}%` vs `{primary_results['Group_C1_All7']['backtest']['ann_excess_w_cost_comp']*100:.2f}%`",
        "",
        "## 2. 2025 OOS Robustness (2Y Refit 2023–2024)",
        "",
        "| Model | RankIC | ICIR | Ann Excess (w Cost) | IR (w Cost) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for key in ["Group_A_Alpha158", "Group_B_2Tail", "Group_C1_All7"]:
        r = win2y_results[key]
        bt = r["backtest"]
        md_lines.append(
            f"| {r['name']} (2Y) | {r['ensemble_ic']['mean']:.4f} | {r['ensemble_ic']['icir']:.3f} | "
            f"{bt['ann_excess_w_cost_comp']*100:.2f}% | {bt['ir_w_cost']:.3f} |"
        )
    (tables_dir / "m4_test2025_final_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Fig 1: 2025 Excess Return & Drawdown
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for label, cdf, style in [
        ("Group A: Alpha158 (Board-Aware Open)", primary_curves["Group_A_Alpha158"], "-"),
        ("Group B: +2 Tail Factors", primary_curves["Group_B_2Tail"], "-"),
        ("Group C1: +7 Intraday Factors (Frozen)", primary_curves["Group_C1_All7"], "-"),
        ("Group C1: Default Qlib Open (Leak)", curve_c1_def_open, "--"),
    ]:
        ex_r = cdf["return"] - cdf["cost"] - cdf["bench"]
        nav = (1.0 + ex_r).cumprod()
        dd = nav / nav.cummax() - 1.0
        ax1.plot(nav.index, (nav - 1.0) * 100, linestyle=style, label=label)
        ax2.plot(dd.index, dd * 100, linestyle=style, label=label)
    ax1.axhline(0, color="black", linewidth=0.7)
    ax1.set_ylabel("Cumulative Net Excess (%)")
    ax1.set_title("2025 Out-of-Sample Cumulative Excess Return vs SH000300 (After Cost)")
    ax1.legend(fontsize=8.5)
    ax2.set_ylabel("Excess Drawdown (%)")
    ax2.set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(figs_dir / "m4_test2025_excess_curve.png", dpi=150)
    plt.close(fig)

    # Fig 2: Monthly Excess Bars
    months = sorted(primary_results["Group_A_Alpha158"]["monthly_net_excess"].keys())
    x = np.arange(len(months))
    w = 0.26
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, (gname, lbl) in enumerate([
        ("Group_A_Alpha158", "Group A (Alpha158)"),
        ("Group_B_2Tail", "Group B (+2 Tail)"),
        ("Group_C1_All7", "Group C1 (+7 Intraday)"),
    ]):
        vals = [primary_results[gname]["monthly_net_excess"][m] * 100 for m in months]
        ax.bar(x + (i - 1) * w, vals, width=w, label=lbl)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(months, rotation=30, ha="right")
    ax.set_ylabel("Monthly Net Excess Return (%)")
    ax.set_title("2025 Out-of-Sample Monthly Net Excess Return Attribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs_dir / "m4_test2025_monthly_excess.png", dpi=150)
    plt.close(fig)

    # Fig 3: Cost Sensitivity
    tier_labels = [t[0] for t in COST_TIERS]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for gname, lbl in [
        ("Group_A_Alpha158", "Group A (Alpha158)"),
        ("Group_B_2Tail", "Group B (+2 Tail)"),
        ("Group_C1_All7", "Group C1 (+7 Intraday)"),
    ]:
        ex_vals = [cost_sens[gname][t]["ann_excess_w_cost_comp"] * 100 for t in tier_labels]
        ir_vals = [cost_sens[gname][t]["ir_w_cost"] for t in tier_labels]
        ax1.plot(tier_labels, ex_vals, marker="o", label=lbl)
        ax2.plot(tier_labels, ir_vals, marker="o", label=lbl)
    ax1.axhline(0, color="black", linewidth=0.7)
    ax2.axhline(0, color="black", linewidth=0.7)
    ax1.set_title("2025 Annualized Net Excess vs Fee Tiers")
    ax1.set_ylabel("Annualized Net Excess (%)")
    ax2.set_title("2025 Net Information Ratio vs Fee Tiers")
    ax2.set_ylabel("Information Ratio")
    for ax in (ax1, ax2):
        ax.set_xlabel("One-Way Fee Tier (Open / Close)")
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figs_dir / "m4_test2025_cost_sensitivity.png", dpi=150)
    plt.close(fig)

    # Fig 4: Cross-Regime 7-Factor Univariate IC Stability
    reg_df = pd.DataFrame(regime_ic)
    x = np.arange(len(reg_df))
    w = 0.26
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.bar(x - w, reg_df["train_2022_2023_ic"] * 100, width=w, label="Train (2022-2023)")
    ax.bar(x, reg_df["val_2024_ic"] * 100, width=w, label="Val (2024)")
    ax.bar(x + w, reg_df["test_2025_ic"] * 100, width=w, label="Test (2025)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_df["factor"], rotation=25, ha="right")
    ax.set_ylabel("Mean Daily RankIC (%) vs 1D Open")
    ax.set_title("Cross-Regime Univariate RankIC Stability (2022-2025)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs_dir / "m4_full_ic_stability.png", dpi=150)
    plt.close(fig)

    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
