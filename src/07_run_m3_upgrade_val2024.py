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

from common import DEFAULT_CONFIG, PROCESSED, QLIB, ROOT, load_config, write_json

qlib_open_ex = importlib.import_module("05_qlib_open_exchange")
m2_mod = importlib.import_module("06_run_m2_mvp_val2024")

run_qlib_backtest = qlib_open_ex.run_qlib_backtest
cs_winsorize_and_zscore = m2_mod.cs_winsorize_and_zscore
cs_zscore_series = m2_mod.cs_zscore_series
daily_spearman_ic = m2_mod.daily_spearman_ic
ic_stats = m2_mod.ic_stats
decile_spread_bps = m2_mod.decile_spread_bps
train_and_predict_ensemble = m2_mod.train_and_predict_ensemble
make_lgb_params = m2_mod.make_lgb_params

SEEDS = [42, 102, 202, 302, 402]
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


def evaluate_group_2024(
    name: str,
    pred: pd.Series,
    y_val_raw: pd.Series,
    bt_start: str,
    bt_end: str,
    pred_A: pd.Series | None = None,
    ic_A: pd.Series | None = None,
    seed_ics: list[float] | None = None,
    gain_series: pd.Series | None = None,
    extra_factors: list[str] | None = None,
) -> tuple[dict, pd.DataFrame]:
    ic = daily_spearman_ic(pred, y_val_raw)
    stats = ic_stats(ic)
    spread = decile_spread_bps(pred, y_val_raw)
    bt, curve = run_qlib_backtest(pred, bt_start, bt_end, exchange_mode="board_aware_open")

    out = {
        "name": name,
        "seed_ics": [round(x, 5) for x in seed_ics] if seed_ics else None,
        "ensemble_ic": stats,
        "decile_spread_bps": spread,
        "backtest": bt,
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
        out["intraday_gain_ranks"] = {
            c: int(gain_series.index.get_loc(c)) + 1 for c in extra_factors
        }
        out["intraday_gain_shares"] = {
            c: round(float(gain_series[c] / gain_series.sum()), 5) for c in extra_factors
        }
    return out, curve


def run_retrain_schedule_2024(
    X_all: pd.DataFrame,
    panel: pd.DataFrame,
    valid_common: pd.Series,
    feat_cols: list[str],
    h1_train_start: str,
    h1_train_cutoff: pd.Timestamp,
    h2_train_start: str,
    h2_train_cutoff: pd.Timestamp,
    val_start: str,
    val_mid_split: str,
    val_1d_cutoff: pd.Timestamp,
) -> tuple[pd.Series, list[float]]:
    dt_idx = panel.index.get_level_values("datetime")

    m_h1_tr = valid_common & (dt_idx >= pd.Timestamp(h1_train_start)) & (dt_idx <= h1_train_cutoff)
    m_h1_va = valid_common & (dt_idx >= pd.Timestamp(val_start)) & (dt_idx < pd.Timestamp(val_mid_split))

    m_h2_tr = valid_common & (dt_idx >= pd.Timestamp(h2_train_start)) & (dt_idx <= h2_train_cutoff)
    m_h2_va = valid_common & (dt_idx >= pd.Timestamp(val_mid_split)) & (dt_idx <= val_1d_cutoff)

    assert dt_idx[m_h1_tr].max() <= h1_train_cutoff
    assert dt_idx[m_h2_tr].max() <= h2_train_cutoff

    p_h1, s_h1, _ = train_and_predict_ensemble(
        X_all.loc[m_h1_tr, feat_cols],
        cs_zscore_series(panel.loc[m_h1_tr, "label_1d_open"]),
        X_all.loc[m_h1_va, feat_cols],
        panel.loc[m_h1_va, "label_1d_open"],
        SEEDS,
        0.8,
    )
    p_h2, s_h2, _ = train_and_predict_ensemble(
        X_all.loc[m_h2_tr, feat_cols],
        cs_zscore_series(panel.loc[m_h2_tr, "label_1d_open"]),
        X_all.loc[m_h2_va, feat_cols],
        panel.loc[m_h2_va, "label_1d_open"],
        SEEDS,
        0.8,
    )
    combined = pd.concat([p_h1, p_h2]).sort_index()
    combined.name = "score"
    return combined, s_h2


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3 single-variable upgrades on 2024 Val (strictly no 2025 data).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--qlib-dir", type=Path, default=QLIB)
    parser.add_argument("--factors", type=Path, default=PROCESSED / "intraday_factors_full.parquet")
    args = parser.parse_args()

    config = load_config(args.config)
    train_start, train_end = [str(x) for x in config["periods"]["train"]]
    val_start, val_end = [str(x) for x in config["periods"]["validation"]]
    if val_end >= "2025-01-01":
        raise ValueError("M3 lockout violated: validation must end before 2025-01-01")

    qlib.init(provider_uri=str(args.qlib_dir), region="cn")

    feat_exprs, feat_names = Alpha158DL.get_feature_config(
        {"kbar": {}, "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]}, "rolling": {}}
    )
    instruments = D.instruments("csi300_verified")
    raw_feat = D.features(instruments, feat_exprs, start_time=train_start, end_time=val_end)
    raw_feat.columns = feat_names

    labels = D.features(instruments, ["Ref($open, -2)/Ref($open, -1) - 1"], start_time=train_start, end_time=val_end)
    labels.columns = ["label_1d_open"]

    full = pd.read_parquet(args.factors)
    full = full.loc[full["date"] <= val_end].copy()
    full["datetime"] = pd.to_datetime(full["date"])
    full = full.set_index(["datetime", "instrument"])[FULL_FACTORS]

    panel = raw_feat.join(full, how="inner").join(labels, how="inner")
    if list(panel.index.names) != ["datetime", "instrument"]:
        panel = panel.reorder_levels(["datetime", "instrument"])
    panel = panel.sort_index()

    all_feat_cols = feat_names + FULL_FACTORS
    X_all = cs_winsorize_and_zscore(panel, all_feat_cols)

    cal = [d.strftime("%Y-%m-%d") for d in D.calendar(start_time=train_start, end_time=val_end)]
    train_cal = [d for d in cal if train_start <= d <= train_end]
    val_cal = [d for d in cal if val_start <= d <= val_end]
    val_h1_cal = [d for d in val_cal if d <= "2024-06-30"]
    val_h2_cal = [d for d in val_cal if d >= "2024-07-01"]

    train_1d_cutoff = pd.Timestamp(train_cal[-3])
    val_h1_1d_cutoff = pd.Timestamp(val_h1_cal[-3])
    val_1d_cutoff = pd.Timestamp(val_cal[-3])
    val_mid_split = val_h2_cal[0]

    dt_idx = panel.index.get_level_values("datetime")
    valid_common = panel["label_1d_open"].notna()
    for c in FULL_FACTORS:
        valid_common = valid_common & panel[c].notna()

    train_mask = valid_common & (dt_idx <= train_1d_cutoff)
    val_mask = valid_common & (dt_idx >= pd.Timestamp(val_start)) & (dt_idx <= val_1d_cutoff)
    assert dt_idx.max() <= pd.Timestamp(val_end)

    print(
        f"Aligned samples (strictly <= {val_end}): "
        f"Train={int(train_mask.sum()):,} ({dt_idx[train_mask].min().date()}..{dt_idx[train_mask].max().date()}), "
        f"Val={int(val_mask.sum()):,} ({dt_idx[val_mask].min().date()}..{dt_idx[val_mask].max().date()})"
    )

    # --- 1. Train-Only Univariate & Redundancy Audit ---
    univariate_rows = []
    train_raw_feat = panel.loc[train_mask, feat_names]
    train_full_fac = panel.loc[train_mask, FULL_FACTORS]
    for fac in FULL_FACTORS:
        t_ic = ic_stats(daily_spearman_ic(panel.loc[train_mask, fac], panel.loc[train_mask, "label_1d_open"]))
        v_ic = ic_stats(daily_spearman_ic(panel.loc[val_mask, fac], panel.loc[val_mask, "label_1d_open"]))
        t_tstat = float(t_ic["icir"] * np.sqrt(t_ic["days"])) if t_ic["days"] > 0 else 0.0
        corrs_a158 = train_raw_feat.apply(lambda col: col.corr(train_full_fac[fac], method="spearman")).abs().dropna()
        univariate_rows.append({
            "factor": fac,
            "train_ic": t_ic["mean"],
            "train_icir": t_ic["icir"],
            "train_abs_t": abs(t_tstat),
            "val_ic": v_ic["mean"],
            "val_icir": v_ic["icir"],
            "max_abs_corr_alpha158": float(corrs_a158.max()),
            "top_alpha158_corr_feat": str(corrs_a158.idxmax()),
        })

    corr_7x7 = train_full_fac.corr(method="spearman")

    # Objective Train-only screening for C2
    passing = [
        r for r in univariate_rows
        if abs(r["train_ic"]) >= 0.008 or abs(r["train_icir"]) >= 0.08
    ]
    passing.sort(key=lambda r: abs(r["train_icir"]), reverse=True)
    kept_c2: list[str] = []
    dropped_c2: list[dict] = []
    for r in univariate_rows:
        if r not in passing:
            dropped_c2.append({"factor": r["factor"], "reason": f"failed_ic_gate (train_ic={r['train_ic']:.4f}, icir={r['train_icir']:.3f})"})
    for r in passing:
        fac = r["factor"]
        conflict = [k for k in kept_c2 if abs(float(corr_7x7.loc[fac, k])) >= 0.70]
        if conflict:
            dropped_c2.append({"factor": fac, "reason": f"collinear_with_{conflict[0]} (|rho|={abs(float(corr_7x7.loc[fac, conflict[0]])):.3f})"})
        else:
            kept_c2.append(fac)
    # Preserve canonical order
    kept_c2 = [f for f in FULL_FACTORS if f in kept_c2]
    print(f"Train-only screening for C2: kept={kept_c2}, dropped={dropped_c2}")

    # --- 2. Single-Variable Progression 1: Factor Sets (Static Train -> 2024 Val) ---
    y_train_1d = cs_zscore_series(panel.loc[train_mask, "label_1d_open"])
    y_val_raw_1d = panel.loc[val_mask, "label_1d_open"]
    bt_start, bt_end = val_cal[1], val_cal[-1]

    groups_spec = [
        ("Group_A_Alpha158", feat_names, []),
        ("Group_B_2Tail", feat_names + MVP_FACTORS, MVP_FACTORS),
        ("Group_C1_All7", feat_names + FULL_FACTORS, FULL_FACTORS),
    ]
    c2_is_duplicate = (set(kept_c2) == set(MVP_FACTORS)) or (set(kept_c2) == set(FULL_FACTORS))
    if not c2_is_duplicate and kept_c2:
        groups_spec.append(("Group_C2_Screened", feat_names + kept_c2, kept_c2))

    results = {}
    curves = {}
    pred_A = None
    ic_A = None
    preds_map = {}

    for gname, cols, extra in groups_spec:
        pred, s_ics, gain = train_and_predict_ensemble(
            X_all.loc[train_mask, cols],
            y_train_1d,
            X_all.loc[val_mask, cols],
            y_val_raw_1d,
            SEEDS,
            0.8,
        )
        preds_map[gname] = (pred, cols, extra)
        if gname == "Group_A_Alpha158":
            pred_A = pred
            ic_A = daily_spearman_ic(pred_A, y_val_raw_1d)
            res, curve = evaluate_group_2024(gname, pred, y_val_raw_1d, bt_start, bt_end, seed_ics=s_ics)
        else:
            res, curve = evaluate_group_2024(
                gname, pred, y_val_raw_1d, bt_start, bt_end,
                pred_A=pred_A, ic_A=ic_A, seed_ics=s_ics, gain_series=gain, extra_factors=extra,
            )
        results[gname] = res
        curves[gname] = curve

    # Pick best feature group among {B, C1, C2} by composite 2024 Val RankIC + Net IR
    candidate_groups = [k for k in results if k != "Group_A_Alpha158"]
    best_feat_group = max(
        candidate_groups,
        key=lambda k: (results[k]["ensemble_ic"]["mean"] * 100.0 + results[k]["backtest"]["ir_w_cost"]),
    )
    _, best_cols, best_extra = preds_map[best_feat_group]
    print(f"Best static feature group on 2024 Val: {best_feat_group} (extra={best_extra})")

    # --- 3. Single-Variable Progression 2: Training Schedule (Static vs Rolling 2Y vs Expanding) ---
    pred_roll, s_h2_roll = run_retrain_schedule_2024(
        X_all, panel, valid_common, best_cols,
        train_start, train_1d_cutoff,
        "2022-07-01", val_h1_1d_cutoff,
        val_start, val_mid_split, val_1d_cutoff,
    )
    pred_exp, s_h2_exp = run_retrain_schedule_2024(
        X_all, panel, valid_common, best_cols,
        train_start, train_1d_cutoff,
        train_start, val_h1_1d_cutoff,
        val_start, val_mid_split, val_1d_cutoff,
    )

    res_roll, curve_roll = evaluate_group_2024(
        f"Group_D_Rolling2Y_{best_feat_group}", pred_roll, y_val_raw_1d, bt_start, bt_end,
        pred_A=pred_A, ic_A=ic_A, seed_ics=s_h2_roll,
    )
    res_exp, curve_exp = evaluate_group_2024(
        f"Group_D_Expanding_{best_feat_group}", pred_exp, y_val_raw_1d, bt_start, bt_end,
        pred_A=pred_A, ic_A=ic_A, seed_ics=s_h2_exp,
    )
    results["Group_D_Rolling2Y"] = res_roll
    results["Group_D_Expanding"] = res_exp
    curves["Group_D_Rolling2Y"] = curve_roll
    curves["Group_D_Expanding"] = curve_exp

    # H2-only isolation metrics (2024-07-01..2024-12-31)
    h2_mask = y_val_raw_1d.index.get_level_values("datetime") >= pd.Timestamp(val_mid_split)
    h2_bt_start = val_h2_cal[1]
    h2_summary = {}
    for label, p_series in [
        ("Static_Best", preds_map[best_feat_group][0]),
        ("Rolling_2Y_Best", pred_roll),
        ("Expanding_Best", pred_exp),
    ]:
        h2_ic = ic_stats(daily_spearman_ic(p_series.loc[h2_mask], y_val_raw_1d.loc[h2_mask]))
        h2_bt, _ = run_qlib_backtest(p_series, h2_bt_start, bt_end, exchange_mode="board_aware_open")
        h2_summary[label] = {"h2_ic": h2_ic["mean"], "h2_icir": h2_ic["icir"], "h2_backtest": h2_bt}

    # Determine winning training schedule
    sched_candidates = {
        "static": results[best_feat_group],
        "rolling_2y": res_roll,
        "expanding": res_exp,
    }
    best_schedule = max(
        sched_candidates.keys(),
        key=lambda k: (sched_candidates[k]["ensemble_ic"]["mean"] * 100.0 + sched_candidates[k]["backtest"]["ir_w_cost"]),
    )

    # Also run Group A under winning retraining schedule if != static
    if best_schedule != "static":
        h2_start_a = "2022-07-01" if best_schedule == "rolling_2y" else train_start
        pred_A_sched, s_h2_a = run_retrain_schedule_2024(
            X_all, panel, valid_common, feat_names,
            train_start, train_1d_cutoff,
            h2_start_a, val_h1_1d_cutoff,
            val_start, val_mid_split, val_1d_cutoff,
        )
        res_A_sched, curve_A_sched = evaluate_group_2024(
            f"Group_A_{best_schedule}", pred_A_sched, y_val_raw_1d, bt_start, bt_end, seed_ics=s_h2_a,
        )
        results[f"Group_A_{best_schedule}"] = res_A_sched
        curves[f"Group_A_{best_schedule}"] = curve_A_sched

    # --- 4. Save Tables, Charts & Proposed Frozen Config ---
    tables_dir = ROOT / "reports" / "tables"
    figs_dir = ROOT / "reports" / "figs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "scope": {
            "train": [train_start, str(dt_idx[train_mask].max().date())],
            "val": [val_start, str(dt_idx[val_mask].max().date())],
            "backtest": [bt_start, bt_end],
            "train_rows": int(train_mask.sum()),
            "val_rows": int(val_mask.sum()),
            "test_2025_untouched": True,
        },
        "univariate_7factors": univariate_rows,
        "train_7x7_spearman_corr": corr_7x7.round(4).to_dict(),
        "c2_screening": {"kept": kept_c2, "dropped": dropped_c2, "duplicate_of_B_or_C1": c2_is_duplicate},
        "results_2024": results,
        "h2_retraining_isolation_2024": h2_summary,
        "selection": {"best_feature_group": best_feat_group, "best_extra_factors": best_extra, "best_schedule": best_schedule},
    }
    write_json(summary, tables_dir / "m3_val2024_upgrade_summary.json")

    md_lines = [
        "# M3 2024 Validation Single-Variable Upgrade Summary (2025 Untouched)",
        "",
        f"- Aligned samples: Train `{int(train_mask.sum()):,}` | Val `{int(val_mask.sum()):,}` | Backtest `{bt_start}`..`{bt_end}`",
        f"- C2 Train-only screening kept `{kept_c2}`, dropped `{dropped_c2}` (duplicate={c2_is_duplicate})",
        "",
        "## 2024 Validation Model Comparison (5-Seed Ensemble, T+1 Board-Aware Open)",
        "",
        "| Model | RankIC | ICIR | 10D-1D (bps) | Ann Excess (wo Cost) | Ann Excess (w Cost) | IR (w Cost) | MaxDD | Turnover |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, r in results.items():
        bt = r["backtest"]
        md_lines.append(
            f"| {r['name']} | {r['ensemble_ic']['mean']:.4f} | {r['ensemble_ic']['icir']:.3f} | "
            f"{r['decile_spread_bps']:.2f} | {bt['ann_excess_wo_cost_comp']*100:.2f}% | "
            f"{bt['ann_excess_w_cost_comp']*100:.2f}% | {bt['ir_w_cost']:.3f} | "
            f"{bt['max_dd_excess_w_cost']*100:.2f}% | {bt['ann_turnover']*100:.1f}% |"
        )
    md_lines += [
        "",
        f"- **Selected for M4 Freeze**: feature_group=`{best_feat_group}` ({len(best_extra)} intraday factors: `{best_extra}`), schedule=`{best_schedule}`",
    ]
    (tables_dir / "m3_val2024_upgrade_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Figure 1: 7-factor Train vs Val RankIC + 7x7 Heatmap
    uni_df = pd.DataFrame(univariate_rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    x = np.arange(len(uni_df))
    w = 0.36
    ax1.bar(x - w / 2, uni_df["train_ic"] * 100, width=w, label="Train (2022-2023)")
    ax1.bar(x + w / 2, uni_df["val_ic"] * 100, width=w, label="Val (2024)")
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(uni_df["factor"], rotation=30, ha="right")
    ax1.set_ylabel("Mean Daily RankIC (%) vs 1D Open")
    ax1.set_title("7 Intraday Factors: Univariate RankIC (1D Open)")
    ax1.legend()

    im = ax2.imshow(corr_7x7.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax2.set_xticks(np.arange(len(FULL_FACTORS)))
    ax2.set_yticks(np.arange(len(FULL_FACTORS)))
    ax2.set_xticklabels(FULL_FACTORS, rotation=30, ha="right")
    ax2.set_yticklabels(FULL_FACTORS)
    for i in range(len(FULL_FACTORS)):
        for j in range(len(FULL_FACTORS)):
            ax2.text(j, i, f"{corr_7x7.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax2.set_title("Train-Set Spearman Correlation Matrix")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(figs_dir / "m3_val2024_factor_corr_ic.png", dpi=150)
    plt.close(fig)

    # Figure 2: Excess return curves
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for key, cdf in curves.items():
        ex_r = cdf["return"] - cdf["cost"] - cdf["bench"]
        nav = (1.0 + ex_r).cumprod()
        dd = nav / nav.cummax() - 1.0
        ax1.plot(nav.index, (nav - 1.0) * 100, label=key)
        ax2.plot(dd.index, dd * 100, label=key)
    ax1.axhline(0, color="black", linewidth=0.7)
    ax1.set_ylabel("Cumulative Net Excess (%)")
    ax1.set_title("2024 Validation Cumulative Net Excess Return (Single-Variable Upgrades)")
    ax1.legend(fontsize=8.5)
    ax2.set_ylabel("Excess Drawdown (%)")
    ax2.set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(figs_dir / "m3_val2024_ab_cd_curves.png", dpi=150)
    plt.close(fig)

    # Write proposed frozen M4 config
    frozen_cfg = {
        "qlib_release": config["qlib_release"],
        "instruments": "csi300_verified",
        "periods": config["periods"],
        "selected_model": {
            "best_feature_group": best_feat_group,
            "mvp_intraday_factors": MVP_FACTORS,
            "selected_intraday_factors": best_extra,
            "training_schedule": best_schedule,
            "seeds": SEEDS,
            "lgb_params": make_lgb_params(42, 0.8),
        },
        "exchange": {
            "mode": "board_aware_open",
            "deal_price": "open",
            "main_limit": 0.098,
            "board20_limit": 0.195,
            "open_cost": 0.0005,
            "close_cost": 0.0010,
            "min_cost": 5.0,
        },
        "strategy": {
            "class": "TopkDropoutStrategy",
            "topk": 30,
            "n_drop": 5,
            "benchmark": "SH000300",
        },
    }
    frozen_path = ROOT / "configs" / "frozen_m4_config.yaml"
    frozen_path.write_text(yaml.safe_dump(frozen_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print("\n" + "\n".join(md_lines))
    print(f"\nProposed frozen config written to {frozen_path.resolve()}")


if __name__ == "__main__":
    main()
