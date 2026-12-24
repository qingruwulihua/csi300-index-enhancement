from __future__ import annotations

import argparse
import importlib
import json
import pickle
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

from common import PROCESSED, QLIB, ROOT, load_config, write_json
from stats_utils import (
    decile_decomposition,
    moving_block_bootstrap_ci,
    newey_west_tstat,
    paired_decile_diff,
)

qlib_open_ex = importlib.import_module("05_qlib_open_exchange")
m2_mod = importlib.import_module("06_run_m2_mvp_val2024")
v2_dev = importlib.import_module("09_run_v2_dev_walkforward")

run_qlib_backtest_v2 = qlib_open_ex.run_qlib_backtest_v2
cs_winsorize_and_zscore = m2_mod.cs_winsorize_and_zscore
daily_spearman_ic = m2_mod.daily_spearman_ic
ic_stats = m2_mod.ic_stats

COST_TIERS = [
    ("0_0bps", 0.0, 0.0),
    ("3_8bps", 0.0003, 0.0008),
    ("5_10bps", 0.0005, 0.0010),
    ("10_15bps", 0.0010, 0.0015),
    ("15_20bps", 0.0015, 0.0020),
]

BLIND_CACHE = PROCESSED / "v2_blind2026_gbdt_cache.pkl"
CNN_BLIND_NPZ = PROCESSED / "cnn1d_blind_2026.npz"
CNN_BLIND_PREDS = PROCESSED / "cnn1d_blind_preds_2026.npz"


def verify_frozen_hashes(frozen: dict) -> None:
    expected = frozen["artifact_sha256"]
    actual = {
        "intraday_factors_v2_dev_prefix": v2_dev.sha256_dev_prefix(PROCESSED / "intraday_factors_v2.parquet", v2_dev.DEV_CUTOFF),
        "exchange_v2_py": v2_dev.sha256_file(ROOT / "src/05_qlib_open_exchange.py"),
    }
    for k, h in expected.items():
        assert actual[k] == h, f"Artifact hash mismatch for {k}: expected {h}, got {actual[k]}"
    print("Frozen V2 artifact SHA-256 verification: PASS")


def build_pred_from_name(
    name: str,
    p_a3: pd.Series,
    e_pure: pd.Series,
    e_cond: pd.Series,
    e_topwt: pd.Series,
    e_cnn: pd.Series | None,
) -> pd.Series:
    if name == "A3_Daily3D":
        return p_a3
    if name.startswith("Res_Pure_3D_g"):
        g = float(name.split("_g")[-1])
        return p_a3 + g * e_pure
    if name.startswith("Res_Cond_3D_g"):
        g = float(name.split("_g")[-1])
        return p_a3 + g * e_cond
    if name.startswith("Res_TopWt_3D_g"):
        g = float(name.split("_g")[-1])
        return p_a3 + g * e_topwt
    if name.startswith("Res_CNN1D_3D_g"):
        assert e_cnn is not None, "CNN1D predictions required for Res_CNN1D_3D"
        g = float(name.split("_g")[-1])
        return p_a3 + g * e_cnn
    if name.startswith("Res_Hybrid_g"):
        assert e_cnn is not None, "CNN1D predictions required for Res_Hybrid"
        parts = name.replace("Res_Hybrid_g", "").split("_")
        gg, gc = float(parts[0]), float(parts[1])
        return p_a3 + gg * e_cond + gc * e_cnn
    raise ValueError(f"Unknown model name: {name}")


def export_cnn_blind(args: argparse.Namespace) -> None:
    frozen = yaml.safe_load(args.frozen_config.read_text(encoding="utf-8"))
    verify_frozen_hashes(frozen)
    exp_cfg = load_config(ROOT / frozen["exp_config"])
    train_start = str(exp_cfg["periods"]["train"][0])
    test_start, test_end = [str(x) for x in exp_cfg["periods"]["test"]]
    kept_v2 = list(frozen["kept_v2_features"])

    qlib.init(provider_uri=str(args.qlib_dir), region="cn")
    feat_exprs, alpha_cols = Alpha158DL.get_feature_config(
        {"kbar": {}, "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]}, "rolling": {}}
    )
    inst_verified = D.instruments(frozen["instruments_verified"])
    inst_quotes = D.instruments(frozen["instruments_quotes"])

    raw_feat = D.features(inst_verified, feat_exprs, start_time=train_start, end_time=test_end)
    raw_feat.columns = alpha_cols
    labels = D.features(
        inst_quotes,
        ["Ref($open, -2)/Ref($open, -1) - 1", "Ref($open, -4)/Ref($open, -1) - 1"],
        start_time=train_start,
        end_time=test_end,
    )
    labels.columns = ["label_1d_open", "label_3d_open"]

    fac = pd.read_parquet(PROCESSED / "intraday_factors_v2.parquet")
    fac["datetime"] = pd.to_datetime(fac["date"])
    fac = fac.set_index(["datetime", "instrument"])[kept_v2]

    panel = raw_feat.join(fac, how="inner").join(labels, how="left")
    if list(panel.index.names) != ["datetime", "instrument"]:
        panel = panel.reorder_levels(["datetime", "instrument"])
    panel = panel.sort_index()

    dt_idx = panel.index.get_level_values("datetime")
    cal = [pd.Timestamp(d) for d in D.calendar(start_time=train_start, end_time=test_end)]
    cal_idx_map = {d: i for i, d in enumerate(cal)}

    all_cols = alpha_cols + kept_v2
    X_all = cs_winsorize_and_zscore(panel, all_cols)
    y_cs_3d = v2_dev.cs_winsorize_and_zscore_series(panel["label_3d_open"])
    y_cs_1d = v2_dev.cs_winsorize_and_zscore_series(panel["label_1d_open"])

    score_valid = panel["tail_ret_orth"].notna()
    train_valid_3d = score_valid & panel["label_3d_open"].notna()
    train_valid_1d = score_valid & panel["label_1d_open"].notna()

    test_dates = [d for d in cal if pd.Timestamp(test_start) <= d <= pd.Timestamp(test_end)]
    eval_start_dt = test_dates[0]
    eval_ic_end = test_dates[-5]

    tr_m3 = v2_dev.mature_train_mask(dt_idx, cal_idx_map, eval_start_dt, 3, train_valid_3d)
    tr_m1 = v2_dev.mature_train_mask(dt_idx, cal_idx_map, eval_start_dt, 1, train_valid_1d)
    sc_m = score_valid & (dt_idx >= eval_start_dt) & (dt_idx <= test_dates[-1])
    y_eval_3d_raw = panel.loc[sc_m & panel["label_3d_open"].notna(), "label_3d_open"]

    print(
        f"2026 Blind Scope: train_3d={int(tr_m3.sum()):,} ({dt_idx[tr_m3].min().date()}..{dt_idx[tr_m3].max().date()}), "
        f"score_2026={int(sc_m.sum()):,} ({dt_idx[sc_m].min().date()}..{dt_idx[sc_m].max().date()}), "
        f"eval_ic_end={eval_ic_end.date()}",
        flush=True,
    )

    p_a1 = v2_dev.fit_predict_raw_ensemble(X_all.loc[tr_m1, alpha_cols], y_cs_1d.loc[tr_m1], X_all.loc[sc_m, alpha_cols])
    p_a3 = v2_dev.fit_predict_raw_ensemble(X_all.loc[tr_m3, alpha_cols], y_cs_3d.loc[tr_m3], X_all.loc[sc_m, alpha_cols])
    p_joint = v2_dev.fit_predict_raw_ensemble(X_all.loc[tr_m3, all_cols], y_cs_3d.loc[tr_m3], X_all.loc[sc_m, all_cols])

    oof_quarters = [
        (f"{yr}-{m1:02d}-01", f"{yr}-{m2:02d}-{d2:02d}")
        for yr in (2023, 2024, 2025)
        for m1, m2, d2 in [(1, 3, 31), (4, 6, 30), (7, 9, 30), (10, 12, 31)]
    ]
    oof_a3 = v2_dev.build_chronological_oof(
        X_all, y_cs_3d, train_valid_3d, dt_idx, cal_idx_map, alpha_cols, oof_quarters, horizon=3
    )
    oof_res = (y_cs_3d.loc[oof_a3.index] - oof_a3).astype("float64")
    oof_rank = v2_dev.cs_percentile_rank(oof_a3)
    test_rank = v2_dev.cs_percentile_rank(p_a3)

    X_oof_pure = X_all.loc[oof_a3.index, kept_v2]
    X_te_pure = X_all.loc[sc_m, kept_v2]
    e_pure = v2_dev.fit_predict_raw_ensemble(X_oof_pure, oof_res, X_te_pure, params_override=v2_dev.STAGE2_LGB_PARAMS)

    X_oof_cond = X_oof_pure.copy(); X_oof_cond["a3_oof_cs_rank"] = oof_rank
    X_te_cond = X_te_pure.copy(); X_te_cond["a3_oof_cs_rank"] = test_rank
    e_cond = v2_dev.fit_predict_raw_ensemble(X_oof_cond, oof_res, X_te_cond, params_override=v2_dev.STAGE2_LGB_PARAMS)

    weights = 1.0 + 1.5 / (1.0 + np.exp(-(oof_rank.to_numpy(dtype="float64") - 0.75) / 0.10))
    e_topwt = v2_dev.fit_predict_raw_ensemble(
        X_oof_cond, oof_res, X_te_cond, params_override=v2_dev.STAGE2_LGB_PARAMS, sample_weight=weights
    )

    # Export CNN blind dataset
    npz = np.load(PROCESSED / "intraday_bars_tensor_v2.npz")
    t_df = pd.DataFrame({
        "datetime": pd.to_datetime(npz["dates"]),
        "instrument": npz["instruments"].astype(str),
        "row_pos": np.arange(len(npz["dates"]), dtype=np.int64),
    }).set_index(["datetime", "instrument"])
    aligned_pos = t_df.reindex(panel.index)["row_pos"]
    assert aligned_pos.notna().all()
    panel_bars = npz["bars"][aligned_pos.to_numpy(dtype=np.int64)].astype(np.float16)

    n_panel = len(panel)
    cnn_y_res = np.zeros(n_panel, dtype=np.float32)
    cnn_a3_rank = np.full(n_panel, 0.5, dtype=np.float32)
    oof_pos = panel.index.get_indexer(oof_a3.index)
    sc_pos = np.flatnonzero(sc_m.to_numpy())
    cnn_y_res[oof_pos] = oof_res.to_numpy(dtype=np.float32)
    cnn_a3_rank[oof_pos] = oof_rank.to_numpy(dtype=np.float32)
    cnn_a3_rank[sc_pos] = test_rank.to_numpy(dtype=np.float32)

    oof_dates = sorted(oof_a3.index.get_level_values("datetime").unique())
    inner_val_start = oof_dates[int(len(oof_dates) * 0.8)]
    inner_max_tr_cidx = cal_idx_map[inner_val_start] - 4
    oof_dt = oof_a3.index.get_level_values("datetime")
    oof_cidx = oof_dt.map(cal_idx_map).to_numpy()

    tr_mask = np.zeros(n_panel, dtype=bool)
    va_mask = np.zeros(n_panel, dtype=bool)
    te_mask = np.zeros(n_panel, dtype=bool)
    tr_mask[oof_pos[oof_cidx <= inner_max_tr_cidx]] = True
    va_mask[oof_pos[oof_dt >= inner_val_start]] = True
    te_mask[sc_pos] = True

    np.savez_compressed(
        CNN_BLIND_NPZ,
        bars=panel_bars,
        y_res=cnn_y_res,
        a3_rank=cnn_a3_rank,
        train_mask=tr_mask,
        val_mask=va_mask,
        test_mask=te_mask,
    )
    with BLIND_CACHE.open("wb") as f:
        pickle.dump(
            {
                "bt_start": str(test_dates[1].date()),
                "bt_end": str(test_dates[-1].date()),
                "eval_ic_end": str(eval_ic_end.date()),
                "p_a1": p_a1,
                "p_a3": p_a3,
                "p_joint": p_joint,
                "e_pure": e_pure,
                "e_cond": e_cond,
                "e_topwt": e_topwt,
                "y_eval_3d_raw": y_eval_3d_raw,
            },
            f,
        )
    print(f"Exported {CNN_BLIND_NPZ} and {BLIND_CACHE}. Ready for Colab GPU Session 2 (--mode blind2026).")


def evaluate_blind(args: argparse.Namespace) -> None:
    frozen = yaml.safe_load(args.frozen_config.read_text(encoding="utf-8"))
    verify_frozen_hashes(frozen)
    with BLIND_CACHE.open("rb") as f:
        cache = pickle.load(f)

    e_cnn = None
    if CNN_BLIND_PREDS.exists():
        cnn_npz = np.load(CNN_BLIND_PREDS)
        e_cnn = pd.Series(cnn_npz["pred_2026"].astype("float64"), index=cache["p_a3"].index, name="score")

    qlib.init(provider_uri=str(args.qlib_dir), region="cn")
    member_dates_map = v2_dev.build_member_dates_map(ROOT / "data/raw/hs300_members_v2.parquet")

    bt_start = cache["bt_start"]
    bt_end = cache["bt_end"]
    eval_ic_end = pd.Timestamp(cache["eval_ic_end"])
    p_a3 = cache["p_a3"]
    y_eval = cache["y_eval_3d_raw"]

    winner_name = frozen["selected_winner"]
    ab_gbdt = frozen["pre_registered_ablation"]["best_gbdt_residual"]
    ab_cnn = frozen["pre_registered_ablation"]["best_cnn_residual"]

    models_to_eval: list[tuple[str, pd.Series]] = [
        ("A1_Daily1D", cache["p_a1"]),
        ("A3_Daily3D", p_a3),
        ("Joint_3D", cache["p_joint"]),
    ]
    seen = {"A1_Daily1D", "A3_Daily3D", "Joint_3D"}
    for mname in [ab_gbdt, ab_cnn, winner_name]:
        if mname not in seen:
            if mname.startswith(("Res_CNN1D", "Res_Hybrid")) and e_cnn is None:
                raise FileNotFoundError(f"Missing {CNN_BLIND_PREDS} required for {mname}")
            pred = build_pred_from_name(
                mname, p_a3, cache["e_pure"], cache["e_cond"], cache["e_topwt"], e_cnn
            )
            models_to_eval.append((mname, pred))
            seen.add(mname)

    results = {}
    curves = {}
    dec_dailies = {}
    r_a3, ic_a3, dec_a3, curve_a3 = v2_dev.evaluate_model_fold(
        "A3_Daily3D", p_a3, y_eval, bt_start, bt_end, member_dates_map, eval_ic_end=eval_ic_end
    )
    results["A3_Daily3D"] = r_a3
    curves["A3_Daily3D"] = curve_a3
    dec_dailies["A3_Daily3D"] = dec_a3

    for mname, pred in models_to_eval:
        if mname == "A3_Daily3D":
            continue
        rm, _, dec_m, curve_m = v2_dev.evaluate_model_fold(
            mname, pred, y_eval, bt_start, bt_end, member_dates_map,
            base_ic=ic_a3, base_decile_daily=dec_a3, base_curve=curve_a3, eval_ic_end=eval_ic_end,
        )
        ex_net = curve_m["return"] - curve_m["cost"] - curve_m["bench"]
        monthly = ex_net.groupby(ex_net.index.to_period("M")).apply(lambda r: float((1.0 + r).prod() - 1.0))
        rm["monthly_net_excess"] = {str(k): round(float(v), 6) for k, v in monthly.items()}
        results[mname] = rm
        curves[mname] = curve_m
        dec_dailies[mname] = dec_m

    # Add monthly for A3
    ex_a3 = curve_a3["return"] - curve_a3["cost"] - curve_a3["bench"]
    m_a3 = ex_a3.groupby(ex_a3.index.to_period("M")).apply(lambda r: float((1.0 + r).prod() - 1.0))
    results["A3_Daily3D"]["monthly_net_excess"] = {str(k): round(float(v), 6) for k, v in m_a3.items()}

    # Cost sensitivity ladder for A3, Joint_3D, and winner
    cost_sens = {}
    for mname, pred in [("A3_Daily3D", p_a3), ("Joint_3D", cache["p_joint"]), (winner_name, dict(models_to_eval)[winner_name])]:
        cost_sens[mname] = {}
        for tname, oc, cc in COST_TIERS:
            bt_t, _, aud_t = run_qlib_backtest_v2(
                pred, bt_start, bt_end, member_dates_map=member_dates_map,
                quotes_codes="csi300_quotes_v2", open_cost=oc, close_cost=cc,
            )
            assert aud_t["out_of_universe_tradable_holding_days"] == 0
            cost_sens[mname][tname] = bt_t

    # Automated pre-registered verdict
    w_res = results[winner_name]
    w_vs = w_res["vs_A3"]
    net_diff_ci_low = w_vs["net_excess_ann_diff_hac10"]["ci95_low"]
    net_diff_mean = w_vs["net_excess_ann_diff_hac10"]["mean"]
    ic_diff_p = w_vs["ic_diff_hac10"]["p_value"]
    ic_diff_mean = w_vs["ic_diff_hac10"]["mean"]
    d10_diff_mean = w_vs["decile_diff"]["d10_diff_bps"]["mean"]
    econ_thr = float(frozen["blind_test_protocol"]["economic_threshold_ann_diff"])

    if (
        net_diff_mean >= econ_thr
        and net_diff_ci_low > 0
        and w_res["backtest"]["ann_excess_w_cost_comp"] > 0
        and w_res["backtest"]["ir_w_cost"] > results["A3_Daily3D"]["backtest"]["ir_w_cost"]
    ):
        verdict = "GO_STRONG"
    elif ic_diff_mean > 0 and ic_diff_p < 0.05 and d10_diff_mean > 0:
        verdict = "GO_SIGNAL_MODERATE_PORTFOLIO"
    elif net_diff_mean > 0 or ic_diff_mean > 0:
        verdict = "MODERATE_INCONCLUSIVE"
    else:
        verdict = "NO_GO"

    tables_dir = ROOT / "reports/tables"
    figs_dir = ROOT / "reports/figs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "scope": {
            "bt_start": bt_start,
            "bt_end": bt_end,
            "eval_ic_end": str(eval_ic_end.date()),
            "winner": winner_name,
            "n_total_dev_trials": frozen["n_total_dev_trials"],
        },
        "verdict": verdict,
        "results_2026": results,
        "cost_sensitivity_2026": cost_sens,
    }
    write_json(summary, tables_dir / "v2_blind_test2026_summary.json")

    md = [
        "# V2 + V3 One-Shot 2026 Blind Evaluation (Frozen Config)",
        "",
        f"- Backtest: `{bt_start}`..`{bt_end}` | Mature 3D IC through: `{eval_ic_end.date()}`",
        f"- Frozen Winner: **`{winner_name}`** | Disclosed Dev Trials: `{frozen['n_total_dev_trials']}` | Verdict: **`{verdict}`**",
        "",
        "| Model | 3D RankIC | ΔIC vs A3 (HAC10 p) | D1 (bps) | D10 (bps) | Net Excess | ΔNet vs A3 (HAC10 95% CI) | IR | MaxDD |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mname, _ in models_to_eval:
        r = results[mname]
        bt = r["backtest"]
        if "vs_A3" in r:
            ic_s = f"{r['vs_A3']['ic_diff_hac10']['mean']:+.5f} (p={r['vs_A3']['ic_diff_hac10']['p_value']:.4f})"
            nd = r["vs_A3"]["net_excess_ann_diff_hac10"]
            net_s = f"{nd['mean']*100:+.2f}% [{nd['ci95_low']*100:+.2f}%, {nd['ci95_high']*100:+.2f}%]"
        else:
            ic_s, net_s = "—", "—"
        md.append(
            f"| {mname} | {r['ic']['mean']:.4f} | {ic_s} | {r['decile']['d1_excess_bps']:+.2f} | "
            f"{r['decile']['d10_excess_bps']:+.2f} | {bt['ann_excess_w_cost_comp']*100:.2f}% | {net_s} | "
            f"{bt['ir_w_cost']:.3f} | {bt['max_dd_excess_w_cost']*100:.2f}% |"
        )
    (tables_dir / "v2_blind_test2026_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Fig 1: 2026 Excess Curve & Drawdown
    plot_names = [m for m, _ in models_to_eval]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for mname in plot_names:
        cdf = curves[mname]
        ex_r = cdf["return"] - cdf["cost"] - cdf["bench"]
        nav = (1.0 + ex_r).cumprod()
        dd = nav / nav.cummax() - 1.0
        ax1.plot(nav.index, (nav - 1.0) * 100, label=mname)
        ax2.plot(dd.index, dd * 100, label=mname)
    ax1.axhline(0, color="black", linewidth=0.7)
    ax1.set_ylabel("Cumulative Net Excess (%)")
    ax1.set_title("2026 Untouched Blind Test: Cumulative Net Excess vs SH000300")
    ax1.legend(fontsize=8.5)
    ax2.set_ylabel("Excess Drawdown (%)")
    ax2.set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(figs_dir / "v2_test2026_excess_curve.png", dpi=150)
    plt.close(fig)

    # Fig 2: D1 vs D10 Decomposition
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(plot_names))
    w = 0.34
    ax.bar(x - w / 2, [results[m]["decile"]["d1_excess_bps"] for m in plot_names], width=w, label="D1 (Short Leg vs EW)")
    ax.bar(x + w / 2, [results[m]["decile"]["d10_excess_bps"] for m in plot_names], width=w, label="D10 (Long Leg vs EW)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_names, rotation=18, ha="right")
    ax.set_ylabel("3D Open Excess Return (bps)")
    ax.set_title("2026 Blind Test: D1 vs D10 Decile Decomposition")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs_dir / "v2_test2026_decile_decomp.png", dpi=150)
    plt.close(fig)

    # Fig 3: Cost Sensitivity
    tier_labels = [t[0] for t in COST_TIERS]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for mname in cost_sens:
        ax1.plot(tier_labels, [cost_sens[mname][t]["ann_excess_w_cost_comp"] * 100 for t in tier_labels], marker="o", label=mname)
        ax2.plot(tier_labels, [cost_sens[mname][t]["ir_w_cost"] for t in tier_labels], marker="o", label=mname)
    ax1.axhline(0, color="black", linewidth=0.7)
    ax2.axhline(0, color="black", linewidth=0.7)
    ax1.set_title("2026 Annualized Net Excess vs Fee Tiers")
    ax1.set_ylabel("Annualized Net Excess (%)")
    ax2.set_title("2026 Net IR vs Fee Tiers")
    ax2.set_ylabel("Information Ratio")
    for ax in (ax1, ax2):
        ax.set_xlabel("One-Way Fee Tier (Open / Close)")
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figs_dir / "v2_test2026_cost_sensitivity.png", dpi=150)
    plt.close(fig)

    # Fig 4: Monthly Net Excess
    months = sorted(results["A3_Daily3D"]["monthly_net_excess"].keys())
    xm = np.arange(len(months))
    bars_models = ["A3_Daily3D", "Joint_3D", winner_name] if winner_name != "Joint_3D" else ["A3_Daily3D", winner_name]
    wm = 0.8 / len(bars_models)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, mname in enumerate(bars_models):
        vals = [results[mname]["monthly_net_excess"][mo] * 100 for mo in months]
        ax.bar(xm + (i - (len(bars_models) - 1) / 2) * wm, vals, width=wm, label=mname)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(xm)
    ax.set_xticklabels(months, rotation=30, ha="right")
    ax.set_ylabel("Monthly Net Excess Return (%)")
    ax.set_title("2026 Blind Test Monthly Net Excess Attribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs_dir / "v2_test2026_monthly_excess.png", dpi=150)
    plt.close(fig)

    print("\n" + "\n".join(md))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V2/V3 one-shot 2026 blind evaluation.")
    parser.add_argument("--frozen-config", type=Path, default=ROOT / "configs/frozen_v2_config.yaml")
    parser.add_argument("--qlib-dir", type=Path, default=QLIB)
    parser.add_argument("--export-cnn-blind", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.export_cnn_blind:
        export_cnn_blind(args)
    elif args.evaluate:
        evaluate_blind(args)
    else:
        parser.error("Specify --export-cnn-blind or --evaluate")


if __name__ == "__main__":
    main()
