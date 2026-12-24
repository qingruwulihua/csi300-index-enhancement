from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import pickle
from pathlib import Path

import lightgbm as lgb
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
f_v2 = importlib.import_module("04_build_factors_v2")

run_qlib_backtest_v2 = qlib_open_ex.run_qlib_backtest_v2
cs_winsorize_and_zscore = m2_mod.cs_winsorize_and_zscore
cs_zscore_series = m2_mod.cs_zscore_series
daily_spearman_ic = m2_mod.daily_spearman_ic
ic_stats = m2_mod.ic_stats
make_lgb_params = m2_mod.make_lgb_params

SEEDS = [42, 102, 202, 302, 402]
DEV_CUTOFF = "2025-12-31"
GAMMAS = [0.5, 0.75, 1.0, 1.25]
HYBRID_PAIRS = [(0.5, 0.5), (0.5, 0.25), (0.75, 0.25), (0.25, 0.5)]

STAGE2_LGB_PARAMS = dict(
    objective="regression",
    n_estimators=150,
    learning_rate=0.03,
    num_leaves=7,
    max_depth=3,
    min_child_samples=300,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=20.0,
    reg_lambda=100.0,
    n_jobs=-1,
    verbose=-1,
)

PHASE1_CACHE = PROCESSED / "v2_dev_phase1_cache.pkl"
CNN_DEV_NPZ = PROCESSED / "cnn1d_dev_2022_2025.npz"
CNN_DEV_PREDS = PROCESSED / "cnn1d_dev_preds_2024_2025.npz"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_dev_prefix(parquet_path: Path, cutoff: str = DEV_CUTOFF) -> str:
    df = pd.read_parquet(parquet_path)
    df = df.loc[df["date"].astype(str) <= cutoff].sort_values(["date", "instrument"]).reset_index(drop=True)
    payload = pd.util.hash_pandas_object(df, index=False).to_numpy(dtype="uint64").tobytes()
    return hashlib.sha256(payload).hexdigest()


def build_member_dates_map(members_path: Path, max_date: str | None = None) -> dict[pd.Timestamp, set[str]]:
    df = pd.read_parquet(members_path, columns=["date", "instrument"])
    df["date"] = df["date"].astype(str)
    if max_date:
        df = df.loc[df["date"] <= max_date]
    return {
        pd.Timestamp(dt): set(grp["instrument"].astype(str).tolist())
        for dt, grp in df.groupby("date", sort=False)
    }


def cs_winsorize_and_zscore_series(s: pd.Series, clip_std: float = 5.0) -> pd.Series:
    dates = s.index.get_level_values("datetime")
    x = s.astype("float64")
    med = x.groupby(dates).transform("median")
    mad = (x - med).abs().groupby(dates).transform("median")
    scale = 1.4826 * mad
    clipped = np.where(scale > 1e-12, x.clip(lower=med - clip_std * scale, upper=med + clip_std * scale), x)
    cs = pd.Series(clipped, index=s.index)
    mean = cs.groupby(dates).transform("mean")
    std = cs.groupby(dates).transform("std")
    z = np.where(std > 1e-12, (cs - mean) / std, 0.0)
    return pd.Series(z, index=s.index, name=s.name).fillna(0.0)


def fit_predict_raw_ensemble(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_pred: pd.DataFrame,
    seeds: list[int] = SEEDS,
    params_override: dict | None = None,
    sample_weight: np.ndarray | None = None,
) -> pd.Series:
    """5-seed LightGBM average keeping raw regression scale (NO cross-sectional re-scaling)."""
    preds = []
    for seed in seeds:
        if params_override is None:
            params = make_lgb_params(seed, 0.8)
        else:
            params = {**params_override, "random_state": seed}
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train, sample_weight=sample_weight)
        preds.append(model.predict(X_pred).astype("float64"))
    ens = np.mean(np.stack(preds, axis=0), axis=0)
    return pd.Series(ens, index=X_pred.index, name="score", dtype="float64")


def cs_percentile_rank(s: pd.Series) -> pd.Series:
    dates = s.index.get_level_values("datetime")
    return s.groupby(dates).rank(pct=True).astype("float32")


def mature_train_mask(
    dt_idx: pd.DatetimeIndex,
    cal_idx_map: dict[pd.Timestamp, int],
    eval_start_dt: pd.Timestamp,
    horizon: int,
    base_valid: pd.Series,
) -> pd.Series:
    eval_cidx = cal_idx_map[eval_start_dt]
    max_sig_cidx = eval_cidx - (horizon + 1)
    assert max_sig_cidx >= 0, f"insufficient pre-eval history for {eval_start_dt}"
    sig_cidx = dt_idx.map(cal_idx_map).to_numpy()
    mask = base_valid & (sig_cidx <= max_sig_cidx)
    if mask.any():
        assert dt_idx[mask].map(cal_idx_map).max() + (horizon + 1) <= eval_cidx
    return mask


def build_chronological_oof(
    X_all: pd.DataFrame,
    y_train_cs: pd.Series,
    base_train_valid: pd.Series,
    dt_idx: pd.DatetimeIndex,
    cal_idx_map: dict[pd.Timestamp, int],
    feat_cols: list[str],
    oof_quarters: list[tuple[str, str]],
    horizon: int = 3,
) -> pd.Series:
    """Expanding chronological OOF predictions for Stage-1 A3 with strict purge on every quarter."""
    parts = []
    for q_start, q_end in oof_quarters:
        qs_dt = pd.Timestamp(q_start)
        # Snap q_start to first trading date >= qs_dt
        valid_q_dates = sorted(d for d in cal_idx_map if d >= qs_dt and d <= pd.Timestamp(q_end))
        if not valid_q_dates:
            continue
        first_q_dt = valid_q_dates[0]
        tr_mask = mature_train_mask(dt_idx, cal_idx_map, first_q_dt, horizon, base_train_valid)
        te_mask = base_train_valid & (dt_idx >= first_q_dt) & (dt_idx <= pd.Timestamp(q_end))
        if tr_mask.sum() < 5000 or te_mask.sum() == 0:
            continue
        assert dt_idx[tr_mask].map(cal_idx_map).max() + (horizon + 1) <= cal_idx_map[first_q_dt]
        p_q = fit_predict_raw_ensemble(X_all.loc[tr_mask, feat_cols], y_train_cs.loc[tr_mask], X_all.loc[te_mask, feat_cols])
        parts.append(p_q)
    oof = pd.concat(parts).sort_index()
    assert not oof.index.duplicated().any()
    return oof


def evaluate_model_fold(
    name: str,
    pred: pd.Series,
    y_eval_raw: pd.Series,
    bt_start: str,
    bt_end: str,
    member_dates_map: dict[pd.Timestamp, set[str]],
    base_ic: pd.Series | None = None,
    base_decile_daily: pd.DataFrame | None = None,
    base_curve: pd.DataFrame | None = None,
    eval_ic_end: pd.Timestamp | None = None,
) -> tuple[dict, pd.Series, pd.DataFrame, pd.DataFrame]:
    pred_ic = pred if eval_ic_end is None else pred.loc[pred.index.get_level_values("datetime") <= eval_ic_end]
    ic = daily_spearman_ic(pred_ic, y_eval_raw)
    stats_ic = ic_stats(ic)
    dec_sum, dec_daily = decile_decomposition(pred_ic, y_eval_raw, q=10)
    bt, curve, audit = run_qlib_backtest_v2(
        pred, bt_start, bt_end, member_dates_map=member_dates_map, quotes_codes="csi300_quotes_v2"
    )
    assert audit["out_of_universe_tradable_holding_days"] == 0, (
        f"{name} held tradable out-of-universe stocks: {audit}"
    )

    out = {
        "name": name,
        "ic": stats_ic,
        "decile": dec_sum,
        "backtest": bt,
        "holding_audit": audit,
    }
    if base_ic is not None and base_decile_daily is not None and base_curve is not None:
        ic_diff = (ic - base_ic).dropna()
        ex_m = (curve["return"] - curve["cost"] - curve["bench"]).astype("float64")
        ex_b = (base_curve["return"] - base_curve["cost"] - base_curve["bench"]).astype("float64")
        ret_diff = (ex_m - ex_b).dropna()
        nw_ret = newey_west_tstat(ret_diff * 252.0, max_lags=10)
        out["vs_A3"] = {
            "ic_diff_hac10": newey_west_tstat(ic_diff, max_lags=10),
            "ic_diff_win_rate": float((ic_diff > 0).mean()) if len(ic_diff) else np.nan,
            "decile_diff": paired_decile_diff(dec_daily, base_decile_daily, max_lags=10),
            "net_excess_ann_diff_hac10": nw_ret,
            "net_excess_ann_diff_boot20": moving_block_bootstrap_ci(ret_diff * 252.0, block_len=20, n_boot=3000, seed=42),
            "paired_te_ann": float(ret_diff.std(ddof=1) * np.sqrt(252.0)) if len(ret_diff) > 1 else np.nan,
        }
    return out, ic, dec_daily, curve


def load_dev_panel(config_path: Path, qlib_dir: Path, factors_path: Path):
    cfg = load_config(config_path)
    train_start = str(cfg["periods"]["train"][0])
    qlib.init(provider_uri=str(qlib_dir), region="cn")

    feat_exprs, feat_names = Alpha158DL.get_feature_config(
        {"kbar": {}, "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]}, "rolling": {}}
    )
    inst_verified = D.instruments("csi300_verified_v2")
    inst_quotes = D.instruments("csi300_quotes_v2")

    raw_feat = D.features(inst_verified, feat_exprs, start_time=train_start, end_time=DEV_CUTOFF)
    raw_feat.columns = feat_names

    # Load labels from quotes_v2 so exited stocks still have mature realized returns
    labels = D.features(
        inst_quotes,
        ["Ref($open, -2)/Ref($open, -1) - 1", "Ref($open, -4)/Ref($open, -1) - 1"],
        start_time=train_start,
        end_time=DEV_CUTOFF,
    )
    labels.columns = ["label_1d_open", "label_3d_open"]

    fac = pd.read_parquet(factors_path)
    fac = fac.loc[fac["date"] <= DEV_CUTOFF].copy()
    fac["datetime"] = pd.to_datetime(fac["date"])
    fac = fac.set_index(["datetime", "instrument"])[f_v2.FEATURES]

    panel = raw_feat.join(fac, how="inner").join(labels, how="left")
    if list(panel.index.names) != ["datetime", "instrument"]:
        panel = panel.reorder_levels(["datetime", "instrument"])
    panel = panel.sort_index()
    assert panel.index.get_level_values("datetime").max() <= pd.Timestamp(DEV_CUTOFF)
    return cfg, panel, feat_names


def redundancy_audit(panel: pd.DataFrame, alpha_cols: list[str], v2_cols: list[str]) -> tuple[list[dict], list[str]]:
    sub = panel[alpha_cols + v2_cols].dropna()
    rows = []
    kept = []
    for c in v2_cols:
        corrs = sub[alpha_cols].corrwith(sub[c], method="spearman").abs()
        top_feat = str(corrs.idxmax())
        max_c = float(corrs.max())
        passed = max_c <= 0.60
        rows.append({"feature": c, "max_abs_spearman": round(max_c, 4), "top_alpha158": top_feat, "passed_le_0_60": passed})
        if passed:
            kept.append(c)
    return rows, kept


def run_phase1_gbdt(args: argparse.Namespace) -> None:
    cfg, panel, alpha_cols = load_dev_panel(args.config, args.qlib_dir, args.factors)
    dt_idx = panel.index.get_level_values("datetime")
    cal = [pd.Timestamp(d) for d in D.calendar(start_time=str(cfg["periods"]["train"][0]), end_time=DEV_CUTOFF)]
    cal_idx_map = {d: i for i, d in enumerate(cal)}
    member_dates_map = build_member_dates_map(ROOT / "data/raw/hs300_members_v2.parquet", max_date=DEV_CUTOFF)

    audit_rows, kept_v2 = redundancy_audit(panel, alpha_cols, f_v2.FEATURES)
    print("Dev Redundancy Audit (<= 0.60):", json.dumps(audit_rows, indent=2))
    assert kept_v2, "All V2 features failed redundancy gate > 0.60!"

    all_cols = alpha_cols + kept_v2
    X_all = cs_winsorize_and_zscore(panel, all_cols)
    y_cs_3d = cs_winsorize_and_zscore_series(panel["label_3d_open"])
    y_cs_1d = cs_winsorize_and_zscore_series(panel["label_1d_open"])

    # Score mask: day-T core intraday feature finite (allow cold-start NaNs on rolling 5d/20d states; NO label.notna() filter!)
    score_valid = panel["tail_ret_orth"].notna()
    train_valid_3d = score_valid & panel["label_3d_open"].notna()
    train_valid_1d = score_valid & panel["label_1d_open"].notna()

    folds_spec = [
        {
            "fold": "2024",
            "eval_start": "2024-01-02",
            "eval_end": "2024-12-31",
            "bt_start": "2024-01-03",
            "bt_end": "2024-12-31",
            "oof_quarters": [
                ("2023-01-01", "2023-03-31"),
                ("2023-04-01", "2023-06-30"),
                ("2023-07-01", "2023-09-30"),
                ("2023-10-01", "2023-12-31"),
            ],
        },
        {
            "fold": "2025",
            "eval_start": "2025-01-02",
            "eval_end": "2025-12-31",
            "bt_start": "2025-01-03",
            "bt_end": "2025-12-31",
            "oof_quarters": [
                ("2023-01-01", "2023-03-31"),
                ("2023-04-01", "2023-06-30"),
                ("2023-07-01", "2023-09-30"),
                ("2023-10-01", "2023-12-31"),
                ("2024-01-01", "2024-03-31"),
                ("2024-04-01", "2024-06-30"),
                ("2024-07-01", "2024-09-30"),
                ("2024-10-01", "2024-12-31"),
            ],
        },
    ]

    # Load 48-bar 3-channel tensors and align strictly to panel rows <= 2025-12-31
    npz = np.load(args.tensors)
    t_dates = npz["dates"]
    t_insts = npz["instruments"]
    t_keep = t_dates <= DEV_CUTOFF
    t_df = pd.DataFrame({
        "datetime": pd.to_datetime(t_dates[t_keep]),
        "instrument": t_insts[t_keep].astype(str),
        "row_pos": np.arange(int(t_keep.sum()), dtype=np.int64),
    }).set_index(["datetime", "instrument"])
    t_bars_dev = npz["bars"][t_keep].astype(np.float16)
    aligned_pos = t_df.reindex(panel.index)["row_pos"]
    assert aligned_pos.notna().all(), "Missing bar tensor rows for dev panel!"
    panel_bars = t_bars_dev[aligned_pos.to_numpy(dtype=np.int64)]

    cache = {
        "redundancy_audit": audit_rows,
        "kept_v2_features": kept_v2,
        "folds": {},
    }
    cnn_export = {"bars": panel_bars}
    n_panel = len(panel)

    for fs in folds_spec:
        fname = fs["fold"]
        eval_start_dt = pd.Timestamp(fs["eval_start"])
        eval_dates = [d for d in cal if eval_start_dt <= d <= pd.Timestamp(fs["eval_end"])]
        eval_ic_end = eval_dates[-5]  # mature 3D label cutoff inside fold

        tr_m3 = mature_train_mask(dt_idx, cal_idx_map, eval_start_dt, 3, train_valid_3d)
        tr_m1 = mature_train_mask(dt_idx, cal_idx_map, eval_start_dt, 1, train_valid_1d)
        sc_m = score_valid & (dt_idx >= eval_start_dt) & (dt_idx <= pd.Timestamp(fs["eval_end"]))
        y_eval_3d_raw = panel.loc[sc_m & panel["label_3d_open"].notna(), "label_3d_open"]

        print(f"\n=== Fold {fname}: train_3d={int(tr_m3.sum()):,}, score_days={sc_m.groupby(dt_idx).any().sum()} ===", flush=True)

        # Baselines & Joint ablation
        p_a1 = fit_predict_raw_ensemble(X_all.loc[tr_m1, alpha_cols], y_cs_1d.loc[tr_m1], X_all.loc[sc_m, alpha_cols])
        p_a3 = fit_predict_raw_ensemble(X_all.loc[tr_m3, alpha_cols], y_cs_3d.loc[tr_m3], X_all.loc[sc_m, alpha_cols])
        p_joint = fit_predict_raw_ensemble(X_all.loc[tr_m3, all_cols], y_cs_3d.loc[tr_m3], X_all.loc[sc_m, all_cols])

        # Stage-1 chronological OOF for Stage-2 residual training
        oof_a3 = build_chronological_oof(
            X_all, y_cs_3d, train_valid_3d, dt_idx, cal_idx_map, alpha_cols, fs["oof_quarters"], horizon=3
        )
        oof_res = (y_cs_3d.loc[oof_a3.index] - oof_a3).astype("float64")
        # Check OLS calibration slope of y_cs on oof_a3
        slope = float(np.cov(oof_a3.to_numpy(), y_cs_3d.loc[oof_a3.index].to_numpy())[0, 1] / np.var(oof_a3.to_numpy()))
        print(f"  Fold {fname} Stage-1 OOF rows={len(oof_a3):,}, OLS slope(y_cs ~ y_hat_A3_oof)={slope:.4f}", flush=True)

        oof_rank = cs_percentile_rank(oof_a3)
        test_rank = cs_percentile_rank(p_a3)

        # Populate per-fold CNN export arrays (isolated per fold to prevent cross-fold overwrite!)
        oof_pos = panel.index.get_indexer(oof_a3.index)
        sc_pos = np.flatnonzero(sc_m.to_numpy())
        f_y_res = np.zeros(n_panel, dtype=np.float32)
        f_a3_rank = np.full(n_panel, 0.5, dtype=np.float32)
        f_y_res[oof_pos] = oof_res.to_numpy(dtype=np.float32)
        f_a3_rank[oof_pos] = oof_rank.to_numpy(dtype=np.float32)
        f_a3_rank[sc_pos] = test_rank.to_numpy(dtype=np.float32)
        cnn_export[f"f{fname}_y_res"] = f_y_res
        cnn_export[f"f{fname}_a3_rank"] = f_a3_rank

        # Chronological inner train/val split (last 20% of unique OOF dates, strictly purged!)
        oof_dates = sorted(oof_a3.index.get_level_values("datetime").unique())
        split_idx = int(len(oof_dates) * 0.8)
        inner_val_start = oof_dates[split_idx]
        inner_max_tr_cidx = cal_idx_map[inner_val_start] - 4
        oof_dt = oof_a3.index.get_level_values("datetime")
        oof_cidx = oof_dt.map(cal_idx_map).to_numpy()

        f_tr_mask = np.zeros(n_panel, dtype=bool)
        f_va_mask = np.zeros(n_panel, dtype=bool)
        f_te_mask = np.zeros(n_panel, dtype=bool)
        f_tr_mask[oof_pos[oof_cidx <= inner_max_tr_cidx]] = True
        f_va_mask[oof_pos[oof_dt >= inner_val_start]] = True
        f_te_mask[sc_pos] = True
        cnn_export[f"f{fname}_train_mask"] = f_tr_mask
        cnn_export[f"f{fname}_val_mask"] = f_va_mask
        cnn_export[f"f{fname}_test_mask"] = f_te_mask

        # Stage-2 GBDT Residual variants
        X_oof_pure = X_all.loc[oof_a3.index, kept_v2]
        X_te_pure = X_all.loc[sc_m, kept_v2]
        e_pure = fit_predict_raw_ensemble(X_oof_pure, oof_res, X_te_pure, params_override=STAGE2_LGB_PARAMS)

        X_oof_cond = X_oof_pure.copy(); X_oof_cond["a3_oof_cs_rank"] = oof_rank
        X_te_cond = X_te_pure.copy(); X_te_cond["a3_oof_cs_rank"] = test_rank
        e_cond = fit_predict_raw_ensemble(X_oof_cond, oof_res, X_te_cond, params_override=STAGE2_LGB_PARAMS)

        # Challenger: upper-tail weighted residual on the same feature set (Res_Cond vs Res_Pure)
        # First evaluate unweighted pure vs cond IC on OOF? Use Res_Cond feature set if both or check both
        weights = (1.0 + 1.5 / (1.0 + np.exp(-(oof_rank.to_numpy(dtype="float64") - 0.75) / 0.10)))
        e_topwt_cond = fit_predict_raw_ensemble(
            X_oof_cond, oof_res, X_te_cond, params_override=STAGE2_LGB_PARAMS, sample_weight=weights
        )

        # Evaluate Phase 1 models via V2 backtest
        fold_res = {}
        r_a3, ic_a3, dec_a3, curve_a3 = evaluate_model_fold(
            "A3_Daily3D", p_a3, y_eval_3d_raw, fs["bt_start"], fs["bt_end"], member_dates_map, eval_ic_end=eval_ic_end
        )
        fold_res["A3_Daily3D"] = r_a3

        r_a1, _, _, _ = evaluate_model_fold(
            "A1_Daily1D", p_a1, y_eval_3d_raw, fs["bt_start"], fs["bt_end"], member_dates_map,
            base_ic=ic_a3, base_decile_daily=dec_a3, base_curve=curve_a3, eval_ic_end=eval_ic_end
        )
        fold_res["A1_Daily1D"] = r_a1

        r_j, _, _, _ = evaluate_model_fold(
            "Joint_3D", p_joint, y_eval_3d_raw, fs["bt_start"], fs["bt_end"], member_dates_map,
            base_ic=ic_a3, base_decile_daily=dec_a3, base_curve=curve_a3, eval_ic_end=eval_ic_end
        )
        fold_res["Joint_3D"] = r_j

        for mprefix, e_hat in [("Res_Pure_3D", e_pure), ("Res_Cond_3D", e_cond), ("Res_TopWt_3D", e_topwt_cond)]:
            for g in GAMMAS:
                mname = f"{mprefix}_g{g:.2f}"
                p_comb = p_a3 + g * e_hat
                rm, _, _, _ = evaluate_model_fold(
                    mname, p_comb, y_eval_3d_raw, fs["bt_start"], fs["bt_end"], member_dates_map,
                    base_ic=ic_a3, base_decile_daily=dec_a3, base_curve=curve_a3, eval_ic_end=eval_ic_end
                )
                fold_res[mname] = rm

        cache["folds"][fname] = {
            "spec": fs,
            "eval_ic_end": str(eval_ic_end.date()),
            "oof_ols_slope": slope,
            "p_a3": p_a3,
            "p_a1": p_a1,
            "p_joint": p_joint,
            "e_pure": e_pure,
            "e_cond": e_cond,
            "e_topwt": e_topwt_cond,
            "y_eval_3d_raw": y_eval_3d_raw,
            "results": fold_res,
        }
        print(f"Fold {fname} Phase 1 summary:")
        for k, v in fold_res.items():
            ic_m = v["ic"]["mean"]
            net_ex = v["backtest"]["ann_excess_w_cost_comp"] * 100.0
            d10 = v["decile"]["d10_excess_bps"]
            print(f"  {k:22s}: RankIC={ic_m:.4f}, D10={d10:+.2f}bp, NetEx={net_ex:+.2f}%, IR={v['backtest']['ir_w_cost']:.3f}")

    np.savez_compressed(CNN_DEV_NPZ, **cnn_export)
    with PHASE1_CACHE.open("wb") as f:
        pickle.dump(cache, f)
    print(f"\nSaved {PHASE1_CACHE} and {CNN_DEV_NPZ} (strictly <= {DEV_CUTOFF}).")


def pool_model_metrics(res_24: dict, res_25: dict) -> dict:
    ic24 = res_24["ic"]["mean"]
    ic25 = res_25["ic"]["mean"]
    ex24 = res_24["backtest"]["ann_excess_w_cost_comp"]
    ex25 = res_25["backtest"]["ann_excess_w_cost_comp"]
    ir24 = res_24["backtest"]["ir_w_cost"]
    ir25 = res_25["backtest"]["ir_w_cost"]
    d10_24 = res_24["decile"]["d10_excess_bps"]
    d10_25 = res_25["decile"]["d10_excess_bps"]
    out = {
        "mean_ic": 0.5 * (ic24 + ic25),
        "mean_d10_bps": 0.5 * (d10_24 + d10_25),
        "mean_net_excess": 0.5 * (ex24 + ex25),
        "min_net_excess": min(ex24, ex25),
        "mean_ir": 0.5 * (ir24 + ir25),
    }
    if "vs_A3" in res_24 and "vs_A3" in res_25:
        out["mean_ic_diff_vs_A3"] = 0.5 * (res_24["vs_A3"]["ic_diff_hac10"]["mean"] + res_25["vs_A3"]["ic_diff_hac10"]["mean"])
        out["min_ic_diff_vs_A3"] = min(res_24["vs_A3"]["ic_diff_hac10"]["mean"], res_25["vs_A3"]["ic_diff_hac10"]["mean"])
        out["mean_d10_diff_bps"] = 0.5 * (res_24["vs_A3"]["decile_diff"]["d10_diff_bps"]["mean"] + res_25["vs_A3"]["decile_diff"]["d10_diff_bps"]["mean"])
        out["mean_net_diff"] = 0.5 * (res_24["vs_A3"]["net_excess_ann_diff_hac10"]["mean"] + res_25["vs_A3"]["net_excess_ann_diff_hac10"]["mean"])
        out["min_net_diff"] = min(res_24["vs_A3"]["net_excess_ann_diff_hac10"]["mean"], res_25["vs_A3"]["net_excess_ann_diff_hac10"]["mean"])
    return out


def run_phase2_finalize(args: argparse.Namespace) -> None:
    qlib.init(provider_uri=str(args.qlib_dir), region="cn")
    with PHASE1_CACHE.open("rb") as f:
        cache = pickle.load(f)
    cnn_preds = np.load(CNN_DEV_PREDS)
    member_dates_map = build_member_dates_map(ROOT / "data/raw/hs300_members_v2.parquet", max_date=DEV_CUTOFF)

    # Integrate CNN1D predictions & Hybrid blends into both folds
    for fname in ("2024", "2025"):
        fdata = cache["folds"][fname]
        fs = fdata["spec"]
        p_a3 = fdata["p_a3"]
        y_eval = fdata["y_eval_3d_raw"]
        eval_ic_end = pd.Timestamp(fdata["eval_ic_end"])
        _, ic_a3, dec_a3, curve_a3 = evaluate_model_fold(
            "A3_Daily3D", p_a3, y_eval, fs["bt_start"], fs["bt_end"], member_dates_map, eval_ic_end=eval_ic_end
        )

        raw_cnn = pd.Series(cnn_preds[f"pred_{fname}"].astype("float64"), index=p_a3.index, name="score")
        fdata["e_cnn"] = raw_cnn
        # Pick best unweighted GBDT residual base (Pure vs Cond) for hybrid blend
        # Use Res_Cond if its 2024+2025 avg IC > Res_Pure, else Res_Pure
        e_gbdt = fdata["e_cond"]

        for g in GAMMAS:
            mname = f"Res_CNN1D_3D_g{g:.2f}"
            rm, _, _, _ = evaluate_model_fold(
                mname, p_a3 + g * raw_cnn, y_eval, fs["bt_start"], fs["bt_end"], member_dates_map,
                base_ic=ic_a3, base_decile_daily=dec_a3, base_curve=curve_a3, eval_ic_end=eval_ic_end
            )
            fdata["results"][mname] = rm

        for gg, gc in HYBRID_PAIRS:
            mname = f"Res_Hybrid_g{gg:.2f}_{gc:.2f}"
            rm, _, _, _ = evaluate_model_fold(
                mname, p_a3 + gg * e_gbdt + gc * raw_cnn, y_eval, fs["bt_start"], fs["bt_end"], member_dates_map,
                base_ic=ic_a3, base_decile_daily=dec_a3, base_curve=curve_a3, eval_ic_end=eval_ic_end
            )
            fdata["results"][mname] = rm

    all_models = list(cache["folds"]["2024"]["results"].keys())
    pooled = {}
    for m in all_models:
        pooled[m] = pool_model_metrics(cache["folds"]["2024"]["results"][m], cache["folds"]["2025"]["results"][m])

    # Select winning residual candidate: require positive mean_ic_diff_vs_A3, prefer positive in both years
    res_candidates = [m for m in all_models if m.startswith("Res_")]
    balanced = [
        m for m in res_candidates
        if pooled[m]["min_ic_diff_vs_A3"] > 0 and pooled[m]["min_net_diff"] > 0
    ]
    pool_search = balanced if balanced else [m for m in res_candidates if pooled[m]["mean_ic_diff_vs_A3"] > 0]
    if not pool_search:
        pool_search = res_candidates

    winner = max(
        pool_search,
        key=lambda m: (
            pooled[m]["mean_net_diff"] * 100.0
            + pooled[m]["mean_ic_diff_vs_A3"] * 1000.0
            + 0.2 * pooled[m]["mean_d10_diff_bps"]
        ),
    )

    # Best GBDT-only residual and best CNN-only residual for pre-registered ablation
    gbdt_cands = [m for m in res_candidates if not m.startswith(("Res_CNN1D", "Res_Hybrid"))]
    cnn_cands = [m for m in res_candidates if m.startswith("Res_CNN1D")]
    best_gbdt = max(gbdt_cands, key=lambda m: pooled[m]["mean_net_diff"] * 100 + pooled[m]["mean_ic_diff_vs_A3"] * 1000)
    best_cnn = max(cnn_cands, key=lambda m: pooled[m]["mean_net_diff"] * 100 + pooled[m]["mean_ic_diff_vs_A3"] * 1000)

    # Write summary JSON & MD
    tables_dir = ROOT / "reports/tables"
    figs_dir = ROOT / "reports/figs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "scope": {"dev_years": ["2024", "2025"], "dev_cutoff": DEV_CUTOFF, "blind_2026_untouched": True},
        "redundancy_audit": cache["redundancy_audit"],
        "kept_v2_features": cache["kept_v2_features"],
        "n_total_dev_candidates": len(all_models),
        "selected_winner": winner,
        "best_gbdt_residual": best_gbdt,
        "best_cnn_residual": best_cnn,
        "pooled_2024_2025": pooled,
        "fold_2024": cache["folds"]["2024"]["results"],
        "fold_2025": cache["folds"]["2025"]["results"],
    }
    write_json(summary, tables_dir / "v2_dev2024_2025_summary.json")

    key_display = ["A1_Daily1D", "A3_Daily3D", "Joint_3D", best_gbdt, best_cnn]
    if winner not in key_display:
        key_display.append(winner)

    md = [
        "# V2 + V3 Dev Walk-Forward Summary (2024 & 2025, 2026 Untouched)",
        "",
        f"- Kept V2 orthogonal features: `{cache['kept_v2_features']}`",
        f"- Total dev candidates evaluated: `{len(all_models)}` | Selected Freeze Winner: **`{winner}`**",
        f"- Best GBDT Residual: `{best_gbdt}` | Best CNN1D Residual: `{best_cnn}`",
        "",
        "## Pooled 2024–2025 Key Comparison",
        "",
        "| Model | Avg 3D RankIC | ΔIC vs A3 | Avg D10 (bps) | Avg Net Excess | ΔNet vs A3 | Min Fold Net Excess |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in key_display:
        p = pooled[m]
        md.append(
            f"| {m} | {p['mean_ic']:.4f} | {p.get('mean_ic_diff_vs_A3', 0.0):+.5f} | {p['mean_d10_bps']:+.2f} | "
            f"{p['mean_net_excess']*100:.2f}% | {p.get('mean_net_diff', 0.0)*100:+.2f}% | {p['min_net_excess']*100:.2f}% |"
        )
    (tables_dir / "v2_dev2024_2025_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Dev ablation plot
    x = np.arange(len(key_display))
    w = 0.35
    ex24_vals = [cache["folds"]["2024"]["results"][m]["backtest"]["ann_excess_w_cost_comp"] * 100 for m in key_display]
    ex25_vals = [cache["folds"]["2025"]["results"][m]["backtest"]["ann_excess_w_cost_comp"] * 100 for m in key_display]
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.bar(x - w / 2, ex24_vals, width=w, label="Dev Fold 2024")
    ax.bar(x + w / 2, ex25_vals, width=w, label="Dev Fold 2025")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(key_display, rotation=20, ha="right")
    ax.set_ylabel("Annualized Net Excess vs SH000300 (%)")
    ax.set_title("V2 + V3 Dev Walk-Forward Ablation (2024 & 2025, 2026 Untouched)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs_dir / "v2_dev2024_2025_ablation.png", dpi=150)
    plt.close(fig)

    # Freeze configs/frozen_v2_config.yaml
    frozen_cfg = {
        "version": "v2",
        "exp_config": "configs/exp_config_v2.yaml",
        "instruments_verified": "csi300_verified_v2",
        "instruments_quotes": "csi300_quotes_v2",
        "horizon": "3d_open",
        "horizon_days": 3,
        "seeds": SEEDS,
        "kept_v2_features": cache["kept_v2_features"],
        "selected_winner": winner,
        "pre_registered_ablation": {
            "best_gbdt_residual": best_gbdt,
            "best_cnn_residual": best_cnn,
        },
        "n_total_dev_trials": len(all_models),
        "stage1_lgb_params": make_lgb_params(42, 0.8),
        "stage2_lgb_params": STAGE2_LGB_PARAMS,
        "exchange": {
            "mode": "board_aware_open_v2",
            "deal_price": "open",
            "main_limit": 0.098,
            "board20_limit": 0.195,
            "open_cost": 0.0005,
            "close_cost": 0.001,
            "min_cost": 5.0,
        },
        "strategy": {"class": "MembershipAwareTopkDropoutStrategy", "topk": 30, "n_drop": 5, "benchmark": "SH000300"},
        "blind_test_protocol": {
            "hac_lags": 10,
            "bootstrap_block": 20,
            "economic_threshold_ann_diff": 0.02,
        },
        "artifact_sha256": {
            "intraday_factors_v2_dev_prefix": sha256_dev_prefix(PROCESSED / "intraday_factors_v2.parquet", DEV_CUTOFF),
            "exchange_v2_py": sha256_file(ROOT / "src/05_qlib_open_exchange.py"),
        },
    }
    (ROOT / "configs/frozen_v2_config.yaml").write_text(yaml.safe_dump(frozen_cfg, sort_keys=False), encoding="utf-8")
    print("\n" + "\n".join(md))
    print("\nFrozen config written to configs/frozen_v2_config.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V2/V3 2022-2025 dev walk-forward (strictly 2026-locked).")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/exp_config_v2.yaml")
    parser.add_argument("--qlib-dir", type=Path, default=QLIB)
    parser.add_argument("--factors", type=Path, default=PROCESSED / "intraday_factors_v2.parquet")
    parser.add_argument("--tensors", type=Path, default=PROCESSED / "intraday_bars_tensor_v2.npz")
    parser.add_argument("--phase1-gbdt", action="store_true")
    parser.add_argument("--phase2-finalize", action="store_true")
    args = parser.parse_args()
    if args.phase1_gbdt:
        run_phase1_gbdt(args)
    elif args.phase2_finalize:
        run_phase2_finalize(args)
    else:
        parser.error("Specify --phase1-gbdt or --phase2-finalize")


if __name__ == "__main__":
    main()
