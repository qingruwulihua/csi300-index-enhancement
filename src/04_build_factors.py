from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    DEFAULT_CONFIG, MEMBERS, MINUTES, PROCESSED,
    load_config, read_minutes, write_parquet,
)

TAIL_SLOTS = frozenset({
    "143500000",
    "144000000",
    "144500000",
    "145000000",
    "145500000",
    "150000000",
})
MVP_FACTOR_COLUMNS = ["tail_ret_30m", "tail_amt_ratio_30m"]
FULL_FACTOR_COLUMNS = [
    "tail_ret_30m",
    "tail_amt_ratio_30m",
    "open_ret_30m",
    "intraday_pv_corr",
    "up_down_vol_asym",
    "close_vwap_dev",
    "smart_amt_ret",
]


def compute_stock_mvp_factors(bars: pd.DataFrame, valid_dates: set[str]) -> pd.DataFrame:
    if bars.empty or not valid_dates:
        return pd.DataFrame(columns=["date", *MVP_FACTOR_COLUMNS])
    sub = bars.loc[bars["date"].isin(valid_dates)].copy()
    if sub.empty:
        return pd.DataFrame(columns=["date", *MVP_FACTOR_COLUMNS])

    sub["slot"] = sub["time"].str[8:]
    sub = sub.drop_duplicates(["date", "slot"])

    anchors = sub.loc[sub["slot"].isin(["143000000", "150000000"])].pivot(
        index="date", columns="slot", values="close"
    )
    c1430 = anchors["143000000"] if "143000000" in anchors else pd.Series(dtype="float64")
    c1500 = anchors["150000000"] if "150000000" in anchors else pd.Series(dtype="float64")

    total_amt = sub.groupby("date")["amount"].sum()
    tail_amt = sub.loc[sub["slot"].isin(TAIL_SLOTS)].groupby("date")["amount"].sum()

    all_dates = sorted(valid_dates)
    out = pd.DataFrame({"date": all_dates})
    p1430 = out["date"].map(c1430).astype("float64")
    p1500 = out["date"].map(c1500).astype("float64")
    tot = out["date"].map(total_amt).astype("float64")
    tail = out["date"].map(tail_amt).astype("float64").fillna(0.0)

    valid_price = p1430.gt(0) & p1500.gt(0) & np.isfinite(p1430) & np.isfinite(p1500)
    out["tail_ret_30m"] = np.where(valid_price, p1500 / p1430 - 1.0, np.nan)

    valid_amt = tot.gt(0) & np.isfinite(tot) & np.isfinite(tail)
    out["tail_amt_ratio_30m"] = np.where(valid_amt, tail / tot, np.nan)
    return out


def compute_stock_full_factors(bars: pd.DataFrame, valid_dates: set[str]) -> pd.DataFrame:
    if bars.empty or not valid_dates:
        return pd.DataFrame(columns=["date", *FULL_FACTOR_COLUMNS])
    sub = bars.loc[bars["date"].isin(valid_dates)].copy()
    if sub.empty:
        return pd.DataFrame(columns=["date", *FULL_FACTOR_COLUMNS])

    sub["slot"] = sub["time"].str[8:]
    sub = sub.drop_duplicates(["date", "slot"]).sort_values(["date", "slot"])

    # Vectorized reshape over complete 48-bar days
    counts = sub.groupby("date").size()
    full_dates = sorted(counts.loc[counts == 48].index.tolist())
    if not full_dates:
        return pd.DataFrame(columns=["date", *FULL_FACTOR_COLUMNS])

    sub = sub.loc[sub["date"].isin(full_dates)].sort_values(["date", "slot"])
    n_days = len(full_dates)
    opens = sub["open"].to_numpy(dtype="float64").reshape(n_days, 48)
    closes = sub["close"].to_numpy(dtype="float64").reshape(n_days, 48)
    vols = sub["volume"].to_numpy(dtype="float64").reshape(n_days, 48)
    amts = sub["amount"].to_numpy(dtype="float64").reshape(n_days, 48)

    # Slot indices: 0=09:35, 5=10:00, 35=14:30, 36..41=14:35..15:00? Wait:
    # Morning: 0..23 (09:35..11:30), Afternoon: 24..47 (13:05..15:00)
    # 14:30 is index 41 (13:05 + 17*5m = 14:30 -> 24 + 17 = 41), 14:35..15:00 are indices 42..47!
    # Verify slots explicitly from first day rather than hardcoding positions:
    first_slots = sub["slot"].iloc[:48].tolist()
    idx_0935 = first_slots.index("093500000")
    idx_1000 = first_slots.index("100000000")
    idx_1430 = first_slots.index("143000000")
    idx_1500 = first_slots.index("150000000")
    tail_idx = [i for i, s in enumerate(first_slots) if s in TAIL_SLOTS]

    # 1. tail_ret_30m (exact parity with MVP)
    p1430 = closes[:, idx_1430]
    p1500 = closes[:, idx_1500]
    valid_tail_p = (p1430 > 0) & (p1500 > 0) & np.isfinite(p1430) & np.isfinite(p1500)
    tail_ret_30m = np.where(valid_tail_p, p1500 / p1430 - 1.0, np.nan)

    # 2. tail_amt_ratio_30m (exact parity with MVP)
    tot_amt = amts.sum(axis=1)
    tail_amt = amts[:, tail_idx].sum(axis=1)
    valid_amt = (tot_amt > 0) & np.isfinite(tot_amt) & np.isfinite(tail_amt)
    tail_amt_ratio_30m = np.where(valid_amt, tail_amt / tot_amt, np.nan)

    # 3. open_ret_30m: close(10:00) / open(09:35) - 1
    o0935 = opens[:, idx_0935]
    c1000 = closes[:, idx_1000]
    valid_open_p = (o0935 > 0) & (c1000 > 0) & np.isfinite(o0935) & np.isfinite(c1000)
    open_ret_30m = np.where(valid_open_p, c1000 / o0935 - 1.0, np.nan)

    # 4. intraday_pv_corr: Pearson corr(close, volume) across 48 bars
    c_dev = closes - closes.mean(axis=1, keepdims=True)
    v_dev = vols - vols.mean(axis=1, keepdims=True)
    denom = np.sqrt((c_dev ** 2).sum(axis=1) * (v_dev ** 2).sum(axis=1))
    intraday_pv_corr = np.where(denom > 1e-12, (c_dev * v_dev).sum(axis=1) / denom, 0.0)

    # 5. up_down_vol_asym: (sum(r_+^2) - sum(r_-^2)) / (sum(r^2) + 1e-12)
    rets = np.empty_like(closes)
    rets[:, 0] = closes[:, 0] / opens[:, 0] - 1.0
    rets[:, 1:] = closes[:, 1:] / closes[:, :-1] - 1.0
    r2 = rets ** 2
    up_r2 = np.where(rets > 0, r2, 0.0).sum(axis=1)
    dn_r2 = np.where(rets < 0, r2, 0.0).sum(axis=1)
    tot_r2 = r2.sum(axis=1)
    up_down_vol_asym = (up_r2 - dn_r2) / (tot_r2 + 1e-12)

    # 6. close_vwap_dev: close(15:00) / (sum(amount) / sum(volume)) - 1
    tot_vol = vols.sum(axis=1)
    vwap = np.where(tot_vol > 0, tot_amt / tot_vol, np.nan)
    valid_vwap = np.isfinite(vwap) & (vwap > 0) & (p1500 > 0)
    close_vwap_dev = np.where(valid_vwap, p1500 / vwap - 1.0, np.nan)

    # 7. smart_amt_ret: compounded return of top-10 highest-amount bars
    top_k_idx = np.argpartition(amts, -10, axis=1)[:, -10:]
    top_rets = np.take_along_axis(rets, top_k_idx, axis=1)
    smart_amt_ret = np.prod(1.0 + top_rets, axis=1) - 1.0

    return pd.DataFrame({
        "date": full_dates,
        "tail_ret_30m": tail_ret_30m,
        "tail_amt_ratio_30m": tail_amt_ratio_30m,
        "open_ret_30m": open_ret_30m,
        "intraday_pv_corr": intraday_pv_corr,
        "up_down_vol_asym": up_down_vol_asym,
        "close_vwap_dev": close_vwap_dev,
        "smart_amt_ret": smart_amt_ret,
    })


def build_factors(
    members_path: Path,
    qc_details_path: Path,
    minute_dir: Path,
    mode: str,
) -> pd.DataFrame:
    cols = MVP_FACTOR_COLUMNS if mode == "mvp" else FULL_FACTOR_COLUMNS
    fn = compute_stock_mvp_factors if mode == "mvp" else compute_stock_full_factors

    members = pd.read_parquet(members_path, columns=["date", "instrument"])
    members["date"] = members["date"].astype(str)
    members["instrument"] = members["instrument"].astype(str)

    qc = pd.read_parquet(qc_details_path, columns=["date", "instrument", "status"])
    qc["date"] = qc["date"].astype(str)
    qc["instrument"] = qc["instrument"].astype(str)
    complete_qc = qc.loc[qc["status"] == "complete"]
    complete_by_inst = {
        inst: set(grp["date"].tolist())
        for inst, grp in complete_qc.groupby("instrument", sort=False)
    }

    parts: list[pd.DataFrame] = []
    for inst in sorted(members["instrument"].unique()):
        valid_dates = complete_by_inst.get(inst, set())
        if not valid_dates:
            continue
        bars, _ = read_minutes(minute_dir / f"{inst}.parquet")
        fac = fn(bars, valid_dates)
        if not fac.empty:
            fac["instrument"] = inst
            parts.append(fac)

    factor_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["date", "instrument", *cols]
    )
    merged = members.merge(factor_df, on=["date", "instrument"], how="left")
    merged = merged.sort_values(["date", "instrument"]).reset_index(drop=True)

    for col in cols:
        vals = merged[col].to_numpy(dtype="float64")
        if np.isinf(vals).any():
            raise ValueError(f"infinite values detected in {col}")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 5-minute intraday factors.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--members", type=Path, default=MEMBERS)
    parser.add_argument("--qc-details", type=Path, default=PROCESSED / "qc_stock_days.parquet")
    parser.add_argument("--minute-dir", type=Path, default=MINUTES)
    parser.add_argument("--mode", choices=["mvp", "full"], default="mvp")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    out_path = args.output or (PROCESSED / ("intraday_factors_mvp.parquet" if args.mode == "mvp" else "intraday_factors_full.parquet"))
    cols = MVP_FACTOR_COLUMNS if args.mode == "mvp" else FULL_FACTOR_COLUMNS
    config = load_config(args.config)
    val_end = str(config["periods"]["validation"][1])

    df = build_factors(args.members, args.qc_details, args.minute_dir, mode=args.mode)

    if args.mode == "full":
        mvp_path = PROCESSED / "intraday_factors_mvp.parquet"
        if mvp_path.exists():
            mvp = pd.read_parquet(mvp_path)
            for c in MVP_FACTOR_COLUMNS:
                diff = (df[c] - mvp[c]).abs().max(skipna=True)
                assert diff < 1e-12, f"parity check failed for {c}: max abs diff {diff}"
            print("Parity check vs intraday_factors_mvp.parquet: PASS (< 1e-12)")

    write_parquet(df, out_path)

    # Strictly inspect and print summary statistics ONLY up to validation end (<= 2024-12-31)
    pre_test = df.loc[df["date"] <= val_end]
    if args.mode == "full":
        vwap_med_abs = float(pre_test["close_vwap_dev"].abs().median())
        assert vwap_med_abs < 0.05, f"close_vwap_dev sanity check failed: {vwap_med_abs}"

    summary = {}
    for col in cols:
        s = pre_test[col].dropna()
        summary[col] = {
            "rows_le_val_end": int(len(pre_test)),
            "valid_count": int(len(s)),
            "nan_rate": round(float(1.0 - len(s) / len(pre_test)), 6),
            "mean": round(float(s.mean()), 6),
            "std": round(float(s.std()), 6),
            "p01": round(float(s.quantile(0.01)), 6),
            "p50": round(float(s.quantile(0.50)), 6),
            "p99": round(float(s.quantile(0.99)), 6),
        }
    print(f"Saved {out_path.resolve()} ({len(df):,} total stock-days).")
    print(f"Summary (date <= {val_end} only):")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
