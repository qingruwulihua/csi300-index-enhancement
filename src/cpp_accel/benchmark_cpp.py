from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import MEMBERS, MINUTES, PROCESSED, ROOT, read_minutes, write_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _intraday_factors_cpp as cpp_mod  # noqa: E402

FULL_FACTOR_COLUMNS = [
    "tail_ret_30m",
    "tail_amt_ratio_30m",
    "open_ret_30m",
    "intraday_pv_corr",
    "up_down_vol_asym",
    "close_vwap_dev",
    "smart_amt_ret",
]
TAIL_SLOTS = frozenset({
    "143500000", "144000000", "144500000", "145000000", "145500000", "150000000",
})


def load_all_complete_arrays(members_path: Path, qc_path: Path, minute_dir: Path):
    members = pd.read_parquet(members_path, columns=["date", "instrument"])
    qc = pd.read_parquet(qc_path, columns=["date", "instrument", "status"])
    complete = qc.loc[qc["status"] == "complete"]
    by_inst = {inst: set(g["date"].astype(str).tolist()) for inst, g in complete.groupby("instrument", sort=False)}

    op_list, cl_list, vo_list, am_list = [], [], [], []
    keys = []
    first_slots = None
    for inst in sorted(members["instrument"].astype(str).unique()):
        vdates = by_inst.get(inst)
        if not vdates:
            continue
        bars, _ = read_minutes(minute_dir / f"{inst}.parquet")
        sub = bars.loc[bars["date"].isin(vdates)].copy()
        sub["slot"] = sub["time"].str[8:]
        sub = sub.drop_duplicates(["date", "slot"]).sort_values(["date", "slot"])
        counts = sub.groupby("date").size()
        full_dates = sorted(counts.loc[counts == 48].index.tolist())
        sub = sub.loc[sub["date"].isin(full_dates)].sort_values(["date", "slot"])
        if first_slots is None:
            first_slots = sub["slot"].iloc[:48].tolist()
        n = len(full_dates)
        op_list.append(sub["open"].to_numpy(dtype="float64").reshape(n, 48))
        cl_list.append(sub["close"].to_numpy(dtype="float64").reshape(n, 48))
        vo_list.append(sub["volume"].to_numpy(dtype="float64").reshape(n, 48))
        am_list.append(sub["amount"].to_numpy(dtype="float64").reshape(n, 48))
        keys.extend((d, inst) for d in full_dates)

    opens = np.ascontiguousarray(np.vstack(op_list), dtype="float64")
    closes = np.ascontiguousarray(np.vstack(cl_list), dtype="float64")
    vols = np.ascontiguousarray(np.vstack(vo_list), dtype="float64")
    amts = np.ascontiguousarray(np.vstack(am_list), dtype="float64")
    return opens, closes, vols, amts, keys, first_slots


def numpy_batch_kernel(opens, closes, vols, amts, idx_0935, idx_1000, idx_1430, idx_1500, tail_idx):
    p1430, p1500 = closes[:, idx_1430], closes[:, idx_1500]
    tail_ret_30m = np.where((p1430 > 0) & (p1500 > 0), p1500 / p1430 - 1.0, np.nan)
    tot_amt = amts.sum(axis=1)
    tail_amt = amts[:, tail_idx].sum(axis=1)
    tail_amt_ratio_30m = np.where(tot_amt > 0, tail_amt / tot_amt, np.nan)
    o0935, c1000 = opens[:, idx_0935], closes[:, idx_1000]
    open_ret_30m = np.where((o0935 > 0) & (c1000 > 0), c1000 / o0935 - 1.0, np.nan)
    c_dev = closes - closes.mean(axis=1, keepdims=True)
    v_dev = vols - vols.mean(axis=1, keepdims=True)
    denom = np.sqrt((c_dev ** 2).sum(axis=1) * (v_dev ** 2).sum(axis=1))
    intraday_pv_corr = np.where(denom > 1e-12, (c_dev * v_dev).sum(axis=1) / denom, 0.0)
    rets = np.empty_like(closes)
    rets[:, 0] = closes[:, 0] / opens[:, 0] - 1.0
    rets[:, 1:] = closes[:, 1:] / closes[:, :-1] - 1.0
    r2 = rets ** 2
    up_r2 = np.where(rets > 0, r2, 0.0).sum(axis=1)
    dn_r2 = np.where(rets < 0, r2, 0.0).sum(axis=1)
    up_down_vol_asym = (up_r2 - dn_r2) / (r2.sum(axis=1) + 1e-12)
    tot_vol = vols.sum(axis=1)
    vwap = np.where(tot_vol > 0, tot_amt / tot_vol, np.nan)
    close_vwap_dev = np.where(np.isfinite(vwap) & (vwap > 0) & (p1500 > 0), p1500 / vwap - 1.0, np.nan)
    top_k_idx = np.argpartition(amts, -10, axis=1)[:, -10:]
    smart_amt_ret = np.prod(1.0 + np.take_along_axis(rets, top_k_idx, axis=1), axis=1) - 1.0
    return np.column_stack([
        tail_ret_30m, tail_amt_ratio_30m, open_ret_30m,
        intraday_pv_corr, up_down_vol_asym, close_vwap_dev, smart_amt_ret,
    ])


def naive_python_day_loop(opens, closes, vols, amts, idx_0935, idx_1000, idx_1430, idx_1500, tail_idx, n_subset: int):
    out = np.empty((n_subset, 7), dtype="float64")
    for d in range(n_subset):
        op, cl, vo, am = opens[d], closes[d], vols[d], amts[d]
        out[d, 0] = cl[idx_1500] / cl[idx_1430] - 1.0
        tot_amt = float(am.sum())
        out[d, 1] = float(am[tail_idx].sum()) / tot_amt
        out[d, 2] = cl[idx_1000] / op[idx_0935] - 1.0
        out[d, 3] = float(np.corrcoef(cl, vo)[0, 1]) if vo.std() > 0 and cl.std() > 0 else 0.0
        r = np.empty(48, dtype="float64")
        r[0] = cl[0] / op[0] - 1.0
        r[1:] = cl[1:] / cl[:-1] - 1.0
        r2 = r * r
        out[d, 4] = float((r2[r > 0].sum() - r2[r < 0].sum()) / (r2.sum() + 1e-12))
        vwap = tot_amt / float(vo.sum())
        out[d, 5] = cl[idx_1500] / vwap - 1.0
        top10 = np.argsort(am)[-10:]
        out[d, 6] = float(np.prod(1.0 + r[top10]) - 1.0)
    return out


def time_fn(fn, repeats: int = 5) -> tuple[float, np.ndarray]:
    res = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    return float(np.mean(times)), res


def main() -> None:
    t_io0 = time.perf_counter()
    opens, closes, vols, amts, keys, slots = load_all_complete_arrays(
        MEMBERS, PROCESSED / "qc_stock_days.parquet", MINUTES
    )
    io_seconds = time.perf_counter() - t_io0

    n_days = len(keys)
    idx_0935 = slots.index("093500000")
    idx_1000 = slots.index("100000000")
    idx_1430 = slots.index("143000000")
    idx_1500 = slots.index("150000000")
    tail_idx = [i for i, s in enumerate(slots) if s in TAIL_SLOTS]
    tail_start_idx, tail_end_idx = min(tail_idx), max(tail_idx)
    assert tail_idx == list(range(tail_start_idx, tail_end_idx + 1))

    # Benchmarks
    t_np, out_np = time_fn(
        lambda: numpy_batch_kernel(opens, closes, vols, amts, idx_0935, idx_1000, idx_1430, idx_1500, tail_idx)
    )
    t_cpp1, out_cpp1 = time_fn(
        lambda: cpp_mod.compute_7factors_batch(
            opens, closes, vols, amts, idx_0935, idx_1000, idx_1430, idx_1500, tail_start_idx, tail_end_idx, 1
        )
    )
    t_cpp8, out_cpp8 = time_fn(
        lambda: cpp_mod.compute_7factors_batch(
            opens, closes, vols, amts, idx_0935, idx_1000, idx_1430, idx_1500, tail_start_idx, tail_end_idx, 8
        )
    )

    n_sub = 10000
    t0 = time.perf_counter()
    naive_python_day_loop(opens, closes, vols, amts, idx_0935, idx_1000, idx_1430, idx_1500, tail_idx, n_sub)
    t_py_sub = time.perf_counter() - t0
    t_py_extrap = t_py_sub * (n_days / n_sub)

    # Parity vs saved parquet
    ref_df = pd.read_parquet(PROCESSED / "intraday_factors_full.parquet")
    key_df = pd.DataFrame(keys, columns=["date", "instrument"])
    aligned_ref = key_df.merge(ref_df, on=["date", "instrument"], how="left")[FULL_FACTOR_COLUMNS].to_numpy(dtype="float64")

    parity_1t = {}
    parity_8t = {}
    non_tie_mask = np.array([len(np.unique(amts[i])) == 48 for i in range(n_days)])
    tie_diff_count = 0
    for j, col in enumerate(FULL_FACTOR_COLUMNS):
        c1_vs_c8 = float(np.nanmax(np.abs(out_cpp1[:, j] - out_cpp8[:, j])))
        assert c1_vs_c8 == 0.0, f"1T vs 8T mismatch for {col}: {c1_vs_c8}"
        if col == "smart_amt_ret":
            diff1 = float(np.nanmax(np.abs(out_cpp1[non_tie_mask, j] - aligned_ref[non_tie_mask, j])))
            diff8 = float(np.nanmax(np.abs(out_cpp8[non_tie_mask, j] - aligned_ref[non_tie_mask, j])))
            tie_diff_count = int((np.abs(out_cpp1[:, j] - aligned_ref[:, j]) >= 1e-12).sum())
        else:
            diff1 = float(np.nanmax(np.abs(out_cpp1[:, j] - aligned_ref[:, j])))
            diff8 = float(np.nanmax(np.abs(out_cpp8[:, j] - aligned_ref[:, j])))
        parity_1t[col] = diff1
        parity_8t[col] = diff8
        assert diff1 < 1e-12, f"1T parity failed for {col}: {diff1}"
        assert diff8 < 1e-12, f"8T parity failed for {col}: {diff8}"

    report = {
        "n_stock_days": int(n_days),
        "n_bars_total": int(n_days * 48),
        "io_load_seconds": round(io_seconds, 3),
        "compute_seconds": {
            "python_loop_10k_subset": round(t_py_sub, 4),
            "python_loop_extrapolated_full": round(t_py_extrap, 3),
            "numpy_vectorized_batch": round(t_np, 4),
            "cpp17_1thread": round(t_cpp1, 4),
            "cpp17_8threads": round(t_cpp8, 4),
        },
        "speedup": {
            "cpp1t_vs_python_loop": round(t_py_extrap / t_cpp1, 1),
            "cpp8t_vs_python_loop": round(t_py_extrap / t_cpp8, 1),
            "cpp1t_vs_numpy_batch": round(t_np / t_cpp1, 1),
            "cpp8t_vs_numpy_batch": round(t_np / t_cpp8, 1),
        },
        "max_abs_diff_vs_parquet_non_tie": {"cpp_1t": parity_1t, "cpp_8t": parity_8t},
        "smart_amt_ret_exact_amount_tie_days": tie_diff_count,
        "parity_pass_lt_1e12": True,
    }
    write_json(report, ROOT / "reports" / "tables" / "m4_cpp_benchmark.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
