from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import ROOT, write_json
from importlib import import_module

f_v2 = import_module("04_build_factors_v2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _intraday_factors_cpp as cpp_mod  # noqa: E402


def naive_python_state_loop(op: np.ndarray, cl: np.ndarray, amt: np.ndarray, offsets: np.ndarray, max_days: int) -> np.ndarray:
    """Naive chronological Python loop over a subset of stock-days (for baseline comparison)."""
    n_out = min(len(op), max_days)
    out = np.full((n_out, 7), np.nan, dtype="float64")
    for s_idx in range(len(offsets) - 1):
        lo, hi = int(offsets[s_idx]), int(offsets[s_idx + 1])
        if lo >= n_out:
            break
        hi_cap = min(hi, n_out)
        ring: list[float] = []
        ewma = np.nan
        for d in range(lo, hi_cap):
            o_row, c_row, a_row = op[d], cl[d], amt[d]
            r = np.empty(48, dtype="float64")
            r[0] = c_row[0] / o_row[0] - 1.0 if (o_row[0] > 0 and c_row[0] > 0) else np.nan
            for i in range(1, 48):
                r[i] = c_row[i] / c_row[i - 1] - 1.0 if (c_row[i] > 0 and c_row[i - 1] > 0) else np.nan
            t_ret = c_row[47] / c_row[41] - 1.0 if (c_row[47] > 0 and c_row[41] > 0) else np.nan
            p_ret = c_row[41] / o_row[0] - 1.0 if (c_row[41] > 0 and o_row[0] > 0) else np.nan
            tot_a = float(np.sum(a_row))
            ratio = float(np.sum(a_row[42:])) / tot_a if (np.isfinite(tot_a) and tot_a > 0) else np.nan
            valid_ring = [x for x in ring[-20:] if np.isfinite(x)]
            abn = float(np.log((ratio + 1e-6) / (np.mean(valid_ring) + 1e-6))) if len(valid_ring) >= 5 and np.isfinite(ratio) else np.nan
            ring.append(ratio)
            dev = t_ret - ewma if (np.isfinite(t_ret) and np.isfinite(ewma)) else np.nan
            if np.isfinite(t_ret):
                ewma = 0.4 * t_ret + 0.6 * ewma if np.isfinite(ewma) else t_ret
            sq = r * r
            vol_r = float(np.sum(sq[42:])) / (float(np.sum(sq)) + 1e-12)
            out[d] = [t_ret, p_ret, ratio, abn, ewma, dev, vol_r]
    return out


def time_fn(fn, repeats: int = 5):
    res = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    return float(np.mean(times)), res


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark C++17 V2 rolling-state kernel.")
    parser.add_argument("--qc-details", type=Path, default=ROOT / "data/processed/qc_stock_days_v2.parquet")
    parser.add_argument("--end", default=None)
    args = parser.parse_args()

    t_io0 = time.perf_counter()
    bars = f_v2.read_bars(end=args.end, detail_path=args.qc_details)
    io_seconds = time.perf_counter() - t_io0

    op, cl, amt, offsets = bars.args()
    n_days = len(op)
    n_stocks = len(offsets) - 1

    t_np, out_np = time_fn(lambda: f_v2.numpy_state(op, cl, amt, offsets))
    t_cpp1, out_cpp1 = time_fn(lambda: cpp_mod.compute_v2_intraday_state_batch(op, cl, amt, offsets, 1))
    t_cpp8, out_cpp8 = time_fn(lambda: cpp_mod.compute_v2_intraday_state_batch(op, cl, amt, offsets, 8))

    n_sub = min(10000, n_days)
    t0 = time.perf_counter()
    naive_python_state_loop(op, cl, amt, offsets, n_sub)
    t_py_sub = time.perf_counter() - t0
    t_py_extrap = t_py_sub * (n_days / n_sub)

    diff_np = f_v2.max_diff(out_cpp8, out_np)
    diff_1t_8t = f_v2.max_diff(out_cpp1, out_cpp8)
    assert diff_np < 1e-12, f"C++ vs NumPy/pandas diff too large: {diff_np}"
    assert diff_1t_8t == 0.0, f"1T vs 8T diff nonzero: {diff_1t_8t}"

    report = {
        "n_stock_session_rows": int(n_days),
        "n_complete_stock_days": int(bars.complete.sum()),
        "n_stocks": int(n_stocks),
        "n_bars_matrix": int(n_days * 48),
        "io_load_seconds": round(io_seconds, 3),
        "kernel_compute_seconds": {
            "python_loop_10k_subset": round(t_py_sub, 4),
            "python_loop_extrapolated_full": round(t_py_extrap, 3),
            "numpy_pandas_rolling": round(t_np, 4),
            "cpp17_1thread": round(t_cpp1, 4),
            "cpp17_8threads": round(t_cpp8, 4),
        },
        "end_to_end_seconds": {
            "io_plus_numpy_pandas": round(io_seconds + t_np, 3),
            "io_plus_cpp17_8threads": round(io_seconds + t_cpp8, 3),
        },
        "kernel_speedup": {
            "cpp1t_vs_python_loop": round(t_py_extrap / t_cpp1, 1),
            "cpp8t_vs_python_loop": round(t_py_extrap / t_cpp8, 1),
            "cpp1t_vs_numpy_pandas": round(t_np / t_cpp1, 1),
            "cpp8t_vs_numpy_pandas": round(t_np / t_cpp8, 1),
        },
        "max_abs_diff_vs_numpy_pandas": diff_np,
        "max_abs_diff_1t_vs_8t": diff_1t_8t,
        "parity_pass_lt_1e12": True,
    }
    write_json(report, ROOT / "reports" / "tables" / "v2_cpp_benchmark.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
