"""Close-of-day CSI 300 features. The kernel's rows are exchange sessions, including gaps."""
import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from common import BAR_ENDS, MINUTES, PROCESSED, ROOT, write_json, write_parquet
from v2_data_gate import DETAIL, check_qc, minute_read_lease

sys.path.insert(0, str(Path(__file__).parent / "cpp_accel"))
from _intraday_factors_cpp import compute_v2_intraday_state_batch as cpp_state

RAW_COLS = ["tail_ret_30m", "pre_tail_ret", "tail_amt_ratio_30m", "tail_amt_abn_20d",
            "tail_ret_ewma_5d", "tail_ret_dev_5d", "tail_vol_ratio"]
FEATURES = ["tail_ret_orth", "tail_amt_abn_20d", "tail_shock_x_abn_vol",
            "tail_ret_ewma_5d", "tail_ret_dev_5d", "tail_vol_ratio"]
FACTORS = PROCESSED / "intraday_factors_v2.parquet"
TENSORS = PROCESSED / "intraday_bars_tensor_v2.npz"
CUTOFF = "2025-12-31"


@dataclass
class Bars:
    dates: np.ndarray
    instruments: np.ndarray
    complete: np.ndarray
    opens: np.ndarray
    closes: np.ndarray
    amounts: np.ndarray
    offsets: np.ndarray

    def args(self):
        return self.opens, self.closes, self.amounts, self.offsets


def read_bars(end=None, detail_path=DETAIL):
    filters = [("date", "<=", end)] if end else None
    qc = pd.read_parquet(detail_path, columns=["date", "instrument", "status"], filters=filters)
    sessions = np.sort(qc.date.unique().astype("U10"))
    groups = []
    for code, group in qc.groupby("instrument", sort=True):
        dates = sessions[(sessions >= group.date.min()) & (sessions <= group.date.max())]
        valid = group.loc[group.status.eq("complete"), "date"].to_numpy(dtype="U10")
        groups.append((code, dates, valid))
    offsets = np.r_[0, np.cumsum([len(dates) for _, dates, _ in groups])].astype(np.int64)
    n = offsets[-1]
    opens, closes, amounts = (np.full((n, 48), np.nan) for _ in range(3))
    dates_all = np.empty(n, dtype="U10")
    codes = np.empty(n, dtype="U8")
    complete = np.zeros(n, dtype=bool)
    slots = sorted(BAR_ENDS)
    for (code, dates, valid), lo, hi in zip(groups, offsets[:-1], offsets[1:]):
        dates_all[lo:hi], codes[lo:hi] = dates, code
        if not len(valid):
            continue
        frame = pd.read_parquet(MINUTES / f"{code}.parquet",
                                columns=["date", "time", "open", "close", "amount"], filters=filters)
        frame = frame.loc[frame.date.isin(valid)].sort_values(["date", "time"])
        times = frame.time.str.slice(8).to_numpy().reshape(-1, 48)
        days = frame.date.to_numpy().reshape(-1, 48)
        if (not (times == slots).all() or not (days == days[:, :1]).all()
                or not np.array_equal(days[:, 0], np.sort(valid))):
            raise ValueError(f"QC/bar key mismatch for {code}")
        idx = lo + dates.searchsorted(days[:, 0])
        complete[idx] = True
        for matrix, col in zip((opens, closes, amounts), ("open", "close", "amount")):
            matrix[idx] = frame[col].to_numpy().reshape(-1, 48)
    return Bars(dates_all, codes, complete, opens, closes, amounts, offsets)


def bar_returns(op, cl):
    r = np.empty_like(cl)
    with np.errstate(invalid="ignore", divide="ignore"):
        r[:, 0] = cl[:, 0] / op[:, 0] - 1
        r[:, 1:] = cl[:, 1:] / cl[:, :-1] - 1
    return r


def numpy_state(op, cl, amt, offsets):
    result = np.full((len(op), 7), np.nan)
    for start, stop in zip(offsets[:-1], offsets[1:]):
        if start == stop:
            continue
        rows = slice(start, stop)
        close, amounts, out = cl[rows], amt[rows], result[rows]
        out[:, 0] = close[:, 47] / close[:, 41] - 1
        out[:, 1] = close[:, 41] / op[rows, 0] - 1
        total = amounts.sum(axis=1)
        out[:, 2] = np.divide(amounts[:, 42:].sum(axis=1), total,
                              out=np.full(len(total), np.nan), where=total > 0)
        prior = pd.Series(out[:, 2]).shift().rolling(20, min_periods=5).mean()
        out[:, 3] = np.log((out[:, 2] + 1e-6) / (prior + 1e-6))
        ewma = pd.Series(out[:, 0]).ewm(alpha=.4, adjust=False, ignore_na=True).mean()
        out[:, 4] = ewma
        out[:, 5] = out[:, 0] - ewma.shift()
        sq = bar_returns(op[rows], close) ** 2
        out[:, 6] = sq[:, 42:].sum(axis=1) / (sq.sum(axis=1) + 1e-12)
    return result


def max_diff(left, right):
    if left.shape != right.shape or not np.array_equal(np.isnan(left), np.isnan(right)):
        raise AssertionError("shape or missing-value masks differ")
    if np.isinf(left).any() or np.isinf(right).any():
        raise AssertionError("infinite feature")
    return float(np.max(np.abs(left-right), where=np.isfinite(left), initial=0))


def cross_section(bars, state):
    idx = np.flatnonzero(bars.complete)
    # A stable instrument order also fixes floating-point summation order for prefix tests.
    order = np.lexsort((bars.instruments[idx], bars.dates[idx]))
    idx = idx[order]
    frame = pd.DataFrame(state[idx], columns=RAW_COLS)
    frame.insert(0, "instrument", bars.instruments[idx])
    frame.insert(0, "date", bars.dates[idx])
    residual = np.full(len(idx), np.nan)
    tensor = np.full((len(idx), 3, 48), np.nan, dtype=np.float32)
    for pos in frame.groupby("date", sort=False).indices.values():
        rows = idx[pos]
        x, y = state[rows, 1], state[rows, 0]
        keep = np.isfinite(x) & np.isfinite(y)
        if keep.sum() >= 30:
            xy = np.column_stack((x[keep], y[keep]))
            med = np.median(xy, axis=0)
            band = 5 * 1.4826 * np.median(abs(xy-med), axis=0)
            xw, yw = np.clip(xy, med-band, med+band).T
            design = np.column_stack((np.ones(len(yw)), xw))
            beta = np.linalg.lstsq(design, yw, rcond=None)[0]
            residual[pos[keep]] = yw - design @ beta
        op, cl, amt = bars.opens[rows], bars.closes[rows], bars.amounts[rows]
        tensor[pos, 0] = np.clip(bar_returns(op, cl), -.1, .1) / .01
        total = amt.sum(axis=1)
        valid = total > 0
        if valid.any():
            share = amt[valid] / total[valid, None]
            tensor[pos[valid], 1] = share - share.mean(axis=0)
        tensor[pos, 2] = np.clip(cl / cl[:, -1:] - 1, -.2, .2) / .02
    frame["tail_ret_orth"] = residual
    frame["tail_shock_x_abn_vol"] = residual * frame.tail_amt_abn_20d.clip(-3, 3)
    return frame[["date", "instrument", *FEATURES, *RAW_COLS[:3]]], tensor


def save_arrays(path, **values):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez_compressed(tmp, **values)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_features(frame, tensor, factor_path=FACTORS, tensor_path=TENSORS):
    write_parquet(frame, factor_path)
    save_arrays(tensor_path, bars=tensor, dates=frame.date.to_numpy(dtype="U10"),
                instruments=frame.instrument.to_numpy(dtype="U8"))


def compare_prefix(full, past):
    frame, tensor = full
    other, other_tensor = past
    keep = frame.date.le(CUTOFF).to_numpy()
    a = frame.loc[keep].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, other, check_exact=True)
    if not np.array_equal(tensor[keep], other_tensor, equal_nan=True):
        raise AssertionError("tensor uses data after development cutoff")


def self_test():
    rng = np.random.default_rng(42)
    n, stocks = 36, 40
    days = pd.bdate_range("2025-11-24", periods=n).strftime("%Y-%m-%d").to_numpy(dtype="U10")
    shape = (n*stocks, 48)
    op = np.full(shape, 10.)
    cl = 10 * np.cumprod(1+rng.normal(0, .002, shape), axis=1)
    amt = rng.lognormal(5, 1, shape)
    amt[3] = 0
    missing = np.r_[7, np.arange(n+5, n+26)]
    for a in (op, cl, amt):
        a[missing] = np.nan
    bars = Bars(np.tile(days, stocks), np.repeat([f"SH{i:06d}" for i in range(stocks)], n),
                np.isfinite(cl[:, 0]), op, cl, amt, np.arange(stocks+1, dtype=np.int64)*n)
    state = cpp_state(*bars.args(), 8)
    error = max_diff(state, numpy_state(*bars.args()))
    assert error < 1e-12 and max_diff(state, cpp_state(*bars.args(), 1)) == 0
    assert np.isnan(state[n, 5]) and np.isnan(state[:6, 3]).all()
    assert np.isnan(state[n+26, 3]) and state[7, 4] == state[6, 4]
    # Rebuild all security boundaries after cutting the calendar.
    keep = bars.dates <= CUTOFF
    short = Bars(bars.dates[keep], bars.instruments[keep], bars.complete[keep],
                 op[keep], cl[keep], amt[keep], np.arange(stocks+1)*(days <= CUTOFF).sum())
    full = cross_section(bars, state)
    compare_prefix(full, cross_section(short, cpp_state(*short.args(), 1)))
    frame, tensor = full
    for pos in frame.groupby("date").indices.values():
        assert abs(np.nanmean(frame.tail_ret_orth.to_numpy()[pos])) < 1e-12
        assert np.nanmax(abs(np.nanmean(tensor[pos, 1], axis=0))) < 1e-7
    print(f"Synthetic rolling state, gaps, CSR reset, OLS, channels and prefix passed. Max diff {error:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--qc-details", type=Path, default=DETAIL)
    parser.add_argument("--end", default=None)
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.end is None:
        check_qc()
        with minute_read_lease():
            bars = read_bars(end=None, detail_path=args.qc_details)
            state = cpp_state(*bars.args(), 8)
            ref_diff = max_diff(state, numpy_state(*bars.args()))
            thread_diff = max_diff(state, cpp_state(*bars.args(), 1))
            assert ref_diff < 1e-12 and thread_diff == 0
            full = cross_section(bars, state)
            del bars, state
            past = read_bars(end=CUTOFF, detail_path=args.qc_details)
            compare_prefix(full, cross_section(past, cpp_state(*past.args(), 8)))
    else:
        bars = read_bars(end=args.end, detail_path=args.qc_details)
        state = cpp_state(*bars.args(), 8)
        ref_diff = max_diff(state, numpy_state(*bars.args()))
        thread_diff = max_diff(state, cpp_state(*bars.args(), 1))
        assert ref_diff < 1e-12 and thread_diff == 0
        full = cross_section(bars, state)
        del bars, state
    save_features(*full)
    dev = full[0].loc[full[0].date.le(CUTOFF)]
    audit = dict(reference_max_abs_diff=ref_diff, threads_max_abs_diff=thread_diff,
                 dev_prefix_factor_max_abs_diff=0., dev_prefix_tensor_max_abs_diff=0.,
                 dev_complete_stock_days=len(dev), dev_feature_counts=dev[FEATURES].count().to_dict())
    write_json(audit, ROOT / "reports/tables/v2_factor_audit.json")
    print(audit)


if __name__ == "__main__":
    main()
