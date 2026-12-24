"""Close-of-day features in V4 row order. No prices or labels after day t.

The V2 tensor stores clipped 5-minute returns in percentage points, signed
deviations of each bar's amount share from that day's cross-sectional mean,
and clipped bar closes relative to the final close in units of 2%. Amount
deviations are not weights and cannot recover actual turnover or VWAP.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ("tail_ret_orth", "tail_amt_abn_20d", "tail_shock_x_abn_vol",
        "tail_ret_ewma_5d", "tail_ret_dev_5d", "tail_vol_ratio")


def ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan), where=np.abs(y) > 1e-15)


def corr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return ratio((a*b).sum(1), np.sqrt((a*a).sum(1)*(b*b).sum(1)))


def session(bars):
    """One complete cross-section per call, regardless of future eligibility."""
    r, a, p = bars.astype(np.float64).transpose(2, 0, 1)
    r = np.log1p(r * .01)
    p = p * .02
    abs_r = np.abs(r)
    sq = r*r
    total = r.sum(1)
    var = sq.sum(1)
    rv = np.sqrt(var)
    high, low = p.max(1), p.min(1)
    market = r.mean(0, keepdims=True)
    idio = r - market
    # Returns are log sums on the stored, clipped and quantized input.
    return dict(
        day_ret=total, open30_ret=r[:, :6].sum(1), am_ret=r[:, :24].sum(1),
        reopen30_ret=r[:, 24:30].sum(1), close30_ret=r[:, -6:].sum(1),
        last5_ret=r[:, -1], up_fraction=(r > 0).mean(1),
        reversal_fraction=(r[:, :-1]*r[:, 1:] < 0).mean(1),
        close_vs_mean=-p.mean(1), close_location=ratio(-low, high-low),
        path_efficiency=ratio(total, abs_r.sum(1)),
        drawdown_span=(np.maximum.accumulate(p, axis=1)-p).max(1),
        rebound_span=(p-np.minimum.accumulate(p, axis=1)).max(1),
        trend_corr=corr(p, np.arange(48)[None, :]),
        rv=rv, down_var_share=ratio((sq*(r < 0)).sum(1), var),
        realized_skew=ratio(np.sqrt(48)*(r*sq).sum(1), rv**3),
        realized_kurt=ratio(48*(sq*sq).sum(1), var**2),
        ret_ac1=corr(r[:, 1:], r[:, :-1]),
        open30_var_share=ratio(sq[:, :6].sum(1), var),
        am_var_share=ratio(sq[:, :24].sum(1), var),
        largest_signed_move=r[np.arange(len(r)), abs_r.argmax(1)],
        median_abs_move=np.median(abs_r, axis=1),
        open30_rel_amt=a[:, :6].sum(1), am_rel_amt=a[:, :24].sum(1),
        reopen30_rel_amt=a[:, 24:30].sum(1), close30_rel_amt=a[:, -6:].sum(1),
        peak_rel_amt=a.max(1), rel_amt_dispersion=np.sqrt((a*a).sum(1)),
        ret_rel_amt_corr=corr(r, a), abs_ret_rel_amt_corr=corr(abs_r, a),
        rel_amt_next_ret_corr=corr(a[:, :-1], r[:, 1:]),
        excess_ret=idio.sum(1), excess_rv=np.sqrt((idio*idio).sum(1)),
        market_corr=corr(r, market),
    )


def build(date, day, stock, bars, fac):
    n = len(date)
    if bars.shape != (n, 48, 3) or fac.shape != (n, len(BASE)):
        raise ValueError("Unexpected V4 feature dimensions")
    if (np.any(np.diff(date) < 0) or np.any(np.diff(day) < 0)
            or np.any((np.diff(day) == 0) != (np.diff(date) == 0))
            or np.any((np.diff(day) == 0) & (np.diff(stock) <= 0))
            or min(day.min(), stock.min()) < 0):
        raise ValueError("Expected ordered, unique V4 day/stock keys")
    if not (np.isfinite(bars[:, :, 0]).all() and np.isfinite(bars[:, :, 2]).all()):
        raise ValueError("Incomplete price path in V4")
    f = dict(zip(BASE, fac.T))
    offsets = np.r_[0, np.flatnonzero(np.diff(day)) + 1, n]
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        for key, values in session(bars[lo:hi]).items():
            if lo == 0:
                f[key] = np.empty(n, dtype=np.float32)
            f[key][lo:hi] = values

    # Calendar rows retain suspensions and gaps in membership. No forward fill.
    def prior(key, window, minimum):
        grid = np.full((day.max()+1, stock.max()+1), np.nan, dtype=np.float64)
        grid[day, stock] = f[key]
        past = pd.DataFrame(grid).shift(1).rolling(window, min_periods=minimum).mean()
        return past.to_numpy()[day, stock]

    f["past5_excess_ret"] = prior("excess_ret", 5, 3)
    f["past20_excess_ret"] = prior("excess_ret", 20, 10)
    f["rv_vs_past20"] = ratio(f["rv"].astype(float), prior("rv", 20, 10))
    f["past5_ret_rel_amt_corr"] = prior("ret_rel_amt_corr", 5, 3)
    f["past20_market_corr"] = prior("market_corr", 20, 10)
    f["open30_rel_amt_surprise"] = f["open30_rel_amt"] - prior("open30_rel_amt", 20, 10)
    f["close_location_surprise"] = f["close_location"] - prior("close_location", 5, 3)
    names = np.asarray(list(f))
    x = np.column_stack(list(f.values())).astype("f4")
    if x.shape != (n, 48) or np.isinf(x).any() or np.isnan(x).all(1).any():
        raise ValueError("Unexpected factors, infinities or empty rows")
    return x, names


def main():
    v4 = ROOT / "data/v4"
    with np.load(v4 / "panel.npz") as p:
        inputs = [p[k] for k in ("date", "day", "stock", "bars")]
    inputs.append(np.load(v4 / "fac.npy"))
    date, day, stock, bars, fac = inputs
    x, names = build(*inputs)
    # Recompute the entire derived signal prefix without any 2026 input.
    # The six imported V4 columns are passed through, not regenerated here.
    cutoff = 20251231
    stop = np.searchsorted(date, cutoff, side="right")
    assert 0 < stop < len(date)
    prefix, keys = build(*(a[:stop] for a in inputs))
    np.testing.assert_array_equal(keys, names)
    np.testing.assert_array_equal(prefix, x[:stop])
    assert np.isfinite(x).any(0).all() and np.all(np.nanstd(x, axis=0) > 0)
    out = ROOT / "data/v5/feat5.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, x=x, names=names, date=date, stock=stock,
                        prefix_cutoff=cutoff, prefix_rows=stop)
    print(out, x.shape, x.dtype, "prefix exact", stop, "through", date[stop-1])
    print("missing", dict(zip(names.tolist(), np.isnan(x).sum(0).tolist())))


if __name__ == "__main__":
    main()
