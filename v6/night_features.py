"""V6 incremental features available after the signal close, in panel5 row order.

For exchange session t, gap[t] = log(open[t]/close[t-1]). All lag pairs end
by t. Own daily history may predate membership. Peer averages and 30-minute
tails use only the panel on the observation date. No outcome fields are read.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "data/v5"
WINDOWS = ((5, 3), (20, 12), (60, 36))


def read_inputs():
    with np.load(ROOT / "data/v4/market.npz") as market:
        dates, op, close, amount, member = (market[k] for k in
                                            ("dates", "open", "close", "amount", "member"))
    with np.load(V5 / "panel5.npz") as panel:
        date, day, stock = (panel[k] for k in ("date", "day", "stock"))
    with np.load(V5 / "feat5.npz") as feat:
        np.testing.assert_array_equal(feat["date"], date)
        np.testing.assert_array_equal(feat["stock"], stock)
        old = feat["names"].tolist()
        tail = feat["x"][:, old.index("close30_ret")].astype(float)
    with np.load(V5 / "targets.npz") as meta:
        industry, asof = meta["industry"], meta["asof"]
    assert industry.shape == day.shape and (industry >= 0).all()
    assert asof.shape == dates.shape and (asof <= dates).all()
    assert op.shape == close.shape == amount.shape == member.shape
    assert len(dates) == len(op) and (np.diff(dates) > 0).all()
    assert day.min() >= 0 and stock.min() >= 0 and member[day, stock].all()
    assert (np.diff(day.astype(np.int64) * op.shape[1] + stock) > 0).all()
    np.testing.assert_array_equal(dates[day], date)
    return dates, date, old, (op, close, amount), (day, stock, industry, tail)


def peer_deviation(values, group):
    """Contemporaneous mean including self, requiring three valid observations."""
    valid = np.isfinite(values)
    counts = np.bincount(group, weights=valid)
    sums = np.bincount(group, weights=np.where(valid, values, 0.0))
    means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts >= 3)
    return values - means[group]


def build(op, close, amount, day, stock, industry, tail):
    traded = (op > 0) & (close > 0) & (amount > 0) & np.isfinite(op + close + amount)
    log_op, log_close, log_amt = (pd.DataFrame(np.log(np.where(traded, a, np.nan)))
                                  for a in (op, close, amount))
    # Never forward-fill a suspended or unobserved session.
    gap = log_op - log_close.shift(1)
    intraday = log_close - log_op

    def grid(values):
        matrix = np.full(op.shape, np.nan)
        matrix[day, stock] = values
        return pd.DataFrame(matrix)

    def rows(frame):
        return frame.to_numpy()[day, stock]

    g, r = rows(gap), rows(intraday)
    industry_day = day.astype(np.int64) * (industry.max() + 1) + industry
    excess = grid(peer_deviation(g, day))
    tails = grid(tail)
    past_gap = gap.shift(1).rolling(20, min_periods=12)
    past_std = past_gap.std()
    f = {
        "gap_today": g,
        "gap_prev": rows(gap.shift(1)),
        "close_to_close": g + r,
        "gap_reversal": -np.sign(g) * r,
        "gap_z_prior20": rows((gap - past_gap.mean()) / past_std.where(past_std > 1e-8)),
        "gap_industry_excess": peer_deviation(g, industry_day),
        "intraday_industry_excess": peer_deviation(r, industry_day),
        "log_amount_dev_prior20": rows(log_amt - log_amt.shift(1).rolling(20, min_periods=12).mean()),
        "gap_x_prev_tail": g * rows(tails.shift(1)),
        "gap_x_tail": g * tail,
    }
    up = np.sign(gap).clip(lower=0)
    reversal = (np.sign(intraday * gap) * -1).clip(lower=0)
    for window, minimum in WINDOWS:
        # Current session included. Missing days consume calendar slots.
        for key, series, metric in (
            ("gap_mean", gap, "mean"), ("intraday_mean", intraday, "mean"),
            ("gap_std", gap, "std"), ("intraday_std", intraday, "std"),
            ("gap_up_share", up, "mean"), ("gap_reversal_share", reversal, "mean"),
            ("gap_excess_mean", excess, "mean"),
        ):
            roll = series.rolling(window, min_periods=minimum)
            f[f"{key}_{window}"] = rows(roll.mean() if metric == "mean" else roll.std())
        if window >= 20:
            for key, values in (
                ("gap_ac1", gap.shift(1)), ("gap_intraday_corr", intraday),
                ("prev_intraday_gap_corr", intraday.shift(1)),
                ("prev_tail_gap_corr", tails.shift(1)),
            ):
                # Test for near-constant inputs on the same paired observations.
                pairs = gap.notna() & values.notna()
                left = gap.where(pairs).rolling(window, min_periods=minimum)
                right = values.where(pairs)
                ok = (left.std() > 1e-8) & (right.rolling(window, min_periods=minimum).std() > 1e-8)
                f[f"{key}_{window}"] = rows(left.corr(right).where(ok).clip(-1, 1))
    return np.column_stack(list(f.values())).astype("f4"), np.asarray(list(f))


def main():
    dates, date, old, daily, panel = read_inputs()
    day, stock = panel[:2]
    x, names = build(*daily, *panel)
    assert len(set(names)) == len(names) and not set(names).intersection(old)
    assert x.shape == (len(date), len(names)) and not np.isinf(x).any()
    assert (np.nanstd(x, axis=0) > 0).all()
    cutoff = 20251231
    n = np.searchsorted(dates, cutoff, side="right")
    stop = np.searchsorted(date, cutoff, side="right")
    assert 0 < n < len(dates) and 0 < stop < len(date)
    prefix, keys = build(*(a[:n] for a in daily), *(a[:stop] for a in panel))
    np.testing.assert_array_equal(keys, names)
    np.testing.assert_array_equal(prefix, x[:stop])
    op, close, amount = daily
    valid = (op > 0) & (close > 0) & (amount > 0)
    adjacent = valid & np.vstack((np.zeros_like(valid[:1]), valid[:-1]))
    np.testing.assert_array_equal(np.isfinite(x[:, 0]), adjacent[day, stock])
    out = ROOT / "data/v6/night_features.npz"
    np.savez_compressed(out, x=x, names=names, date=date, stock=stock)
    print(out, x.shape, x.dtype, "exact prefix", stop, "through", date[stop - 1])
    print("missing", dict(zip(names.tolist(), np.isnan(x).sum(0).tolist())))


if __name__ == "__main__":
    main()
