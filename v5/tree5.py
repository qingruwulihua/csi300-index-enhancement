"""Annual expanding LightGBM forecasts of four standardized style residuals.

Run in the directory containing feat5.npz and panel5.npz. Smoke mode tests
the first fold on a small subset and never writes a production archive.
"""
import argparse
import numpy as np
import lightgbm as lgb


def annual_masks(date, end, y, year):
    cutoff = year * 10000 + 101
    train = ((date >= 20220101) & (date < cutoff) & (end > date)
             & (end < cutoff) & np.isfinite(y))
    test = date // 10000 == year  # Every current row, regardless of outcome.
    if not train.any() or not test.any():
        raise ValueError(f"No eligible training or forecast rows for {year}")
    return train, test


def forecast(x, date, end, y, threads=4, smoke=False):
    if x.ndim != 2 or len(x) != len(date) or y.shape != end.shape or y.shape != (len(x), 4):
        raise ValueError("Unexpected input dimensions")
    if np.any(np.diff(date) < 0) or np.isinf(x).any() or np.isnan(x).all(axis=1).any():
        raise ValueError("Unsorted panel or invalid signal rows")
    pred = np.full(y.shape, np.nan, dtype=np.float32)
    audit = []
    seeds = (42,) if smoke else (42, 102)
    params = dict(objective="regression", n_estimators=3 if smoke else 180,
                  learning_rate=.035, num_leaves=15, max_depth=5,
                  min_child_samples=200, subsample=.8, subsample_freq=1,
                  colsample_bytree=.8, reg_alpha=10, reg_lambda=50,
                  max_bin=127, n_jobs=threads, verbosity=-1,
                  force_col_wise=True, deterministic=True)
    for year in range(2023, 2024 if smoke else 2027):
        for j in range(4):
            train, test = annual_masks(date, end[:, j], y[:, j], year)
            if smoke:
                train &= date <= np.unique(date[train])[:35][-1]
                test &= date <= np.unique(date[test])[:5][-1]
            mature = int(end[train, j].max())
            first = int(date[test].min())
            assert date[train].max() < mature < year*10000+101 <= first
            xt, yt, xv = x[train], y[train, j], x[test]
            values = []
            for seed in seeds:
                model = lgb.LGBMRegressor(**params, random_state=seed).fit(xt, yt)
                values.append(model.booster_.predict(xv, num_threads=threads))
            pred[test, j] = np.mean(values, axis=0)
            if not np.isfinite(pred[test, j]).all():
                raise ValueError("Non-finite forecast")
            row = (year, j, int(train.sum()), mature, first, int(test.sum()))
            audit.append(row)
            print(*row, "std", float(pred[test, j].std()), flush=True)
    if not smoke:
        expected = (date // 10000 >= 2023) & (date // 10000 <= 2026)
        assert (np.isfinite(pred) == expected[:, None]).all()
    return pred, np.asarray(audit, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    with np.load("feat5.npz") as f, np.load("panel5.npz") as p:
        date = p["date"]
        np.testing.assert_array_equal(f["date"], date)
        if "stock" in p:
            np.testing.assert_array_equal(f["stock"], p["stock"])
        pred, audit = forecast(f["x"].astype("f4", copy=False), date, p["end"],
                               p["y"], threads=args.threads, smoke=args.smoke)
        if not args.smoke:
            np.savez_compressed("tree5.npz", pred=pred, date=date, stock=f["stock"],
                                audit=audit, audit_cols=np.array([
                                    "year", "target", "train_n", "last_maturity",
                                    "first_test_date", "test_n"]))


if __name__ == "__main__":
    main()
