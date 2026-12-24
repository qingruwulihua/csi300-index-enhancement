"""Build 09:40 observations and separate V5-compatible execution windows.

Run .venv/bin/python -B v7/morning.py from the project root. All rows refer
to execution day d. Times are bar ends. The first bar may include auction
trades. Input files are historical snapshots, including some backfilled days.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'data'
OUT = DATA / 'v7'
# Leave the 09:40-09:45 bar unused. Sell on (09:45,09:50], buy on (09:50,10:15].
ENDS = np.array([935, 940, 950, 955, 1000, 1005, 1010, 1015]) * 100000
FIELDS = ['amount', 'volume', 'low', 'high', 'open', 'close']


def bars(frame, dates, code):
    """Align each bar independently. No day-level filters or metadata."""
    time = frame['time'].to_numpy(np.int64)
    take = np.isin(time % 10**9, ENDS)
    rows = frame.loc[take]
    day = time[take] // 10**9
    if not ((rows.instrument == code).all() and
            np.array_equal(rows.date.str.replace('-', '').to_numpy(np.int64), day)):
        raise ValueError(f'minute identifier mismatch for {code}')
    i, j = np.searchsorted(dates, day), np.searchsorted(ENDS, time[take] % 10**9)
    inside = (i < len(dates)) & (dates[i.clip(max=len(dates)-1)] == day)
    i, j = i[inside], j[inside]
    x = np.full((len(dates), len(ENDS), len(FIELDS)), np.nan)
    x[i, j] = rows[FIELDS].to_numpy(float)[inside]
    counts = np.bincount(i * len(ENDS) + j, minlength=len(dates) * len(ENDS))
    a, v, lo, hi, op, cl = np.moveaxis(x, -1, 0)
    price = np.divide(a, v, out=np.full_like(a, np.nan), where=v > 0)
    valid = ((counts.reshape(x.shape[:2]) == 1) & np.isfinite(x).all(2)
             & (x > 0).all(2) & (lo <= np.minimum(op, cl)) & (hi >= np.maximum(op, cl))
             & (price >= lo - .005) & (price <= hi + .005))
    x[~valid] = np.nan
    return x


def windows(late):
    """Aggregate six trade bars. A missing buy bar cannot affect the sale."""
    a, v, lo, hi, _, _ = np.moveaxis(late, -1, 0)
    sell, buy = a[:, 0], a[:, 1:].sum(1)
    return dict(sell_price=sell / v[:, 0], sell_amount=np.nan_to_num(sell),
                sell_low=lo[:, 0], buy_price=buy / v[:, 1:].sum(1),
                buy_amount=np.nan_to_num(buy), buy_high=hi[:, 1:].max(1))


def lag(x, missing):
    return np.concatenate([np.full_like(x[:1], missing), x[:-1]])


def features(early, raw_close, member):
    """Only the two completed morning bars plus strictly lagged daily inputs."""
    if early.shape != (*member.shape, 2, len(FIELDS)):
        raise ValueError('expected only 09:35 and 09:40 bars')
    ready = np.isfinite(early).all(axis=(2, 3))
    universe = lag(member, False) & ready
    prev = lag(raw_close, np.nan)
    prev[~np.isfinite(prev) | (prev <= 0)] = np.nan
    a, v, lo, hi, op, cl = np.moveaxis(np.where(ready[..., None, None], early, np.nan), -1, 0)
    opening, middle, last = op[..., 0], cl[..., 0], cl[..., 1]
    low, high = lo.min(2), hi.max(2)
    amount, volume = a.sum(2), v.sum(2)
    vwap = amount / volume
    gap, ret10, total = opening / prev - 1, last / opening - 1, last / prev - 1
    first, second = middle / opening - 1, last / middle - 1
    rv = np.hypot(first, second)
    span = high - low
    path = np.abs(middle - opening) + np.abs(last - middle)

    def history(x):
        # Twenty previous calendar rows. Missing bars stay missing.
        return pd.DataFrame(x).shift(1).rolling(20, min_periods=10).mean().to_numpy()

    def excess(x):
        valid = universe & np.isfinite(x)
        avg = np.where(valid, x, 0.).sum(1) / valid.sum(1).clip(min=1)
        return x - avg[:, None]

    def safe_ratio(x, y):
        return np.divide(x, y, out=np.zeros_like(x), where=y > 0)

    amount_surprise = np.log(amount / history(amount))
    gap_x, ret_x, total_x = excess(gap), excess(ret10), excess(total)
    surprise_x = excess(amount_surprise)
    f = dict(
        gap=gap, prev_to_0940=total, ret5=first, ret5_10=second, ret10=ret10,
        acceleration=second-first, rv10=rv, range10=span/opening,
        close_location=safe_ratio(2*last-high-low, span),
        path_efficiency=safe_ratio(last-opening, path),
        vwap_from_open=vwap/opening-1, close_vs_vwap=last/vwap-1,
        vwap_step=(a[..., 1]/v[..., 1])/(a[..., 0]/v[..., 0])-1,
        log_amount10=np.log(amount), first_amount_share=a[..., 0]/amount,
        amount_surprise20=amount_surprise,
        rv_relative20=rv / np.maximum(history(rv), 1e-4),
        gap_scaled20=gap / np.maximum(np.sqrt(history(gap*gap)), 1e-4),
        gap_excess=gap_x, ret10_excess=ret_x, prev_to_0940_excess=total_x,
        amount_surprise_excess=surprise_x,
        gap_reversal=-np.sign(gap_x)*ret_x,
        first_reversal=-np.sign(first)*second,
        gap_amount_interaction=gap_x*surprise_x, ret10_amount_interaction=ret_x*surprise_x,
        signed_impact=ret_x / np.sqrt(amount/1e6),
    )
    x = np.stack(list(f.values()), axis=-1).astype('f4')
    x[~universe] = np.nan
    return dict(ready=ready, names=np.asarray(list(f)), x=x)


def audit_raw(frame, dates, code, early, w):
    """Check selected raw rows by independent time-string lookup in the same scan."""
    checked = 0
    for i in range(75, len(dates), 147):
        day = dates[i]
        key = str(day)
        rows = frame.loc[frame.time.str.startswith(key)].set_index('time')
        ends = [key + s + '00000' for s in ('0935', '0940', '0950', '0955',
                                           '1000', '1005', '1010', '1015')]
        if not rows.index.is_unique or not set(ends).issubset(rows.index):
            continue
        pair, sale, buy = rows.loc[ends[:2]], rows.loc[ends[2]], rows.loc[ends[3:]]
        if (rows.loc[ends, FIELDS] <= 0).any().any():
            continue
        np.testing.assert_array_equal(pair[FIELDS].to_numpy(), early[i])
        expected = dict(sell_price=sale.amount/sale.volume, sell_amount=sale.amount,
                        sell_low=sale.low, buy_price=sum(buy.amount)/sum(buy.volume),
                        buy_amount=sum(buy.amount), buy_high=max(buy.high))
        for name, value in expected.items():
            np.testing.assert_allclose(w[name][i], value, rtol=1e-12, atol=0,
                                       err_msg=f'{code} {key} {name}')
        checked += 1
    return checked


def self_test():
    dates = np.array([20240103])
    df = pd.DataFrame(dict(date='2024-01-03', time=dates[0]*10**9+ENDS,
                           instrument='X', amount=1000., volume=100., low=10.,
                           high=10., open=10., close=10.))
    baseline = bars(df, dates, 'X')
    truncated = bars(df.iloc[:2], dates, 'X')
    np.testing.assert_array_equal(baseline[:, :2], truncated[:, :2])
    duplicate = bars(pd.concat([df, df.iloc[:1]]), dates, 'X')
    assert np.isnan(duplicate[:, 0]).all()
    assert windows(duplicate[:, 2:])['buy_amount'][0] == 5000.
    broken = bars(df.iloc[:-1], dates, 'X')
    assert windows(broken[:, 2:])['sell_price'][0] == 10.
    assert windows(broken[:, 2:])['buy_amount'][0] == 0.
    assert np.isnan(windows(broken[:, 2:])['buy_price'][0])
    bad = df.copy()
    bad.loc[1, 'volume'] = 0.
    assert np.isnan(bars(bad, dates, 'X')[:, 1]).all()


def build():
    self_test()
    with np.load(DATA/'v4/market.npz') as m, np.load(DATA/'v5/execution.npz') as e:
        dates, codes, member = m['dates'], m['codes'], m['member']
        for key in ('dates', 'codes', 'member'):
            np.testing.assert_array_equal(m[key], e[key])
        raw_close, scale, open_ratio = e['raw_close'], e['scale'], e['open_ratio']
    assert (np.diff(dates) > 0).all() and len(np.unique(codes)) == len(codes)
    early = np.empty((*member.shape, 2, len(FIELDS)))
    w = {}
    samples = 0
    for j, code in enumerate(codes):
        frame = pd.read_parquet(DATA/'raw/baostock_5m'/f'{code}.parquet')
        grid = bars(frame, dates, code)
        early[:, j] = grid[:, :2]
        fills = windows(grid[:, 2:])
        for name, values in fills.items():
            if name not in w:
                w[name] = np.empty(member.shape)
            w[name][:, j] = values
        if j % 53 == 0:
            samples += audit_raw(frame, dates, code, grid[:, :2], fills)
            morning_only = frame.loc[frame.time.str.slice(8, 12).isin(['0935', '0940'])]
            np.testing.assert_array_equal(bars(morning_only, dates, code)[:, :2], grid[:, :2])
    assert samples > 0
    print('Raw VWAP and OHLC checks passed:', samples, flush=True)

    # Only execution prices use today's adjustment scale.
    prior_member = lag(member, False)
    for side in ('sell', 'buy'):
        price = w[side+'_price']
        np.testing.assert_array_equal(np.isfinite(price), w[side+'_amount'] > 0)
        w[side+'_ratio'] = price * scale
    w['exit_ratio'] = np.where(prior_member, w['sell_ratio'], open_ratio)
    panel = features(early, raw_close, member)
    x, ready = panel['x'], panel['ready']
    assert not np.isinf(x).any() and (np.nanstd(x, axis=(0, 1)) > 0).all()
    np.testing.assert_array_equal(np.isfinite(x).any(2), prior_member & ready)

    # Drop all later days and conceal same-day close and membership at the cutoff.
    stop = np.searchsorted(dates, 20251231, side='right')
    assert 0 < stop < len(dates)
    close0, member0 = raw_close[:stop].copy(), member[:stop].copy()
    close0[-1], member0[-1] = np.nan, ~member0[-1]
    prefix = features(early[:stop], close0, member0)
    for key in ('x', 'ready'):
        np.testing.assert_array_equal(prefix[key], panel[key][:stop])
    print('Exact prefix through', dates[stop-1], x.shape, x.dtype, flush=True)
    for year in np.unique(dates//10000):
        sample = prior_member & (dates[:, None]//10000 == year)
        valid = [ready, np.isfinite(x[..., 0]), np.isfinite(w['sell_ratio']),
                 np.isfinite(w['buy_ratio'])]
        print(year, 'previous members, ready, gap, sell, buy:', sample.sum(),
              *[int((sample & mask).sum()) for mask in valid], flush=True)
    OUT.mkdir(exist_ok=True)
    for name, contents in [('windows', w), ('morning', panel)]:
        path = OUT/f'{name}.npz'
        np.savez_compressed(path, dates=dates, codes=codes, **contents)
        with np.load(path) as saved:
            for key, original in dict(dates=dates, codes=codes, **contents).items():
                np.testing.assert_array_equal(saved[key], original)
        print('Saved and verified', path, flush=True)


if __name__ == '__main__':
    build()
