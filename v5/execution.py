"""V5 execution on the v4 adjusted-price grid.

Run with .venv/bin/python -B v5/execution.py --build --self-test.
All ratios and amounts are indexed by *execution* date. The first five-minute
bar can contain auction prints. No queue model or tradable auction volume is
available. This is a window VWAP scenario, not a reconstruction of fills.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
OUT = ROOT / 'data/v5/execution.npz'
TIMES = np.array([935, 940, 945, 950, 955, 1000]) * 100000
EPS = 1e-11


def _factor(codes, dates):
    """Use the matching local Qlib adjustment series, also for off-index stocks."""
    q = RAW / 'qlib_cn_data'
    calendar = np.array([int(s.replace('-', '')) for s in
                         (q / 'calendars/day.txt').read_text().splitlines()])
    ix = np.searchsorted(calendar, dates)
    if not np.array_equal(calendar[ix], dates):
        raise ValueError('inconsistent Qlib calendar')
    factor = np.full((len(dates), len(codes)), np.nan)
    for j, code in enumerate(codes):
        raw = np.fromfile(q / 'features' / code.lower() / 'factor.day.bin', '<f4')
        pos = ix - int(raw[0]) + 1
        good = (pos > 0) & (pos < len(raw))
        factor[good, j] = raw[pos[good]]
    factor[~np.isfinite(factor) | (factor <= 0)] = np.nan
    return factor


def _windows(df, dates, code):
    """Require unique, positive, internally consistent bars throughout each window."""
    time = df['time'].to_numpy(np.int64)
    hhmm = time % 10**9
    take = np.isin(hhmm, TIMES)
    day = time[take] // 10**9
    rows = df.loc[take]
    if not ((rows.instrument == code).all() and
            np.array_equal(rows.date.str.replace('-', '').to_numpy(np.int64), day)):
        raise ValueError(f'minute identifier mismatch for {code}')
    i = np.searchsorted(dates, day)
    j = np.searchsorted(TIMES, hhmm[take])
    inside = (i < len(dates)) & (dates[i.clip(max=len(dates)-1)] == day)
    i, j = i[inside], j[inside]
    fields = ['amount', 'volume', 'low', 'high', 'open', 'close']
    values = rows[fields].to_numpy(float)[inside]
    x = np.full((len(dates), len(TIMES), len(fields)), np.nan)
    x[i, j] = values
    counts = np.bincount(i * len(TIMES) + j, minlength=len(dates) * len(TIMES))
    x[counts.reshape(x.shape[:2]) != 1] = np.nan
    a, v, low, high, op, cl = np.moveaxis(x, -1, 0)
    price = np.divide(a, v, out=np.full_like(a, np.nan), where=v > 0)
    valid = (np.isfinite(x).all(2) & (x > 0).all(2)
             & (low <= np.minimum(op, cl)) & (high >= np.maximum(op, cl))
             & (price >= low - .005) & (price <= high + .005))
    # An incomplete buy window never cancels an earlier sale.
    sell_ok = valid[:, 0]
    buy_ok = valid[:, 1:].all(1)
    suma, sumv = a[:, 1:].sum(1), v[:, 1:].sum(1)
    return dict(sell_price=np.where(sell_ok, price[:, 0], np.nan),
                sell_amount=np.where(sell_ok, a[:, 0], 0.),
                sell_low=np.where(sell_ok, low[:, 0], np.nan),
                buy_price=np.divide(suma, sumv, out=np.full_like(suma, np.nan), where=buy_ok),
                buy_amount=np.where(buy_ok, suma, 0.),
                buy_high=np.where(buy_ok, high[:, 1:].max(1), np.nan))


def build():
    m = dict(np.load(ROOT / 'data/v4/market.npz'))
    codes, dates, op, close = (m[k] for k in ('codes', 'dates', 'open', 'close'))
    f = _factor(codes, dates)
    marks = np.where(close > 0, close, np.where(op > 0, op, np.nan))
    marks = pd.DataFrame(marks).ffill().to_numpy()
    prev = np.vstack((np.full_like(marks[:1], np.nan), marks[:-1]))
    e = dict(dates=dates, codes=codes, factor=f, member=m['member'],
             raw_close=np.round(close / f, 2), raw_open=np.round(op / f, 2),
             open_ratio=op / prev, scale=f / prev,
             limit=np.where(np.char.startswith(codes, 'SH688') |
                            np.char.startswith(codes, 'SZ30'), .195, .098),
             lot=np.where(np.char.startswith(codes, 'SH688'), 200., 100.))
    for j, code in enumerate(codes):
        frame = pd.read_parquet(RAW / 'baostock_5m' / f'{code}.parquet')
        for key, val in _windows(frame, dates, code).items():
            if key not in e:
                e[key] = np.empty_like(op)
            e[key][:, j] = val
    for side in ('sell', 'buy'):
        e[side + '_ratio'] = e[side + '_price'] * e['scale']
    prev_member = np.r_[np.zeros_like(e['member'][:1]), e['member'][:-1]]
    e['exit_ratio'] = np.where(prev_member, e['sell_ratio'], e['open_ratio'])
    check(e)
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **e)
    print('Saved', OUT, flush=True)


def check(e):
    """Spot coverage on yesterday's universe, including membership exits."""
    known = (e['raw_open'] > 0) & (e['scale'] > 0)
    assert np.allclose(e['open_ratio'][known], (e['raw_open'] * e['scale'])[known],
                       atol=1e-7, rtol=1e-6)
    prev_member = np.r_[np.zeros_like(e['member'][:1]), e['member'][:-1]]
    sample = prev_member & (e['dates'][:, None] > 20240102)
    for side in ('sell', 'buy'):
        good = np.isfinite(e[side + '_ratio']) & (e[side + '_ratio'] > 0)
        assert np.all(e[side + '_amount'][good] > 0)
        print(side, 'available', (sample & good).sum(), '/', sample.sum(),
              'missing on exits', (sample & ~e['member'] & ~good).sum(),
              '/', (sample & ~e['member']).sum(), flush=True)


def _charges(amount, rate, impact):
    # Assume 3 bp of the all-in base rate is commission, subject to a CNY 5
    # minimum per filled security and side. One parent order per window.
    commission = min(rate, .0003)
    return amount * (rate + impact) + np.where(
        (amount > 0) & (commission > 0), np.maximum(5. - commission * amount, 0.), 0.)


def _lots(qty, lot):
    return np.floor(qty / lot + 1e-10) * lot


def _fund(qty, lot, raw, cash, buy, impact, limit):
    """Set quantities before observing the buy window, with no cross-name recycling.

    Reserve the cost of an adverse price move up to the board limit. If short
    of cash, allocate lots pro rata with deterministic largest remainders.
    """
    worst = raw * (1 + np.where(limit > .1, .20, .10))
    def cost(x):
        amount = x * worst
        return amount + _charges(amount, buy, impact)
    total = cost(qty).sum()
    if total <= cash:
        return qty
    ideal = qty * (cash / total)
    reserve = _lots(ideal, lot)
    # A minimum commission can raise the effective rate after scaling down.
    if cost(reserve).sum() > cash:
        reserve = _lots(qty * cash / (total + 5 * (qty > 0).sum()), lot)
    priority = np.argsort(-(ideal - reserve) / lot, kind='stable')
    ix = priority[reserve[priority] < qty[priority]]
    left = cash - cost(reserve).sum()
    step = (cost(reserve + lot) - cost(reserve))[ix]
    reserve[ix[step.cumsum() <= left]] += lot[ix[step.cumsum() <= left]]
    return reserve


def guard_order(w, target, base, size, buys, sells, known):
    """Compare the two adjacent lot counts with signal-close information."""
    post = w + (buys - sells) * size
    miss = post - base
    check = known & (target > EPS) & (np.abs(miss) > .008 + 1e-9)
    up = check & (target > w) & (np.abs(miss + size) < np.abs(miss) - EPS)
    down = (check & (target < w) & (post >= size - EPS)
            & (np.abs(miss - size) < np.abs(miss) - EPS))
    return up, down


def fill(e, t, w, target, nav, mode='split', buy=.0005, sell=.001,
         participation=.05, impact=0., diagnostics=None, lot_base=None):
    """Return previous-close units, cash, buys, sells, fees and blocked count.

    The first five values use previous NAV as numeraire. Orders are fixed from
    the signal close. Only split modes can use early net sale proceeds. In
    split_exit, yesterday's nonmembers are preassigned open sales. Open fills
    have no volume cap because there is no auction volume. The bar cap applies
    to executed notional, never to the initial order. A sell touched by a lower
    limit or buy touched by an upper limit is rejected for its entire window.

    Holdings are adjusted units. A liquidation instructs a sale of the whole
    existing position including odd lots, subject to the execution cap.
    'blocked' includes zero or partial execution of submitted orders. Sub-lot
    intentions rounded to zero are reported separately in diagnostics.
    """
    if (mode not in ('split', 'cash', 'split_exit') or not 0 <= participation <= 1
            or not 0 <= min(buy, sell, impact) <= max(buy, sell, impact) < 1
            or not np.isfinite(nav) or nav <= 0 or not 0 <= t < len(e['dates']) - 1):
        raise ValueError('invalid execution settings')
    w, target = np.asarray(w, float), np.asarray(target, float)
    if (w.shape != e['lot'].shape or target.shape != w.shape or w.sum() > 1 + 1e-8
            or not np.isfinite(w + target).all() or min(w.min(), target.min()) < -1e-8):
        raise ValueError('invalid holdings or target')
    w, target = np.maximum(0., w), np.maximum(0., target)
    d, lot, limit = t + 1, e['lot'], e['limit']
    raw = e['raw_close'][t]
    known = np.isfinite(raw) & (raw > 0)
    raw = np.where(known, raw, 1.)
    delta = np.where(known, (target - w) * nav / raw, 0.)
    buy_order = _lots(np.maximum(delta, 0.), lot)
    sell_order = _lots(np.maximum(-delta, 0.), lot)
    liquidate = known & (w > EPS) & (target <= EPS)
    if lot_base is not None:
        # A pre-trade sanity check for a large lot relative to NAV. Only take
        # one extra lot if the default order misses the name band and the
        # adjacent quantity reduces the absolute deviation from the benchmark.
        up, down = guard_order(w, target, lot_base, raw * lot / nav,
                               buy_order / lot, sell_order / lot, known)
        buy_order += up * lot
        sell_order += down * lot
    sale = (sell_order > 0) | liquidate
    order = (buy_order > 0) | sale
    opening = mode == 'cash'
    open_sale = np.full_like(sale, opening)
    if mode == 'split_exit':
        open_sale = ~e['member'][t]

    # Only execution outcomes below this point can depend on date d.
    sr = e[{'split': 'sell_ratio', 'split_exit': 'exit_ratio', 'cash': 'open_ratio'}[mode]][d]
    sprice = np.where(open_sale, e['raw_open'][d], e['sell_price'][d])
    slow = np.where(open_sale, sr, e['sell_low'][d] * e['scale'][d])
    smiss = ~(np.isfinite(sr + sprice + slow) & (sr > 0) & (sprice > 0))
    sell_ok = sale & ~smiss & (slow > 1 - limit + EPS)
    sc = np.where(open_sale, np.inf, participation * e['sell_amount'][d])
    held = np.where(sell_ok, w * nav * sr, 0.)
    px = np.where(sell_ok, sprice, 1.)
    available = _lots(np.minimum(held, sc) / px, lot)
    sold = np.where(liquidate & (held <= sc), held, np.minimum(sell_order, available) * px)
    sale_fee = _charges(sold, sell, impact)
    # Refuse a tiny residual sale if its proceeds cannot cover the fee.
    reject = sold <= sale_fee
    sold[reject] = sale_fee[reject] = 0.
    proceeds = float((sold - sale_fee).sum())
    prior_cash = nav * max(0., 1. - w.sum())
    budget = prior_cash if opening else prior_cash + proceeds
    funded = _fund(buy_order, lot, raw, budget, buy, impact, limit)

    br = e['open_ratio' if opening else 'buy_ratio'][d]
    bprice = e['raw_open' if opening else 'buy_price'][d]
    bhigh = br if opening else e['buy_high'][d] * e['scale'][d]
    bmiss = ~(np.isfinite(br + bprice + bhigh) & (br > 0) & (bprice > 0))
    buy_ok = ~bmiss & (bhigh < 1 + limit - EPS)
    bc = np.inf if opening else participation * e['buy_amount'][d]
    px = np.where(buy_ok, bprice, 1.)
    # Guard against adjustment events that break the raw-price reserve.
    max_price = raw * (1 + np.where(limit > .1, .20, .10))
    filled = np.where(buy_ok & (px <= max_price + EPS),
                      np.minimum(funded, _lots(bc / px, lot)), 0.)
    bought = filled * px
    buy_fee = _charges(bought, buy, impact)
    spent = float((bought + buy_fee).sum())
    units = (w - np.divide(sold / nav, sr, out=np.zeros_like(w), where=sold > 0)
             + np.divide(bought / nav, br, out=np.zeros_like(w), where=bought > 0))
    if spent > budget + 1e-6 or units.min() < -1e-9:
        raise ArithmeticError('execution exceeded cash or inventory')
    short_sale = sale & (~sell_ok | (sold + 1e-7 < np.where(liquidate, held, sell_order * sprice)))
    short_buy = filled < buy_order
    blocked = int((short_sale | short_buy).sum())
    if diagnostics is not None:
        diagnostics.update(orders=int(order.sum()), blocked=blocked,
            rounded=int((known & ~order & (np.abs(target - w) > EPS)).sum()),
            missing_prev=int((~known & (np.abs(target - w) > EPS)).sum()),
            missing_sell=int((sale & smiss).sum()),
            missing_buy=int(((buy_order > 0) & bmiss).sum()),
            limit_sell=int((sale & ~smiss & ~sell_ok).sum()),
            limit_buy=int(((buy_order > 0) & ~bmiss & ~buy_ok).sum()),
            cash_cut=int((funded < buy_order).sum()),
            cap_buy=int((buy_ok & (funded * px > bc + 1e-7)).sum()),
            cap_sell=int((sell_ok & (np.where(liquidate, held, sell_order * sprice) > sc + 1e-7)).sum()))
    return (np.maximum(units, 0.), max(0., prior_cash + proceeds - spent) / nav,
            bought.sum() / nav, sold.sum() / nav, (sale_fee.sum() + buy_fee.sum()) / nav, blocked)


def self_test():
    """Synthetic edge cases; no policy or threshold fitted from returns."""
    e = dict(dates=np.array([20240102, 20240103]), member=np.ones((2, 2), bool),
             lot=np.array([100., 100.]), limit=np.full(2, .098))
    for key, value in {'raw_close': 10., 'raw_open': 10., 'sell_price': 10.,
                       'buy_price': 10., 'buy_high': 10., 'sell_low': 10.,
                       'scale': .1, 'sell_ratio': 1., 'buy_ratio': 1.,
                       'exit_ratio': 1., 'open_ratio': 1.,
                       'sell_amount': 1e6, 'buy_amount': 1e6}.items():
        e[key] = np.full((2, 2), value)
    diag = {}
    def run(mode='split', w=(1., 0.), target=(0., .5), **kw):
        result = fill(e, 0, w, target, 10000., mode, diagnostics=diag, **kw)
        u, c, b, s, f, n = result
        assert np.isclose(c + sum(w) + b - s + f, 1.) and c >= 0. and min(u) >= 0.
        return result
    u, c, b, s, f, n = run()
    assert np.allclose(u, [0., .5]) and n == 0 and np.isclose(f, .0018)
    assert run('cash')[2] == 0. and diag['cash_cut'] == 1
    e['sell_amount'][1, 0] = 41000.
    assert np.allclose(run()[2:4], [.1, .2]) and diag['cap_sell'] == 1
    e['sell_amount'][1, 0] = 1e6
    e['buy_amount'][1, 1] = 61000.
    assert run()[2] == .3 and diag['cap_buy'] == 1
    e['buy_amount'][1, 1] = 1e6
    e['buy_high'][1, 1] = 11.
    assert run()[2] == 0. and diag['limit_buy'] == 1
    e['buy_high'][1, 1] = 10.
    e['sell_low'][1, 0] = 9.
    assert run()[3] == 0. and diag['limit_sell'] == 1
    e['sell_low'][1, 0] = 10.
    e['sell_ratio'][1, 0] = np.nan
    assert run()[5] == 2 and diag['missing_sell'] == 1
    e['member'][0, 0] = False
    assert run('split_exit')[3] == 1.
    e['buy_ratio'][1, 1] = np.nan
    assert run('split_exit')[3] == 1. and diag['missing_buy'] == 1
    e['buy_ratio'][1, 1] = .9
    e['buy_price'][1, 1] = 9.
    e['lot'][1] = 200.
    u, _, b, _, _, _ = run('split_exit')
    assert np.isclose(b, .36) and np.isclose(u[1], .4)  # no upsizing at lower price
    # Duplicate or missing bars fail only their own window.
    df = pd.DataFrame(dict(date='2024-01-03', time=20240103 * 10**9 + TIMES,
                           instrument='X', amount=1000., volume=100., low=10.,
                           high=10., open=10., close=10.))
    assert _windows(df, e['dates'], 'X')['buy_amount'][1] == 5000.
    assert _windows(df.iloc[:-1], e['dates'], 'X')['buy_amount'][1] == 0.
    dup = _windows(pd.concat([df, df.iloc[:1]]), e['dates'], 'X')
    assert dup['sell_amount'][1] == 0. and dup['buy_amount'][1] == 5000.
    print('PASS: funding, fees, limits, caps, missing bars, exit route and lot sizes')
    print('Expected rejection: missing sell price blocks the sale and an unfunded buy.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    if args.build:
        build()
    if args.check:
        check(dict(np.load(OUT)))
    if not any(vars(args).values()):
        parser.print_help()
