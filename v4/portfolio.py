"""Previous-close decisions, fixed share orders, next-open fills, close NAV.

All values are fractions of the previous close NAV. Continuous adjusted shares,
directional opening-limit proxies and proportional fees, without lot rounding,
auction volume, market impact or minimum commission. No same-day close, volume
or membership screen at execution. Inputs must be point-in-time and immutable.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

NAME, INDUSTRY, BETA, TE, TURN = .01, .02, .05, .06, .10
TOP, DROP, BUFFER = 30, 5, 45
EPS = 1e-11


def _z(x, mask):
    valid = mask & np.isfinite(x)
    out = np.zeros(len(x))
    if valid.any():
        y = x[valid]
        out[valid] = np.clip((y - y.mean()) / max(y.std(), 1e-9), -3, 3)
    return out


@dataclass
class _Risk:
    beta: np.ndarray
    styles: np.ndarray
    groups: np.ndarray
    factors: np.ndarray
    specific: np.ndarray

    def exposures(self, active):
        """Annualized tracking risk and absolute active constraint exposures."""
        beta = float(self.beta @ active)
        sector = np.bincount(self.groups, weights=active)
        # Group 0 is unknown. Its industry component is always zero.
        load = np.r_[beta, self.styles.T @ active, sector[1:]]
        common = self.factors @ load
        te = np.sqrt(common @ common + self.specific @ (active * active))
        return te, abs(beta), np.abs(sector[1:]).max(initial=0.), np.abs(active).max()


def _fit_risk(ret, market, amount, member, industry):
    """Up to 60 trailing returns. Fit today's exposures to past return scenarios.

    Remove the market, then regress residuals on sector dummies and three
    styles. Retain factor covariance via the scaled scenario matrix, plus
    diagonal residual variance. Short histories receive a volatility floor.
    """
    n = len(member)
    groups = np.zeros(n, int)
    known = (industry >= 0) & member
    groups[known] = 1 + np.unique(industry[known], return_inverse=True)[1]
    if len(ret) < 2:
        return _Risk(np.ones(n), np.zeros((n, 3)), groups,
                     np.zeros((1, 4 + groups.max())), np.full(n, .25**2))

    market = market - market.mean()
    r = ret - ret.mean(axis=0)
    beta = np.ones(n)
    if market @ market > 1e-10:
        beta = np.clip((market @ r) / (market @ market), -1., 3.)
        beta[(ret != 0).sum(0) < 10] = 1.
    y = r - market[:, None] * beta
    styles = np.column_stack([_z(v, member) for v in (
        np.log1p(amount.mean(0)), ret[-20:].sum(0), ret[-20:].std(0))])
    x = styles.copy()
    if known.any():
        # Partial out the industry intercepts before fitting common slopes.
        counts = np.bincount(groups)[1:]
        means = np.zeros((len(counts), n))
        means[groups[known] - 1, known] = 1 / counts[groups[known] - 1]
        x[known] -= (means @ styles)[groups[known] - 1]
    slopes = (y @ x) @ np.linalg.inv(x.T @ x + np.eye(3))
    residual = y - slopes @ styles.T
    hist = [market[:, None], slopes]
    if known.any():
        sectors = residual @ means.T
        residual[:, known] -= sectors[:, groups[known] - 1]
        hist.append(sectors)
    scale = 252 / (len(ret) - 1)
    specific = np.maximum(.12**2, (residual**2).sum(0) * scale)
    specific[(ret != 0).sum(0) < 10] = .25**2
    return _Risk(beta, styles, groups, np.column_stack(hist) * np.sqrt(scale), specific)


def _repair(w, base, risk):
    """Restore name bounds/budget, then shrink active risk toward the benchmark."""
    a = np.clip(w - base, -NAME, NAME)
    pos, neg = a > 0, a < 0
    long, short = a[pos].sum(), -a[neg].sum()
    if long > short:
        a[pos] *= short / long
    elif short > long:
        a[neg] *= long / short
    te, beta, sector, _ = risk.exposures(a)
    return base + a / max(1., te / TE, beta / BETA, sector / INDUSTRY)


def _candidate(score, eligible, w, base, risk, buy, sell):
    """Box-constrained quadratic utility with an optional asymmetric L1 cost.

    The 3-session alpha scale is fixed at 15 bp per cross-sectional standard
    deviation. Use diagonal risk in the objective and full risk for constraints.
    The Lagrange multiplier of the budget is the root of a monotone function.
    """
    alpha = .0015 * _z(score, eligible)
    inv = (252 / (3 * 120)) / risk.specific
    lo = np.maximum(0., base - NAME)
    hi = np.where(eligible, base + NAME, 0.)
    # Neither a missing score nor an absent industry creates a new alpha bet.
    missing = ~np.isfinite(score) & eligible
    lo[missing] = hi[missing] = base[missing]
    center = base + inv * alpha
    # Asymmetric soft threshold around actual previous close holdings.
    plus, minus = center - inv * buy, center + inv * sell
    left = ((plus - hi) / inv).min()
    right = ((minus - lo) / inv).max()
    for _ in range(27):
        mid = (left + right) * .5
        shift = mid * inv
        target = np.clip(np.maximum(plus - shift, np.minimum(w, minus - shift)), lo, hi)
        if target.sum() > 1:
            left = mid
        else:
            right = mid
    return _repair(target, base, risk)


def _optimize(score, eligible, w, base, risk, buy, sell, initial):
    target = _candidate(score, eligible, w, base, risk, buy, sell)
    if initial or np.abs(target - w).sum() <= 2 * TURN:
        return target
    # Start the line search at a feasible repair of the drifted portfolio.
    # If repair alone exceeds the limit, prioritize risk and report the excess.
    anchor = _repair(np.where(eligible, w, 0.), base, risk)
    if np.abs(anchor - w).sum() >= 2 * TURN:
        return anchor
    step = target - anchor
    left, right = 0., 1.
    for _ in range(22):
        mid = .5 * (left + right)
        if np.abs(anchor + mid * step - w).sum() > 2 * TURN:
            right = mid
        else:
            left = mid
    return anchor + left * step


def _top(score, eligible, w, buffer):
    """Retain incumbents' shares. Split available cash among ordered entrants."""
    held = w > EPS
    ranked = np.argsort(-np.where(eligible & np.isfinite(score), score, -np.inf),
                        kind='stable')
    ranked = ranked[eligible[ranked] & np.isfinite(score[ranked])]
    rank = np.full(len(w), len(w) + 1)
    rank[ranked] = np.arange(len(ranked))
    keep = held & eligible
    forced = int(held.sum() - keep.sum())
    new = ranked[~held[ranked]]
    vacancies = TOP - keep.sum()
    weakest = np.flatnonzero(keep & (rank >= (BUFFER if buffer else TOP)))
    weakest = weakest[np.argsort(-rank[weakest], kind='stable')]
    for i, j in zip(weakest[:max(0, DROP - forced)], new[vacancies:]):
        if rank[j] >= rank[i]:
            break
        keep[i] = False
    entrants = new[:TOP - keep.sum()]
    target = np.where(keep, w, 0.)
    if len(entrants):
        target[entrants] = max(0., 1 - target.sum()) / len(entrants)
    return target, entrants


def _execute(w, target, prev, op, limit, entrants, buy, sell):
    """Auction fills cannot increase an order or add an unplanned name."""
    valid = np.isfinite(op) & (op > 0) & (prev > 0)
    ratio = np.divide(op, prev, out=np.ones(len(w)), where=valid)
    delta = target - w  # in previous-close notional = fixed shares times prev
    sale = (delta < -EPS) & valid & (ratio > 1 - limit + EPS)
    purchase = (delta > EPS) & valid & (ratio < 1 + limit - EPS)
    if entrants is not None:
        # A failed sale cancels excess entry orders, in precommitted order.
        slots = TOP - ((w > EPS) & ~sale).sum()
        purchase[entrants[slots:]] = False
    sold = float(-delta[sale] @ ratio[sale])
    wanted = float(delta[purchase] @ ratio[purchase])
    cash = max(0., 1 - w.sum()) + (1 - sell) * sold
    fraction = min(1., cash / (wanted * (1 + buy))) if wanted > 0 else 1.
    units = w.copy()
    units[sale] = target[sale]
    units[purchase] += fraction * delta[purchase]
    bought = fraction * wanted
    unfilled = int(((np.abs(delta) > EPS) & ~(sale | purchase)).sum())
    return (units, max(0., cash - bought * (1 + buy)), bought, sold, unfilled, fraction)


def run(m, scores, mode, buy=.0005, sell=.001):
    """Return daily P&L and post-close equity weights aligned to trading dates.

    'turnover' is actual two-sided notional / prior NAV. 'target_turnover'
    is half L1 of planned stock changes. Risk columns prefixed 'target_' and
    pred_te refer to submitted weights, 'close_' to actual closing holdings
    measured against the same signal-date risk model and benchmark weights.
    """
    if mode not in ('top', 'buffer', 'risk', 'cost', 'passive','socp') or not 0 <= min(buy, sell) <= max(buy, sell) < 1:
        raise ValueError('invalid strategy or rates')
    dates, codes = m['dates'], m['codes']
    scores = np.asarray(scores, float)
    if scores.shape != (len(dates), len(codes)) or np.any(np.diff(dates) <= 0):
        raise ValueError('expected dated scores on a strictly increasing calendar')
    signals = np.flatnonzero(np.isfinite(scores[:-1]).any(axis=1))
    if not signals.size:
        raise ValueError('no executable signal')
    start = signals[0]
    bench = np.asarray(m['bench'], float)
    if not (np.isfinite(bench) & (bench > 0)).all():
        raise ValueError('missing benchmark close')
    index_ret = bench[1:] / bench[:-1] - 1
    limit = np.array([.195 if c.startswith(('SZ30', 'SH688')) else .098 for c in codes])
    op, close = m['open'], m['close']
    # Missing close: use that session's valid open, otherwise carry last mark.
    marks = np.where(np.isfinite(close) & (close > 0), close,
                     np.where(np.isfinite(op) & (op > 0), op, np.nan))
    marks = pd.DataFrame(marks).ffill().fillna(0.).to_numpy()
    ret = np.divide(marks[1:], marks[:-1], out=np.ones_like(marks[1:]),
                    where=marks[:-1] > 0) - 1
    amount = np.where(np.isfinite(m['amount']), np.maximum(m['amount'], 0.), 0.)
    cache = m.setdefault('_portfolio_risk', {})
    weights = np.empty((len(dates) - start - 1, len(codes)))
    rows = []
    w = np.zeros(len(codes))
    for k, t in enumerate(range(start, len(dates) - 1)):
        member = m['member'][t].astype(bool)
        eligible = member & (marks[t] > 0)
        base = np.where(eligible, m['base'][t], 0.).astype(float)
        if not np.isfinite(base).all() or base.min() < -EPS or base.sum() <= 0:
            raise ValueError(f'invalid benchmark weights on {dates[t]}')
        base = np.maximum(base, 0.)
        base /= base.sum()
        if t not in cache:
            a = max(t - 60, 0)
            cache[t] = _fit_risk(ret[a:t], index_ret[a:t], amount[max(0,t-19):t+1],
                                 member, m['industry'][t])
        risk = cache[t]
        entrants = None
        if mode == 'passive':
            target = base
        elif mode == 'socp':
            from exact import solve
            target = solve(scores[t],eligible,w,base,risk,buy,sell,k==0)
        elif mode in ('top', 'buffer'):
            target, entrants = _top(scores[t], eligible, w, mode == 'buffer')
        else:
            cb, cs = (buy, sell) if mode == 'cost' else (0., 0.)
            target = _optimize(scores[t], eligible, w, base, risk, cb, cs, k == 0)
        planned = .5 * np.abs(target - w).sum()
        pred = risk.exposures(target - base)
        units, cash, bought, sold, blocked, fill = _execute(
            w, target, marks[t], op[t+1], limit, entrants, buy, sell)
        value = units * (1 + ret[t])
        nav = value.sum() + cash
        if not np.isfinite(nav) or nav <= 0:
            raise ValueError(f'invalid NAV on {dates[t+1]}')
        w = weights[k] = value / nav
        fee = bought * buy + sold * sell
        actual = risk.exposures(w - base)
        rows.append((int(dates[t+1]), nav - 1 + fee, nav - 1, index_ret[t],
                     bought + sold, fee, *pred, *actual, planned,
                     max(0., planned - TURN) if k else 0., blocked, fill,
                     int((w > EPS).sum()), cash/nav, w[~member].sum(), bought, sold))
    columns = ('date gross net benchmark turnover fee pred_te target_beta target_industry '
               'target_name close_te close_beta close_industry close_name target_turnover '
               'turnover_relaxation blocked_orders buy_fill holdings cash outside_weight '
               'bought sold').split()
    return pd.DataFrame(rows, columns=columns), weights
