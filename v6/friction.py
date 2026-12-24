"""Single-stage V5 risk problem with directional window liquidity costs.

For buy/sell notional q in units of NAV the planning cost is
  q * (base fee + max(impact, hurdle)) + 5bp * q**2 * NAV / capacity.
The extra quadratic charge averages 5bp at the estimated capacity. All
coefficients are fixed scenarios. Only the unchanged execution engine books
fees, impact and minimum commissions on actual fills.
"""
import clarabel as cl
import numpy as np
import pandas as pd
import scipy.sparse as sp

NAME, SECTOR, BETA, STYLE, TURN, TE = .008, .015, .04, .20, .10, .06
BP = .0001
FEES = {'buy': 5 * BP, 'sell': 10 * BP}


def prepare(m, e):
    """Precompute trailing statistics, indexed by signal close t (inclusive)."""
    if any(not np.array_equal(m[k], e[k]) for k in ('dates', 'codes', 'member')):
        raise ValueError('inconsistent market and execution panels')
    if np.any(np.diff(m['dates']) <= 0):
        raise ValueError('dates must be strictly increasing')
    stats = {}
    for side in FEES:
        # buy = later 25 minutes, sell = opening 5 minutes. Missing windows
        # count as zero. No filter on membership at the future execution date.
        raw = e[side + '_amount']
        valid = np.where(np.isfinite(raw) & (raw > 0), raw, 0.)
        a = pd.DataFrame(valid).rolling(20, min_periods=1).median().to_numpy()
        positive = np.where(m['member'] & (a > 0), a, np.nan)
        mid = pd.DataFrame(positive).median(axis=1).to_numpy()[:, None]
        r = np.sqrt(mid / np.maximum(a, 1.)).clip(1 / 3, 3)
        r = np.where((a > 0) & np.isfinite(r), r, 3.)
        stats[side + '_hurdle'] = (2 + 3 * r) * BP
        stats[side + '_capacity'] = .05 * np.maximum(a, 1e6)
    return stats


def _cost(stats, side, t, idx, nav, impact):
    hurdle = stats[side + '_hurdle'][t, idx]
    capacity = stats[side + '_capacity'][t, idx]
    return FEES[side] + np.maximum(impact, hurdle), 5 * BP * nav / capacity


def _solve(a, idx, w, b, risk, turnover, buy, sell):
    """Use V5 variables x (active weights), u (absolute trades), f and slack."""
    n = len(idx)
    groups = risk.groups[idx]
    sectors = np.eye(risk.groups.max() + 1)[groups, 1:].T
    expo = np.vstack((risk.beta[idx], risk.styles[idx].T, sectors))
    k = len(expo)
    limits = np.r_[BETA, [STYLE] * 3, np.full(k - 4, SECTOR)]
    v, M = risk.specific[idx], risk.factors
    prior = w[idx] - b
    lo, hi = np.maximum(-b, -NAME), np.full(n, NAME)
    lo[~np.isfinite(a)] = hi[~np.isfinite(a)] = 0.

    # d = x - prior. Buy q+ = (u+d)/2, sell q- = (u-d)/2.
    # Both cost functions increase on q>=0, hence u=abs(d) at optimum.
    # Expand L*q + C*q^2 into Clarabel's (1/2) z' P z + c' z.
    lb, cb = buy
    ls, cs = sell
    diag, cross = (cb + cs) / 2, (cb - cs) / 2
    scale = 120 * 3 / 252
    P = sp.bmat([
        [sp.diags(scale * v + diag), sp.diags(cross), None, None],
        [None, sp.diags(diag), None, None],
        [None, None, sp.csc_matrix(scale * (M.T @ M)), None],
        [None, None, None, sp.csc_matrix((1, 1))]], format='csc')
    c = np.r_[-np.where(np.isfinite(a), a, 0.) + (lb - ls) / 2 - diag * prior,
              (lb + ls) / 2 - cross * prior, np.zeros(k), .1]

    size = 2 * n + k + 1
    I = sp.eye(size, format='csr')
    X, U, F, S = I[:n], I[n:2*n], I[2*n:-1], I[-1:]
    eq = [X.sum(axis=0), sp.csr_matrix(expo) @ X - F]
    ine = [X, -X, X - U, -X - U, F, -F, U.sum(axis=0) - S, -S]
    rhs = np.r_[hi, -lo, prior, -prior, limits, limits, turnover, 0.]
    soc = [sp.csr_matrix((1, size)), sp.diags(np.sqrt(v)) @ X, sp.csr_matrix(M) @ F]
    bound = np.r_[TE, np.zeros(n + M.shape[0])]
    A = sp.vstack([*eq, *ine, *soc], format='csc')
    bnd = np.r_[np.zeros(k + 1), rhs, bound]
    cones = [cl.ZeroConeT(k + 1), cl.NonnegativeConeT(len(rhs)),
             cl.SecondOrderConeT(len(bound))]
    cfg = cl.DefaultSettings()
    cfg.verbose = False
    cfg.max_threads = 1
    cfg.tol_gap_abs = cfg.tol_gap_rel = 2e-8
    sol = cl.DefaultSolver(sp.triu(P, format='csc'), c, A, bnd, cones, cfg).solve()
    if str(sol.status) not in ('Solved', 'AlmostSolved'):
        raise ArithmeticError(sol.status)
    y = np.zeros_like(w, dtype=float)
    y[idx] = np.maximum(0., b + sol.x[:n])
    y[y < 1e-8] = 0.
    return y / y.sum()


def target(alpha, eligible, w, base, risk, initial=False, *, stats, t, nav, impact=0.):
    """Plan a fully invested target from one row of three-session alpha."""
    if alpha.shape != (1, len(w)) or eligible.dtype != bool or not eligible.any():
        raise ValueError('expected one alpha row and a nonempty eligibility mask')
    if not (0 <= t < len(stats['buy_hurdle']) and np.isfinite(nav) and nav > 0
            and 0 <= impact < 1):
        raise ValueError('invalid time, NAV or impact')
    idx = np.flatnonzero(eligible)
    # Exits are mandatory, so their costs are constant but consume turnover.
    turnover = (2. if initial else 2 * TURN) - w[~eligible].sum()
    return _solve(alpha[0, idx], idx, w, base[idx], risk, turnover,
                  _cost(stats, 'buy', t, idx, nav, impact),
                  _cost(stats, 'sell', t, idx, nav, impact))


def _self_test():
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v5'))
    import optimize
    import simulation as sim

    assert (NAME, SECTOR, BETA, STYLE, TURN, TE) == (
        optimize.NAME, optimize.SECTOR, optimize.BETA, optimize.STYLE, optimize.TURN, optimize.TE)
    toy = dict(dates=np.arange(21), codes=np.arange(5), member=np.ones((21, 5), bool))
    toy['member'][:, -1] = False
    amount = np.tile([1e6, 9e6, 81e6, np.nan, 1e10], (21, 1))
    data = dict(toy, buy_amount=amount, sell_amount=amount[:, ::-1])
    st = prepare(toy, data)
    idx = np.arange(4)
    l, q = _cost(st, 'buy', 20, idx, 1e7, 0.)
    np.testing.assert_allclose(l / BP, [16, 10, 8, 16])
    np.testing.assert_allclose(q * st['buy_capacity'][20, idx] / 1e7, 5 * BP)
    np.testing.assert_allclose(_cost(st, 'buy', 20, idx, 1e7, 5*BP)[0] / BP, [16, 10, 10, 16])
    np.testing.assert_allclose(_cost(st, 'sell', 20, idx, 1e7, 0.)[0] / BP, [13, 21, 15, 21])
    assert np.allclose(_cost(st, 'buy', 20, idx, 1e8, 0.)[1], 10*q)

    # Two stocks with active positions (+z, -z). Choose the alpha spread
    # from the derivative of the original directional cost at z = 0.005.
    risk = SimpleNamespace(beta=np.ones(2), groups=np.zeros(2, int), specific=np.full(2, .04),
                           factors=np.zeros((1, 4)), styles=np.zeros((2, 3)))
    b = np.array([.5, .5])
    w = b + [.001, -.001]
    buy = (np.array([.001, .002]), np.array([.03, .04]))
    sell = (np.array([.0025, .0015]), np.array([.08, .06]))
    for i, j in ((0, 1), (1, 0)):
        z = .005
        trade = z - (w[i] - b[i])
        spread = (2 * (120 * 3 / 252) * .04 * z + buy[0][i] + sell[0][j]
                  + 2 * (buy[1][i] + sell[1][j]) * trade)
        alpha = np.zeros(2)
        alpha[i] = spread
        y = _solve(alpha, np.arange(2), w, b, risk, 2*TURN, buy, sell)
        # V5 controls the absolute objective gap, not the weight error.
        np.testing.assert_allclose(y[i] - b[i], z, atol=1e-5, rtol=0.)  # 0.1 bp of NAV

    m, e = sim.inputs()
    t = int(np.searchsorted(m['dates'], 20240102))
    stats = prepare(m, e)
    sub = dict(dates=m['dates'][:t+1], codes=m['codes'], member=m['member'][:t+1])
    cut = prepare(sub, dict(sub, **{k: e[k][:t+1] for k in ('buy_amount', 'sell_amount')}))
    for key in stats:
        np.testing.assert_array_equal(stats[key][:t+1], cut[key])
    for side in FEES:
        med = np.median(e[side + '_amount'][t-19:t+1], axis=0)
        np.testing.assert_allclose(stats[side + '_capacity'][t], .05 * np.maximum(med, 1e6))

    rng = np.random.default_rng(6)
    for i, (nav, impact) in enumerate([(1e7, 0.), (1e7, .0005), (1e8, 0.), (5e8, .0005)]):
        s = t + i
        b, risk = m['base'][s], sim.risk_at(m, s)
        eligible = m['member'][s] & (m['mark'][s] > 0)
        idx = np.flatnonzero(eligible)
        w = np.zeros_like(b) if i == 0 else b.copy()
        alpha = rng.normal(0., .0015, (1, len(b)))
        alpha[0, idx[0]] = np.nan
        args = alpha, eligible, w, b, risk, i == 0
        y = target(*args, stats=stats, t=s, nav=nav, impact=impact)
        assert np.isclose(y.sum(), 1.) and y.min() >= 0 and np.all(y[~eligible] == 0.)
        assert abs(y[idx[0]] - b[idx[0]]) < 1e-7
        assert np.all(np.array(risk.exposures(y-b)) <= [.060003, .040003, .015003, .008003])
        assert np.max(abs((y-b) @ risk.styles)) <= .200003
        assert not i or abs(y-w).sum() <= 2*TURN + 1e-6
        # Disable adaptive costs to test equivalence to V5's fixed hurdle.
        fixed = _solve(alpha[0, idx], idx, w, b[idx], risk, 2. if not i else 2*TURN,
                       (np.full(len(idx), .001), np.zeros(len(idx))),
                       (np.full(len(idx), .0015), np.zeros(len(idx))))
        v5 = optimize.target(*args, buy=.001, sell=.0015)
        np.testing.assert_allclose(fixed, v5, atol=2e-6, rtol=0.)
        print(m['dates'][s], 'nav', nav, 'impact', impact,
              'TE', round(risk.exposures(y-b)[0], 6), 'max fixed diff', np.max(abs(fixed-v5)))
    print('PASS: side costs, stress, capacity, prefix, V5 equivalence and portfolio constraints')


if __name__ == '__main__':
    _self_test()
