"""Score one locked sample of unseen paired returns. Does not generate trades or fetch data."""
import argparse
import sys
import numpy as np
import pandas as pd
from base7 import ROOT
sys.path.insert(0,str(ROOT/'v4'))
from analysis import holm, test

FREEZE=20261212
COUNT=252
COLS=['candidate_net','candidate_passive','v6_net','v6_passive']


def score(frame,calendar):
    if not {'date',*COLS}.issubset(frame.columns) or 'date' not in calendar:
        raise ValueError('Expected date and four aligned account return columns')
    dates=calendar.date.astype(str)
    actual=frame.date.astype(str)
    for x in (dates,actual):
        if not x.str.fullmatch('[0-9]{8}').all() or not x.is_unique or not x.is_monotonic_increasing:
            raise ValueError('Dates must be unique, increasing and formatted YYYYMMDD')
        parsed=pd.to_datetime(x,format='%Y%m%d',errors='raise')
        if (parsed.dt.day_of_week>=5).any():
            raise ValueError('Unexpected weekend')
    expected=dates[dates.astype('int64')>FREEZE].iloc[:COUNT]
    if len(expected)!=COUNT or not np.array_equal(expected,actual):
        raise ValueError('Need exactly the first 252 sessions after the freeze, aligned to exchange calendar')
    r=frame[COLS].astype(float)
    if not np.isfinite(r).all().all() or (r<=-1).any().any():
        raise ValueError('Missing or invalid daily net return')
    candidate=r.candidate_net-r.candidate_passive
    early=r.v6_net-r.v6_passive
    out=holm(pd.DataFrame([dict(base=k,**test(candidate,b,252))
        for k,b in [('passive',0.),('V6_early',early)]]))
    out['passed']=(out.holm<.05)&(out.low>0)&(out.boot_low>0)
    return out


def selftest():
    # Synthetic data only test the input contract. No observations are persisted.
    cal=pd.DataFrame({'date':pd.bdate_range('2026-12-14',periods=COUNT).strftime('%Y%m%d')})
    x=cal.copy()
    x[COLS]=np.random.default_rng(14).normal(0,.001,(COUNT,4))
    y=score(x,cal)
    assert y.n.eq(COUNT).all() and len(y)==2 and np.isfinite(y.p).all()
    for bad in [x.iloc[1:],x.iloc[::-1],x.assign(candidate_net=np.nan),
                x.assign(date=x.date.iloc[0]),x.assign(date=x.date.replace(x.date[0],'20261127'))]:
        try:
            score(bad,cal)
        except ValueError:
            continue
        raise AssertionError('invalid input accepted')
    print('PASS: synthetic forward input tests only, no forward performance measured')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--calendar')
    parser.add_argument('--returns')
    opt=parser.parse_args()
    if opt.self_test:
        selftest()
    elif opt.calendar and opt.returns:
        result=score(pd.read_csv(opt.returns),pd.read_csv(opt.calendar))
        print(result.to_string(index=False))
        print('Both comparisons passed:',bool(result.passed.all()))
    else:
        parser.error('Provide --self-test or both --returns and --calendar')
