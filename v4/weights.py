"""Lagged ETF proxy for CSI 300. No official index weights used in this estimate."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v4"
CACHE = DATA / "weights_raw"
QLIB = ROOT / "data/raw/qlib_cn_data"


def price_factors(dates, codes):
    cal = pd.Index((QLIB / "calendars/day.txt").read_text().splitlines())
    positions = cal.get_indexer(dates)
    assert (positions >= 0).all()
    factors = np.full((len(dates), len(codes)), np.nan)
    for j, code in enumerate(codes):
        x = np.fromfile(QLIB / "features" / code.lower() / "factor.day.bin", dtype="<f4")
        offset = positions - int(x[0])
        valid = (offset >= 0) & (offset < len(x) - 1)
        factors[valid, j] = x[1 + offset[valid]]
    return pd.DataFrame(factors).ffill().to_numpy()


def aligned(table, codes, field):
    return table.set_index("code")[field].reindex(codes.str[2:]).fillna(0).to_numpy(float)


def build():
    m = np.load(DATA / "market.npz")
    dates = pd.Index(pd.to_datetime(m["dates"].astype(str)).strftime("%Y-%m-%d"))
    codes = pd.Index(m["codes"].astype(str))
    member = m["member"].astype(bool)
    price = pd.DataFrame(m["close"]).ffill().to_numpy(float)
    factor = price_factors(dates, codes)
    raw = np.round(price / factor, 2)
    holdings, baskets, industry = {}, {}, {}
    for f in sorted(CACHE.glob("holdings_*.csv")):
        x = pd.read_csv(f, dtype={"code": str})
        pub, end = x.published.iloc[0], x.period_end.iloc[0]
        t = dates.searchsorted(end, side="right") - 1
        assert x.published.nunique() == x.period_end.nunique() == 1 and end < pub
        assert x.code.is_unique and set(x.iloc[:300].code) == set(codes[member[t]].str[2:])
        assert (x["rank"].to_numpy() == np.arange(1, len(x) + 1)).all()
        mv = aligned(x.iloc[:300], codes, "market_value")
        holdings[pub] = (end, np.divide(mv, price[t], out=np.zeros_like(mv), where=price[t] > 0))
    for f in sorted(CACHE.glob("pcf_*.csv")):
        x = pd.read_csv(f, dtype={"C_STOCKCODE": str}).rename(columns={"C_STOCKCODE": "code"})
        day = f.stem[-10:]
        assert x.D_TRADINGDAY.str[:10].eq(day).all() and x.code.is_unique
        t = dates.get_loc(day)
        mv = aligned(x, codes, "L_NUMBER") * np.nan_to_num(raw[t])
        baskets[day] = np.divide(mv, price[t], out=np.zeros_like(mv), where=price[t] > 0)
    for f in sorted(CACHE.glob("industry_*.csv")):
        x = pd.read_csv(f)
        day = f.stem[-10:]
        assert x.updateDate.max() <= day and x.updateDate.nunique() == 1
        # Use the quarter-end query date or later, always after the vendor's data date.
        industry[day] = (x.updateDate.iloc[0], x.set_index("instrument").industry.reindex(codes))
    assert len(holdings) == 7 and len(industry) == 12 and len(baskets) == 78
    rows, audit = [], []
    for t in np.flatnonzero((dates >= "2023-12-29") & (dates <= "2026-11-27")):
        day, prev = dates[t], dates[t - 1]
        pub = max(d for d in holdings if d < day)
        pcf = max(d for d in baskets if d < day)
        query = max(d for d in industry if d <= day and industry[d][0] < day)
        end, units = holdings[pub]
        update, sector = industry[query]
        mask = member[t]
        assert mask.sum() == 300 and end < pub < day and pcf < day and update < day
        marked = np.nan_to_num(price[t - 1])
        report = units * marked * mask
        basket = baskets[pcf] * marked
        assert report.sum() > 0 and basket.sum() > 0
        # Preserve the ETF basket's share for new members. Only rescale the common holdings.
        extra = (report == 0) & mask
        supplement = (basket / basket.sum()) * extra
        weight = report / report.sum() * (1 - supplement.sum()) + supplement
        assert np.isfinite(weight).all() and (weight >= 0).all() and abs(weight.sum() - 1) < 1e-10
        rows.append(pd.DataFrame(dict(date=day, instrument=codes[mask], weight=weight[mask],
                                      industry=sector.to_numpy()[mask])))
        audit.append(dict(date=day, price_date=prev, period_end=end, published=pub, pcf=pcf,
                          industry_query=query, industry_update=update, report_names=int((report > 0).sum()),
                          pcf_names=int((supplement > 0).sum()), pcf_weight=float(supplement.sum()),
                          zero_names=int((weight[mask] == 0).sum()), missing_industry=int(sector[mask].isna().sum())))
    out = pd.concat(rows, ignore_index=True)
    diag = pd.DataFrame(audit)
    assert not out.duplicated(["date", "instrument"]).any()
    assert out.groupby("date").size().eq(300).all()
    out.to_csv(DATA / "weights.csv", index=False, float_format="%.14f")
    diag.to_csv(DATA / "weights_audit.csv", index=False)
    print(out.groupby(out.date.str[:4]).weight.agg(["size", "min", "max"]))
    print(diag.describe().T)
    print(out[out.industry.isna()].groupby("instrument").size())
    print(diag[diag.zero_names > 0].tail())


if __name__ == "__main__":
    build()
