"""Cache public E Fund CSI 300 ETF basket snapshots. These are not official index weights."""
from pathlib import Path
import time

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/v4/weights_raw"
URL = "https://api.efunds.com.cn/xcowch/front/etffund/stocklist"
FUND = "510310"


def snapshots(members):
    active = members.assign(active=True).pivot(index="date",columns="instrument",values="active").notna()
    dates = pd.to_datetime(active.index)
    # First and second half of each month plus membership transitions.
    sampled = active.index.to_series().groupby([dates.year, dates.month, dates.day >= 16]).first()
    changes = active.index[(active != active.shift()).any(axis=1)]
    return sorted({d for d in [*sampled, *changes, "2023-12-28", "2023-12-29"] if "2023-12-28" <= d < active.index.max()})


def fetch():
    CACHE.mkdir(exist_ok=True, parents=True)
    members = pd.read_parquet(ROOT / "data/raw/hs300_members_v2.parquet")
    with requests.Session() as s:
        s.headers["Referer"] = f"https://www.efunds.com.cn/fund/{FUND}.shtml"
        for date in snapshots(members):
            dest = CACHE / f"pcf_{date}.csv"
            if dest.exists():
                continue
            for attempt in range(3):
                try:
                    r = s.get(URL, params={"fundCode": FUND, "tDate": date, "listType": "1"}, timeout=15)
                    r.raise_for_status()
                    body = r.json()
                    assert body["status"] == 1
                    x = pd.DataFrame(body["data"])
                    assert x.D_TRADINGDAY.str[:10].eq(date).all() and x.C_FUNDID.eq(FUND).all()
                    assert x.C_STOCKCODE.is_unique and len(x) >= 290 and x.L_NUMBER.ge(0).all()
                    fields = ["D_TRADINGDAY", "C_FUNDID", "C_STOCKCODE", "L_NUMBER", "F_TDJE", "C_TDBZName"]
                    x[fields].to_csv(dest, index=False)
                    print(date, len(x), (x.L_NUMBER == 0).sum(), flush=True)
                    time.sleep(.3)
                    break
                except Exception as exc:
                    print(date, type(exc).__name__, flush=True)
                    if attempt == 2:
                        raise
                    time.sleep(2)


if __name__ == "__main__":
    fetch()
