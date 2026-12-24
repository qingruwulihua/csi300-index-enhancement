"""Quarterly historical CSRC industry observations from BaoStock, as queried by date."""
from pathlib import Path
import time

import baostock as bs
import baostock.common.contants as constants
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/v4/weights_raw"


def fetch():
    CACHE.mkdir(exist_ok=True, parents=True)
    members = pd.read_parquet(ROOT / "data/raw/hs300_members_v2.parquet")
    dates = pd.to_datetime(members.date.drop_duplicates().sort_values())
    queries = dates.groupby(dates.dt.to_period("Q")).max().dt.strftime("%Y-%m-%d")
    queries = [d for d in queries if "2023-12" <= d <= "2026-09-30"]
    # The server returns the whole requested period snapshot in one page.
    constants.BAOSTOCK_PER_PAGE_COUNT = 6000
    for date in queries:
        dest = CACHE / f"industry_{date}.csv"
        if dest.exists():
            continue
        for attempt in range(3):
            try:
                assert bs.login().error_code == "0"
                response = bs.query_stock_industry(date=date)
                if response.error_code != "0":
                    raise ValueError(response.error_msg)
                rows = []
                while response.next():
                    rows.append(response.get_row_data())
                frame = pd.DataFrame(rows, columns=response.fields)
                assert len(frame) > 5000 and frame.updateDate.max() <= date
                assert not frame.code.duplicated().any()
                frame["instrument"] = frame.code.str.upper().str.replace(".", "", regex=False)
                frame = frame[frame.instrument.isin(members.instrument.unique())]
                frame[["updateDate", "instrument", "industry", "industryClassification"]].to_csv(dest, index=False)
                print(date, len(frame), frame.updateDate.unique(), flush=True)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)
            finally:
                bs.logout()


if __name__ == "__main__":
    fetch()
