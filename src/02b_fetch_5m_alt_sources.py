from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from common import (
    AMOUNTS,
    BAR_ENDS,
    MINUTE_COLUMNS,
    MINUTES,
    PRICES,
    RAW,
    normalized_instrument,
    read_minutes,
    write_minutes,
    write_parquet,
)

MISSING_151 = [
    "SH603392", "SH603501", "SH603893", "SH603986", "SH603993", "SH605117", "SH605499",
    "SH688008", "SH688009", "SH688012", "SH688036", "SH688041", "SH688047", "SH688072",
    "SH688082", "SH688111", "SH688126", "SH688169", "SH688187", "SH688223", "SH688256",
    "SH688271", "SH688303", "SH688396", "SH688472", "SH688506", "SH688521", "SH688981",
    "SZ000001", "SZ000002", "SZ000063", "SZ000100", "SZ000157", "SZ000166", "SZ000301",
    "SZ000333", "SZ000338", "SZ000408", "SZ000425", "SZ000538", "SZ000568", "SZ000596",
    "SZ000617", "SZ000625", "SZ000630", "SZ000651", "SZ000657", "SZ000661", "SZ000708",
    "SZ000725", "SZ000768", "SZ000776", "SZ000786", "SZ000792", "SZ000807", "SZ000858",
    "SZ000876", "SZ000895", "SZ000938", "SZ000963", "SZ000975", "SZ000977", "SZ000983",
    "SZ000988", "SZ000999", "SZ001280", "SZ001391", "SZ001965", "SZ001979", "SZ002001",
    "SZ002027", "SZ002028", "SZ002049", "SZ002050", "SZ002074", "SZ002142", "SZ002179",
    "SZ002202", "SZ002230", "SZ002236", "SZ002241", "SZ002252", "SZ002294", "SZ002304",
    "SZ002311", "SZ002352", "SZ002353", "SZ002371", "SZ002384", "SZ002415", "SZ002422",
    "SZ002459", "SZ002460", "SZ002463", "SZ002466", "SZ002475", "SZ002493", "SZ002532",
    "SZ002558", "SZ002594", "SZ002600", "SZ002601", "SZ002602", "SZ002625", "SZ002648",
    "SZ002709", "SZ002714", "SZ002736", "SZ002837", "SZ002916", "SZ002920", "SZ002938",
    "SZ003816", "SZ300014", "SZ300015", "SZ300033", "SZ300059", "SZ300122", "SZ300124",
    "SZ300251", "SZ300274", "SZ300308", "SZ300316", "SZ300347", "SZ300394", "SZ300408",
    "SZ300413", "SZ300418", "SZ300433", "SZ300442", "SZ300450", "SZ300476", "SZ300498",
    "SZ300502", "SZ300628", "SZ300661", "SZ300750", "SZ300759", "SZ300760", "SZ300782",
    "SZ300803", "SZ300832", "SZ300866", "SZ300896", "SZ300979", "SZ300999", "SZ301165",
    "SZ301236", "SZ301269", "SZ301308", "SZ302132",
]

HF_REPO = "neigezhu/china-a-share-1min-ohlcv"
HF_ENDPOINTS = [
    "https://huggingface.co",
    "https://hf-mirror.com",
]


def standardize_5m(df: pd.DataFrame, instrument: str) -> pd.DataFrame:
    out = df[MINUTE_COLUMNS].copy()
    out["instrument"] = normalized_instrument(instrument)
    out["date"] = out["date"].astype("string")
    out["time"] = out["time"].astype("string")
    out["instrument"] = out["instrument"].astype("string")
    for col in PRICES + AMOUNTS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    # Keep only valid 48-bar end timestamps (09:35..11:30, 13:05..15:00)
    out = out[out["time"].str.slice(8, 17).isin(BAR_ENDS)]
    out = out.drop_duplicates(["date", "time"]).sort_values(["date", "time"]).reset_index(drop=True)
    return out


def resample_1m_to_5m(df_1m: pd.DataFrame, instrument: str, start: str, end: str) -> pd.DataFrame:
    ts_col = "timestamp" if "timestamp" in df_1m.columns else "datetime"
    amt_col = next((c for c in ("amount", "turnover", "money") if c in df_1m.columns), None)
    if amt_col is None:
        raise ValueError(f"Missing amount/turnover column in {list(df_1m.columns)}")

    df = df_1m[[ts_col, "open", "high", "low", "close", "volume", amt_col]].copy()
    df[ts_col] = pd.to_datetime(df[ts_col]).dt.tz_localize(None)
    df = df[(df[ts_col] >= pd.Timestamp(start)) & (df[ts_col] < pd.Timestamp(end) + pd.Timedelta(days=1))]
    if df.empty:
        return pd.DataFrame(columns=MINUTE_COLUMNS)

    # Detect whether 1-min bars are start-labeled (contains 09:30) or end-labeled (contains 09:31, no 09:30)
    hhmm = df[ts_col].dt.strftime("%H:%M")
    has_0930 = (hhmm == "09:30").any()
    has_1500 = (hhmm == "15:00").any()

    # Map each 1-min timestamp to its 5-min bar end timestamp (09:35..11:30, 13:05..15:00)
    minutes_of_day = df[ts_col].dt.hour * 60 + df[ts_col].dt.minute
    if has_0930 and not has_1500:
        # Start-labeled: 09:30..09:34 -> 09:35; 13:00..13:04 -> 13:05
        am_mask = (minutes_of_day >= 570) & (minutes_of_day < 690)
        pm_mask = (minutes_of_day >= 780) & (minutes_of_day < 900)
        df = df[am_mask | pm_mask].copy()
        m = df[ts_col].dt.hour * 60 + df[ts_col].dt.minute
        bucket_end_min = ((m // 5) + 1) * 5
    else:
        # End-labeled (or includes 09:30 auction + 09:31..15:00):
        # 09:30 (if auction) + 09:31..09:35 -> 09:35; 13:00 (if any) + 13:01..13:05 -> 13:05
        am_mask = (minutes_of_day >= 570) & (minutes_of_day <= 690)
        pm_mask = (minutes_of_day >= 780) & (minutes_of_day <= 900)
        df = df[am_mask | pm_mask].copy()
        m = df[ts_col].dt.hour * 60 + df[ts_col].dt.minute
        bucket_end_min = np.where(
            m == 570, 575,
            np.where(m == 780, 785, ((m - 1) // 5 + 1) * 5)
        )

    day_str = df[ts_col].dt.strftime("%Y-%m-%d")
    day_compact = df[ts_col].dt.strftime("%Y%m%d")
    end_hh = (bucket_end_min // 60).astype(int)
    end_mm = (bucket_end_min % 60).astype(int)
    df["date"] = day_str
    df["time"] = day_compact + pd.Series(end_hh, index=df.index).map(lambda x: f"{x:02d}") + pd.Series(end_mm, index=df.index).map(lambda x: f"{x:02d}00000")

    df = df.sort_values(ts_col)
    agg = df.groupby(["date", "time"], sort=True, as_index=False).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        amount=(amt_col, "sum"),
    )
    agg["instrument"] = instrument
    return standardize_5m(agg, instrument)


def fetch_hf_one(instrument: str, start: str, end: str, endpoints: list[str], timeout: int = 60) -> pd.DataFrame:
    ex, sym = instrument[:2], instrument[2:]
    rel_path = f"data/stock_1m/{ex}/{sym}.parquet"
    last_err = None
    for base in endpoints:
        url = f"{base}/datasets/{HF_REPO}/resolve/main/{rel_path}"
        try:
            resp = requests.get(url, timeout=timeout, stream=True)
            resp.raise_for_status()
            with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if chunk:
                        tmp.write(chunk)
                tmp_path = Path(tmp.name)
            try:
                df_1m = pd.read_parquet(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)
            return resample_1m_to_5m(df_1m, instrument, start, end)
        except Exception as exc:
            last_err = f"{url} -> {exc}"
    raise RuntimeError(f"HF download failed for {instrument}: {last_err}")


def fetch_sina_one(instrument: str, start: str, end: str) -> pd.DataFrame:
    import akshare as ak

    sym = instrument.lower()
    df = ak.stock_zh_a_hist_min_sina(symbol=sym, period="5", adjust="")
    if df is None or df.empty:
        return pd.DataFrame(columns=MINUTE_COLUMNS)
    if "amount" not in df.columns:
        raise RuntimeError(f"Sina returned columns {list(df.columns)} without 'amount' for {instrument}")
    ts = pd.to_datetime(df["day"])
    df = df[(ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end) + pd.Timedelta(days=1))].copy()
    if df.empty:
        return pd.DataFrame(columns=MINUTE_COLUMNS)
    ts = pd.to_datetime(df["day"])
    df["date"] = ts.dt.strftime("%Y-%m-%d")
    df["time"] = ts.dt.strftime("%Y%m%d%H%M%S000")
    df["instrument"] = instrument
    return standardize_5m(df, instrument)


def fetch_gm_one(instrument: str, start: str, end: str) -> pd.DataFrame:
    from gm.api import ADJUST_NONE, history, set_serv_addr, set_token

    token = os.environ.get("GM_TOKEN")
    if not token:
        raise RuntimeError("Missing GM_TOKEN environment variable")
    serv_addr = os.environ.get("GM_SERV_ADDR", "127.0.0.1:7001")
    set_serv_addr(serv_addr)
    set_token(token)

    gm_sym = f"{'SHSE' if instrument.startswith('SH') else 'SZSE'}.{instrument[2:]}"
    df = history(
        symbol=gm_sym,
        frequency="300s",
        start_time=f"{start} 09:00:00",
        end_time=f"{end} 16:00:00",
        adjust=ADJUST_NONE,
        df=True,
    )
    if df is None or df.empty:
        return pd.DataFrame(columns=MINUTE_COLUMNS)
    ts = pd.to_datetime(df["eob"]).dt.tz_localize(None)
    df["date"] = ts.dt.strftime("%Y-%m-%d")
    df["time"] = ts.dt.strftime("%Y%m%d%H%M%S000")
    df["instrument"] = instrument
    return standardize_5m(df, instrument)


def fetch_tushare_one(instrument: str, start: str, end: str, pro) -> pd.DataFrame:
    ts_code = f"{instrument[2:]}.{instrument[:2]}"
    # Split into <= 120-day chunks to stay below 8000-row limit per call
    chunks = []
    cur = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    while cur <= end_ts:
        nxt = min(cur + pd.Timedelta(days=120), end_ts)
        part = pro.stk_mins(
            ts_code=ts_code,
            freq="5min",
            start_date=f"{cur.strftime('%Y-%m-%d')} 09:00:00",
            end_date=f"{nxt.strftime('%Y-%m-%d')} 16:00:00",
        )
        if part is not None and not part.empty:
            chunks.append(part)
        cur = nxt + pd.Timedelta(days=1)
        time.sleep(0.15)
    if not chunks:
        return pd.DataFrame(columns=MINUTE_COLUMNS)
    df = pd.concat(chunks, ignore_index=True)
    ts = pd.to_datetime(df["trade_time"])
    df["date"] = ts.dt.strftime("%Y-%m-%d")
    df["time"] = ts.dt.strftime("%Y%m%d%H%M%S000")
    df["instrument"] = instrument
    df = df.rename(columns={"vol": "volume"})
    return standardize_5m(df, instrument)


def fetch_baostock_one(instrument: str, start: str, end: str) -> pd.DataFrame:
    import baostock as bs

    bs_code = f"{instrument[:2].lower()}.{instrument[2:]}"
    rs = bs.query_history_k_data_plus(
        bs_code,
        "date,time,code,open,high,low,close,volume,amount",
        start_date=start,
        end_date=end,
        frequency="5",
        adjustflag="3",
    )
    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock {instrument} error {rs.error_code}: {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return pd.DataFrame(columns=MINUTE_COLUMNS)
    df = pd.DataFrame(rows, columns=rs.fields)
    df["instrument"] = instrument
    return standardize_5m(df, instrument)


def verify_against_baostock(instrument: str, verify_date: str, endpoints: list[str]) -> None:
    bao_path = MINUTES / f"{instrument}.parquet"
    if not bao_path.exists():
        raise FileNotFoundError(f"Baseline BaoStock file not found: {bao_path}")
    bao_df, _ = read_minutes(bao_path)
    bao_day = bao_df[bao_df["date"] == verify_date].sort_values("time").reset_index(drop=True)
    hf_day = fetch_hf_one(instrument, verify_date, verify_date, endpoints)

    print(f"[Verify {instrument} @ {verify_date}] BaoStock rows={len(bao_day)}, HF resampled rows={len(hf_day)}")
    merged = bao_day.merge(hf_day, on=["date", "time", "instrument"], suffixes=("_bao", "_hf"))
    print(f"Matched bars: {len(merged)} / 48")
    for col in PRICES + AMOUNTS:
        diff = (merged[f"{col}_bao"] - merged[f"{col}_hf"]).abs()
        rel = diff / merged[f"{col}_bao"].replace(0, np.nan)
        print(f"  {col:6s}: max_abs_diff={diff.max():.6f}, max_rel_diff={rel.max():.6%}")


def _filter_complete_days(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    counts = df.groupby("date")["time"].transform("count")
    return df[counts == 48].copy()


def merge_sources_into_baostock(sources: list[str], instruments: list[str]) -> None:
    merged_count = 0
    for inst in instruments:
        parts = []
        bao_path = MINUTES / f"{inst}.parquet"
        daily_meta: dict = {}
        if bao_path.exists():
            bao_df, daily_meta = read_minutes(bao_path)
            parts.append(bao_df)
        for src in sources:
            alt_path = RAW / "alt_5m" / src / f"{inst}.parquet"
            if not alt_path.exists():
                continue
            df = pd.read_parquet(alt_path)
            if src == "sina":
                # Drop partial leading day (e.g. 2026-10-13 with only 2 bars)
                df = _filter_complete_days(df)
            if not df.empty:
                parts.append(df)
        if not parts:
            continue
        combined = pd.concat(parts, ignore_index=True)
        combined = (
            combined.drop_duplicates(["date", "time"], keep="first")
            .sort_values(["date", "time"])
            .reset_index(drop=True)
        )
        # Populate daily metadata for newly added complete days so coverage_days() marks them complete
        day_counts = combined.groupby("date")["time"].count()
        close_1500 = (
            combined.loc[combined["time"].str.endswith("150000000")]
            .set_index("date")["close"]
            .to_dict()
        )
        for day, cnt in day_counts.items():
            day_str = str(day)
            if day_str not in daily_meta and cnt == len(BAR_ENDS):
                c_val = close_1500.get(day_str)
                daily_meta[day_str] = {
                    "trade_status": "1",
                    "daily_close": float(c_val) if c_val is not None and np.isfinite(c_val) else None,
                }
        write_minutes(combined, daily_meta, bao_path)
        merged_count += 1
    print(f"[MERGED ALL] Updated {merged_count} parquet files in {MINUTES} from sources={sources}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch 2026 A-share 5-min bars from multiple sources.")
    parser.add_argument("--source", choices=["hf", "sina", "gm", "tushare", "baostock"])
    parser.add_argument("--start", default="2026-01-05")
    parser.add_argument("--end", default="2026-11-27")
    parser.add_argument("--instrument", action="append", type=normalized_instrument)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--prefer-mirror", action="store_true", help="Try hf-mirror.com before huggingface.co")
    parser.add_argument("--verify-stock", type=normalized_instrument, help="Cross-check HF vs existing BaoStock parquet")
    parser.add_argument("--verify-date", default="2026-01-05")
    parser.add_argument("--merge-all", action="store_true", help="Merge existing alt_5m/{baostock,hf,sina} into data/raw/baostock_5m")
    parser.add_argument("--sleep", type=float, default=0.2)
    args = parser.parse_args()

    endpoints = list(reversed(HF_ENDPOINTS)) if args.prefer_mirror else list(HF_ENDPOINTS)

    if args.verify_stock:
        verify_against_baostock(args.verify_stock, args.verify_date, endpoints)
        return

    instruments = args.instrument if args.instrument else list(MISSING_151)
    if args.limit:
        instruments = instruments[:args.limit]

    if args.merge_all:
        # Priority order: existing baostock_5m > alt_5m/baostock > alt_5m/hf > alt_5m/sina
        merge_sources_into_baostock(["baostock", "gm", "tushare", "hf", "sina"], instruments)
        return

    if not args.source:
        parser.error("--source is required unless --verify-stock or --merge-all is set")

    out_dir = RAW / "alt_5m" / args.source
    out_dir.mkdir(parents=True, exist_ok=True)

    pro = None
    bs_module = None
    if args.source == "tushare":
        import tushare as ts

        token = os.environ.get("TUSHARE_TOKEN")
        if not token:
            raise RuntimeError("Missing TUSHARE_TOKEN environment variable")
        pro = ts.pro_api(token)
    elif args.source == "baostock":
        import baostock as bs

        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"BaoStock login failed: {lg.error_code} {lg.error_msg}")
        bs_module = bs

    ok, skipped, failed = 0, 0, []
    try:
        for idx, inst in enumerate(instruments, 1):
            out_path = out_dir / f"{inst}.parquet"
            if out_path.exists():
                skipped += 1
                continue
            try:
                if args.source == "hf":
                    df = fetch_hf_one(inst, args.start, args.end, endpoints)
                elif args.source == "sina":
                    df = fetch_sina_one(inst, args.start, args.end)
                elif args.source == "gm":
                    df = fetch_gm_one(inst, args.start, args.end)
                elif args.source == "baostock":
                    df = fetch_baostock_one(inst, args.start, args.end)
                else:
                    df = fetch_tushare_one(inst, args.start, args.end, pro)
                write_parquet(df, out_path)
                ok += 1
                print(f"[{idx}/{len(instruments)}] {inst}: {len(df)} bars ({df['date'].min() if len(df) else 'empty'} ~ {df['date'].max() if len(df) else 'empty'})")
            except Exception as exc:
                failed.append((inst, str(exc)))
                print(f"[{idx}/{len(instruments)}] FAILED {inst}: {exc}")
            if args.sleep > 0:
                time.sleep(args.sleep)
    finally:
        if bs_module is not None:
            bs_module.logout()

    print(f"Done ({args.source}): ok={ok}, skipped={skipped}, failed={len(failed)}")
    if failed:
        print("Failed list:", failed[:10])



if __name__ == "__main__":
    main()
