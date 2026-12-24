from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
QLIB = RAW / "qlib_cn_data"
MEMBERS = RAW / "hs300_members.parquet"
MINUTES = RAW / "baostock_5m"
DEFAULT_CONFIG = ROOT / "configs" / "exp_config.yaml"

# BaoStock labels its five-minute bars by the end of the interval.
BAR_ENDS = frozenset(
    f"{minute // 60:02d}{minute % 60:02d}00000"
    for start in (9 * 60 + 30, 13 * 60)
    for minute in range(start + 5, start + 121, 5)
)
PRICES = ["open", "high", "low", "close"]
AMOUNTS = ["volume", "amount"]
MINUTE_COLUMNS = ["date", "time", "instrument", *PRICES, *AMOUNTS]
DAILY_KEY = b"baostock_unadjusted_daily_v1"
MEMBER_KEY = b"csi300_trading_dates_v1"


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return config


def default_dates(config: dict) -> tuple[str, str]:
    return tuple(str(date.fromisoformat(str(d))) for d in (
        config["periods"]["train"][0], config["periods"]["test"][1],
    ))


def normalized_instrument(value: str) -> str:
    value = value.strip().upper().replace(".", "")
    if not re.fullmatch(r"(SH|SZ)[0-9]{6}", value):
        raise ValueError(f"unrecognized stock code: {value}")
    return value


def bao_code(instrument: str) -> str:
    return f"{instrument[:2].lower()}.{instrument[2:]}"


def add_selection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--members", type=Path, default=MEMBERS)
    parser.add_argument("--minute-dir", type=Path, default=MINUTES)
    parser.add_argument("--start", help="first signal date, YYYY-MM-DD")
    parser.add_argument("--end", help="last signal date, YYYY-MM-DD")
    parser.add_argument("--instrument", action="append", type=normalized_instrument,
                        help="repeat to run a small, explicit stock sample")
    parser.add_argument("--limit", type=int, help="select the first N codes in sorted order")


def selected_members(args: argparse.Namespace, config: dict) -> pd.DataFrame:
    start, end = default_dates(config)
    start = str(date.fromisoformat(args.start)) if args.start else start
    end = str(date.fromisoformat(args.end)) if args.end else end
    if start > end:
        raise ValueError("start is later than end")
    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")
    table = pd.read_parquet(args.members, columns=["date", "instrument"])
    table["date"] = table["date"].astype(str)
    table = table.loc[table["date"].between(start, end)]
    if args.instrument:
        missing = sorted(set(args.instrument) - set(table["instrument"]))
        if missing:
            raise ValueError(f"no indexed dates in selected interval: {', '.join(missing)}")
        table = table.loc[table["instrument"].isin(args.instrument)]
    if args.limit is not None:
        table = table.loc[table["instrument"].isin(sorted(table["instrument"].unique())[:args.limit])]
    if table.empty or table.duplicated(["date", "instrument"]).any():
        raise ValueError("member selection is empty or contains duplicate instrument-date keys")
    return table.sort_values(["instrument", "date"])


def _staging_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        return Path(handle.name)


def write_parquet(frame: pd.DataFrame, path: Path, metadata: dict[bytes, bytes] | None = None) -> None:
    tmp = _staging_file(path)
    try:
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if metadata:
            table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata})
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(value: dict, path: Path) -> None:
    tmp = _staging_file(path)
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def minute_frame(rows: list[list[str]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=MINUTE_COLUMNS)
    frame["instrument"] = frame["instrument"].map(normalized_instrument)
    for key in PRICES + AMOUNTS:
        frame[key] = pd.to_numeric(frame[key], errors="coerce").astype("float64")
    return frame.astype({"date": "string", "time": "string", "instrument": "string"})


def read_minutes(path: Path) -> tuple[pd.DataFrame, dict]:
    if not path.exists():
        return minute_frame([]), {}
    parquet = pq.ParquetFile(path)
    metadata = parquet.schema_arrow.metadata or {}
    if DAILY_KEY not in metadata:
        raise ValueError(f"expected the BaoStock cache format: {path}")
    return parquet.read().to_pandas(), json.loads(metadata[DAILY_KEY])


def write_minutes(bars: pd.DataFrame, daily: dict, path: Path) -> None:
    payload = json.dumps(daily, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    write_parquet(bars.sort_values(["date", "time"]), path, {DAILY_KEY: payload})


def coverage_days(bars: pd.DataFrame, daily: dict, dates) -> list[dict]:
    counts = bars.groupby("date").size().to_dict()
    valid = bars.loc[
        bars["time"].str[:8].eq(bars["date"].str.replace("-", "", regex=False))
        & bars["time"].str[8:].isin(BAR_ENDS)
        & np.isfinite(bars[PRICES + AMOUNTS]).all(axis=1)
        & (bars[PRICES] > 0).all(axis=1)
        & (bars[AMOUNTS] >= 0).all(axis=1)
    ]
    distinct = valid.drop_duplicates(["date", "time"])
    slots = distinct.groupby("date").size().to_dict()
    tail = distinct.assign(slot=distinct["time"].str[8:])
    anchor_counts = tail.loc[tail["slot"].isin(["143000000", "150000000"])].groupby("date").size().to_dict()
    closes = tail.loc[tail["slot"].eq("150000000")].set_index("date")["close"].to_dict()
    days = []
    for day in dates:
        info = daily.get(day, {})
        daily_status = info.get("trade_status")
        raw_count, valid_count = counts.get(day, 0), slots.get(day, 0)
        if daily_status == "0":
            flag = "suspended"
        elif daily_status != "1":
            flag = "missing_daily_status"
        elif raw_count == valid_count == len(BAR_ENDS):
            flag = "complete"
        else:
            flag = "incomplete_minute" if raw_count else "missing_minute"
        minute_close, daily_close = closes.get(day), info.get("daily_close")
        close_gap = None
        if minute_close is not None and daily_close is not None and math.isfinite(daily_close) and daily_close > 0:
            close_gap = (minute_close / daily_close - 1) * 10000
        days.append(dict(date=day, status=flag, raw_bars=raw_count, valid_bars=valid_count,
                         tail_anchors=anchor_counts.get(day, 0) == 2,
                         minute_close=minute_close, daily_close=daily_close,
                         close_gap_bps=close_gap))
    return days
