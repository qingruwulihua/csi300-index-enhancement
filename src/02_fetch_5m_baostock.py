from __future__ import annotations

import argparse
import atexit
import fcntl
import json
import math
import signal
import socket
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

import baostock as bs
import pandas as pd
from baostock.common import context as bao_context

from common import (
    add_selection_arguments, bao_code, coverage_days, load_config,
    minute_frame, read_minutes, selected_members, write_minutes,
)

DONE = {"complete", "suspended"}
_WORKER_CLIENT: BaoStock | None = None


class FetchError(RuntimeError):
    pass


@contextmanager
def query_deadline(seconds: int):
    def expire(_signum, _frame):
        raise TimeoutError(f"BaoStock query exceeded {seconds} seconds")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


class BaoStock:
    def __init__(self, timeout: int):
        self.timeout = timeout
        self.connected = False

    def disconnect(self) -> None:
        # The pinned SDK holds one process-wide socket. Discard unread bytes
        # after a failed query before opening another connection.
        connection = getattr(bao_context, "default_socket", None)
        if connection is not None:
            connection.close()
            bao_context.default_socket = None
        self.connected = False

    def close(self) -> None:
        if self.connected:
            try:
                with query_deadline(5):
                    bs.logout()
            except (TimeoutError, OSError, ValueError, IndexError):
                pass
        self.disconnect()

    def query(self, instrument: str, start: str, end: str, frequency: str, fields: str) -> list[list[str]]:
        try:
            with query_deadline(self.timeout):
                if not self.connected:
                    status = bs.login()
                    if status.error_code != "0":
                        raise FetchError(f"login {status.error_code}: {status.error_msg}")
                    self.connected = True
                rows = []
                result = bs.query_history_k_data_plus(
                    bao_code(instrument), fields, start_date=start, end_date=end,
                    frequency=frequency, adjustflag="3",
                )
                while result.error_code == "0" and result.next():
                    rows.append(result.get_row_data())
                if result.error_code != "0":
                    raise FetchError(f"{result.error_code}: {result.error_msg}")
        except (FetchError, TimeoutError, OSError, ValueError, IndexError) as error:
            self.disconnect()
            raise FetchError(f"{instrument} {frequency} {start}–{end}: {error}") from error
        return rows


def windows(dates: list[str], half_month: bool = False) -> list[list[str]]:
    groups = {}
    for day in dates:
        current = date.fromisoformat(day)
        key = ((current.year, current.month, int(current.day > 15))
               if half_month else (current.year, (current.month - 1) // 6))
        groups.setdefault(key, []).append(day)
    return list(groups.values())


def parse_daily(rows: list[list[str]], instrument: str, wanted: set[str]) -> dict:
    daily = {}
    for day, code, close, status in rows:
        if code != bao_code(instrument):
            raise FetchError(f"daily response for {instrument} contained {code}")
        if day not in wanted:
            continue
        if day in daily:
            raise FetchError(f"duplicate daily response for {instrument} {day}")
        try:
            price = float(close)
        except ValueError:
            price = None
        if price is not None and not math.isfinite(price):
            price = None
        daily[day] = {"trade_status": status, "daily_close": price}
    return daily


def remaining_days(bars: pd.DataFrame, daily: dict, dates: list[str]) -> list[str]:
    subset = bars.loc[bars["date"].isin(dates)]
    return [row["date"] for row in coverage_days(subset, daily, dates) if row["status"] not in DONE]


def build_attempt_event(
    instrument: str, dates: list[str], pending: list[str], error: str | None, elapsed: float,
) -> dict:
    return dict(
        at=datetime.now(timezone.utc).isoformat(),
        instrument=instrument,
        start=dates[0],
        end=dates[-1],
        requested=len(dates),
        completed=len(dates) - len(pending),
        pending=pending,
        error=error,
        seconds=round(elapsed, 2),
    )


def attempt(client: BaoStock, instrument: str, dates: list[str], bars: pd.DataFrame, daily: dict):
    wanted = set(dates)
    lo, hi = dates[0], dates[-1]
    new_daily = parse_daily(client.query(instrument, lo, hi, "d", "date,code,close,tradestatus"),
                            instrument, wanted)
    minute_rows = client.query(instrument, lo, hi, "5", "date,time,code,open,high,low,close,volume,amount")
    incoming = minute_frame(minute_rows)
    if not incoming["instrument"].eq(instrument).all():
        raise FetchError(f"minute response contained another instrument: {instrument}")
    incoming = incoming.loc[incoming["date"].isin(dates)]
    old_counts = bars.loc[bars["date"].isin(dates)].groupby("date").size().to_dict()
    # Replace only pending dates with at least as many returned bars as the
    # previous attempt. Keep verified dates outside this request immutable.
    keep_dates = {day for day, n in incoming.groupby("date").size().items() if n >= old_counts.get(day, 0)}
    result = pd.concat([bars.loc[~bars["date"].isin(keep_dates)],
                        incoming.loc[incoming["date"].isin(keep_dates)]], ignore_index=True)
    return result, {**daily, **new_daily}


def fetch_stock(
    client: BaoStock, minute_dir: Path, retries: int, instrument: str, dates: list[str],
) -> tuple[dict, list[dict]]:
    path = minute_dir / f"{instrument}.parquet"
    bars, daily = read_minutes(path)
    pending = remaining_days(bars, daily, dates)
    if not pending:
        return dict(instrument=instrument, requested=len(dates), pending=0, calls=0), []

    calls = 0
    events: list[dict] = []

    def probe(batch: list[str]) -> list[str]:
        nonlocal bars, daily, calls
        calls += 1
        began = time.monotonic()
        try:
            bars, daily = attempt(client, instrument, batch, bars, daily)
        except (FetchError, ValueError) as error:
            client.disconnect()
            events.append(build_attempt_event(instrument, batch, batch, str(error), time.monotonic() - began))
            print(f"  {instrument} {batch[0]}–{batch[-1]}: {error}", flush=True)
            return batch
        if len(bars) or daily:
            write_minutes(bars, daily, path)
        leftover = remaining_days(bars, daily, batch)
        if leftover:
            client.disconnect()
        events.append(build_attempt_event(instrument, batch, leftover, None, time.monotonic() - began))
        return leftover

    for block in windows(pending):
        first = probe(block)
        if first and len(first) == len(block):
            client.disconnect()
            time.sleep(2)
            first = probe(block)
        for short_block in windows(first, half_month=True):
            for number in range(retries):
                if number:
                    client.disconnect()
                    time.sleep(number)
                short_block = probe(short_block)
                if not short_block:
                    break
    still_pending = remaining_days(bars, daily, dates)
    return dict(instrument=instrument, requested=len(dates), pending=len(still_pending), calls=calls), events


def _close_worker() -> None:
    global _WORKER_CLIENT
    if _WORKER_CLIENT is not None:
        _WORKER_CLIENT.close()
        _WORKER_CLIENT = None


def _init_worker(timeout: int) -> None:
    global _WORKER_CLIENT
    socket.setdefaulttimeout(min(timeout, 15))
    _WORKER_CLIENT = BaoStock(timeout)
    atexit.register(_close_worker)


def run_stock_worker(task: tuple[str, list[str], str, int]) -> tuple[dict, list[dict]]:
    instrument, dates, minute_dir_str, retries = task
    if _WORKER_CLIENT is None:
        raise RuntimeError("worker BaoStock client is not initialized")
    return fetch_stock(_WORKER_CLIENT, Path(minute_dir_str), retries, instrument, dates)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and checkpoint unadjusted BaoStock five-minute bars.")
    add_selection_arguments(parser)
    parser.add_argument("--timeout", type=int, default=45, help="per API call, seconds")
    parser.add_argument("--retries", type=int, default=2, help="attempts per short fallback window")
    parser.add_argument("--workers", type=int, default=4, help="number of concurrent BaoStock worker processes")
    args = parser.parse_args()
    if args.timeout < 1 or args.retries < 1 or args.workers < 1:
        parser.error("timeout, retries and workers must be positive")
    selected = selected_members(args, load_config(args.config))
    args.minute_dir.mkdir(parents=True, exist_ok=True)
    socket.setdefaulttimeout(min(args.timeout, 15))
    tasks = [
        (instrument, group["date"].tolist(), str(args.minute_dir), args.retries)
        for instrument, group in selected.groupby("instrument", sort=True)
    ]
    total_stocks = len(tasks)
    total = dict(requested=0, pending=0, calls=0)

    def record_result(done_idx: int, summary: dict, events: list[dict], log) -> None:
        for event in events:
            log.write(json.dumps(event, ensure_ascii=False) + "\n")
        log.flush()
        for key in total:
            total[key] += summary[key]
        print(f"[{done_idx}/{total_stocks}] {json.dumps(summary, ensure_ascii=False)}", flush=True)

    with (args.minute_dir / ".fetch.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another fetch is writing to {args.minute_dir}")
        with (args.minute_dir / "fetch_attempts.jsonl").open("a", encoding="utf-8") as log:
            if args.workers == 1:
                client = BaoStock(args.timeout)
                try:
                    for idx, (instrument, dates, minute_dir_str, retries) in enumerate(tasks, start=1):
                        summary, events = fetch_stock(client, Path(minute_dir_str), retries, instrument, dates)
                        record_result(idx, summary, events, log)
                finally:
                    client.close()
            else:
                with ProcessPoolExecutor(
                    max_workers=args.workers,
                    initializer=_init_worker,
                    initargs=(args.timeout,),
                ) as pool:
                    futures = [pool.submit(run_stock_worker, task) for task in tasks]
                    for idx, fut in enumerate(as_completed(futures), start=1):
                        summary, events = fut.result()
                        record_result(idx, summary, events, log)
    print(json.dumps(total, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
