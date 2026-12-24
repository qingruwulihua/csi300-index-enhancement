from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from common import (
    BAR_ENDS, MEMBER_KEY, PROCESSED, add_selection_arguments, coverage_days, default_dates,
    load_config, read_minutes, selected_members, write_json, write_parquet,
)


def make_report(selection: pd.DataFrame, minute_dir: Path) -> pd.DataFrame:
    days = []
    for instrument, group in selection.groupby("instrument", sort=True):
        bars, daily = read_minutes(minute_dir / f"{instrument}.parquet")
        wanted = group["date"].tolist()
        bars = bars.loc[bars["date"].isin(wanted)]
        if not bars["instrument"].eq(instrument).all():
            raise ValueError(f"cache codes do not match filename: {instrument}")
        for row in coverage_days(bars, daily, wanted):
            days.append({**row, "instrument": instrument})
    table = pd.DataFrame(days)
    table["close_mismatch"] = table["close_gap_bps"].abs().gt(1e-5)
    return table[["date", "instrument", "status", "raw_bars", "valid_bars", "tail_anchors",
                  "minute_close", "daily_close", "close_gap_bps", "close_mismatch"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit date-specific CSI 300 five-minute coverage.")
    add_selection_arguments(parser)
    parser.add_argument("--output", type=Path, default=PROCESSED / "qc_report.json")
    parser.add_argument("--details", type=Path, default=PROCESSED / "qc_stock_days.parquet")
    args = parser.parse_args()
    config = load_config(args.config)
    selected = selected_members(args, config)
    table = make_report(selected, args.minute_dir)
    states = {k: int(v) for k, v in table["status"].value_counts().items()}
    complete = states.get("complete", 0)
    unknown = states.get("missing_daily_status", 0)
    suspended = states.get("suspended", 0)
    denominator = len(table) - suspended
    rate = complete / denominator if denominator else None
    confirmed_active = denominator - unknown
    mismatches = table.loc[table["close_mismatch"]]
    threshold = float(config["minimum_minute_coverage"])
    start, end = default_dates(config)
    metadata = pq.read_schema(args.members).metadata or {}
    universe_scope = json.loads(metadata.get(MEMBER_KEY, b"{}"))
    full = (not args.instrument and args.limit is None and args.start in (None, start)
            and args.end in (None, end) and universe_scope.get("request_start") == start
            and universe_scope.get("request_end") == end)
    report = dict(
        from_date=table["date"].min(), through_date=table["date"].max(),
        instruments=int(table["instrument"].nunique()), membership_stock_days=len(table),
        status_counts=states, complete_48_bar_days=complete,
        coverage_excluding_confirmed_suspensions=rate,
        coverage_among_confirmed_active=complete / confirmed_active if confirmed_active else None,
        expected_bars_per_complete_day=len(BAR_ENDS),
        tail_anchors_available=int(table["tail_anchors"].sum()),
        close_mismatch_days=len(mismatches),
        max_abs_close_gap_bps=float(mismatches["close_gap_bps"].abs().max()) if len(mismatches) else None,
        scope_is_full_study=full,
        minimum_coverage=threshold,
        coverage_gate_passed=(rate is not None and rate >= threshold) if full else None,
        detail_file=str(args.details.resolve()),
    )
    write_parquet(table, args.details)
    write_json(report, args.output)
    print(f"{args.output.resolve()}: {complete:,}/{denominator:,} complete stock-days, "
          f"{len(mismatches)} minute/day close discrepancies; "
          f"full-study gate: {report['coverage_gate_passed']}.")


if __name__ == "__main__":
    main()
