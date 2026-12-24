from __future__ import annotations

import argparse
import hashlib
import json
import signal
import socket
import tempfile
import time
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path

import baostock as bs
import pandas as pd
from baostock.common import context as bao_context

from common import (
    DEFAULT_CONFIG, MEMBER_KEY, MEMBERS, PROCESSED, QLIB,
    default_dates, load_config, normalized_instrument, write_json, write_parquet,
)


class UniverseFetchError(RuntimeError):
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


class BaoStockUniverseClient:
    def __init__(self, timeout: int, retries: int = 3):
        self.timeout = timeout
        self.retries = retries
        self.connected = False
        self.calls = 0

    def disconnect(self) -> None:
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

    def query_hs300(self, day: str) -> tuple[str, frozenset[str]]:
        last_error: Exception | None = None
        for attempt in range(self.retries):
            if attempt:
                time.sleep(attempt)
            try:
                with query_deadline(self.timeout):
                    if not self.connected:
                        status = bs.login()
                        if status.error_code != "0":
                            raise UniverseFetchError(f"login {status.error_code}: {status.error_msg}")
                        self.connected = True
                    self.calls += 1
                    rs = bs.query_hs300_stocks(date=day)
                    if rs.error_code != "0":
                        raise UniverseFetchError(f"{rs.error_code}: {rs.error_msg}")
                    rows = []
                    while rs.error_code == "0" and rs.next():
                        rows.append(rs.get_row_data())
                    if rs.error_code != "0":
                        raise UniverseFetchError(f"{rs.error_code}: {rs.error_msg}")
                if not rows:
                    raise UniverseFetchError(f"empty HS300 response for {day}")
                update_dates = {r[0] for r in rows if r and r[0]}
                update_date = max(update_dates) if update_dates else day
                codes = frozenset(normalized_instrument(r[1]) for r in rows)
                if not (295 <= len(codes) <= 305):
                    raise UniverseFetchError(
                        f"abnormal HS300 constituent count on {day}: {len(codes)}"
                    )
                return update_date, codes
            except (UniverseFetchError, TimeoutError, OSError, ValueError, IndexError) as error:
                last_error = error
                self.disconnect()
        raise UniverseFetchError(f"failed to query HS300 for {day}: {last_error}") from last_error


def second_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    # weekday(): Monday=0 .. Friday=4
    offset = (4 - first.weekday()) % 7
    return first + timedelta(days=offset + 7)


def official_rebalance_indices(session_slice: list[str]) -> list[int]:
    start_year = date.fromisoformat(session_slice[0]).year
    end_year = date.fromisoformat(session_slice[-1]).year
    indices: set[int] = set()
    for year in range(start_year, end_year + 1):
        for month in (6, 12):
            fri = second_friday(year, month)
            target = (fri + timedelta(days=1)).isoformat()
            idx = bisect_left(session_slice, target)
            if 0 < idx < len(session_slice):
                indices.add(idx - 1)
                indices.add(idx)
    return sorted(indices)


# Cross-validated against CSI official semiannual rules and community Qlib snapshots:
# BaoStock backfilled Dec 2021 (28/28) on 2022-01-17 and Dec 2022 (15/15) on 2023-03-20.
KNOWN_BAOSTOCK_REBALANCE_BACKFILLS = {
    "2022-01-17": "2021-12-13",
    "2023-03-20": "2022-12-12",
}
KNOWN_DELISTING_EFFECTIVE_FIXES = {
    "2025-03-10": "2025-03-04",  # SH600837 delisted 2025-03-04; replaced by SH601058
}


def discover_piecewise_membership(
    client: BaoStockUniverseClient,
    session_slice: list[str],
    step: int,
    apply_delisting_fixes: bool = False,
) -> tuple[list[frozenset[str]], list[dict]]:
    cache: dict[int, tuple[str, frozenset[str]]] = {}

    def get(idx: int) -> tuple[str, frozenset[str]]:
        if idx not in cache:
            cache[idx] = client.query_hs300(session_slice[idx])
        return cache[idx]

    n = len(session_slice)
    anchors = set(range(0, n, step))
    anchors.add(0)
    anchors.add(n - 1)
    anchors.update(official_rebalance_indices(session_slice))
    sorted_anchors = sorted(anchors)

    for idx in sorted_anchors:
        get(idx)

    change_points: dict[int, dict] = {}

    def refine(lo: int, hi: int) -> None:
        _, set_lo = get(lo)
        upd_hi, set_hi = get(hi)
        if set_lo == set_hi:
            return
        if hi - lo == 1:
            added = sorted(set_hi - set_lo)
            removed = sorted(set_lo - set_hi)
            change_points[hi] = {
                "effective_date": session_slice[hi],
                "baostock_update_date": upd_hi,
                "added_count": len(added),
                "removed_count": len(removed),
                "added": added,
                "removed": removed,
            }
            return
        mid = (lo + hi) // 2
        get(mid)
        refine(lo, mid)
        refine(mid, hi)

    for left, right in zip(sorted_anchors[:-1], sorted_anchors[1:]):
        refine(left, right)

    raw_boundaries = sorted(change_points.keys())
    initial_set = get(0)[1]
    transitions: list[tuple[int, frozenset[str], dict]] = []
    date_corrections = dict(KNOWN_BAOSTOCK_REBALANCE_BACKFILLS)
    if apply_delisting_fixes:
        date_corrections.update(KNOWN_DELISTING_EFFECTIVE_FIXES)

    for raw_idx in raw_boundaries:
        raw_date = session_slice[raw_idx]
        event = dict(change_points[raw_idx])
        new_set = get(raw_idx)[1]
        if raw_date in date_corrections:
            corrected_date = date_corrections[raw_date]
            eff_idx = bisect_left(session_slice, corrected_date)
            if eff_idx >= n:
                raise ValueError(f"corrected rebalance date {corrected_date} exceeds session_slice")
            event["effective_date"] = corrected_date
            event["applied_from_session"] = session_slice[eff_idx]
            event["baostock_recorded_date"] = raw_date
            if eff_idx == 0:
                initial_set = new_set
                continue
        else:
            eff_idx = raw_idx
            event["applied_from_session"] = session_slice[eff_idx]
        transitions.append((eff_idx, new_set, event))

    transitions.sort(key=lambda item: item[0])
    for prev, curr in zip(transitions[:-1], transitions[1:]):
        if prev[0] >= curr[0]:
            raise ValueError(
                f"conflicting or overlapping rebalance boundaries after backfill correction: "
                f"{prev[2]} vs {curr[2]}"
            )

    daily_sets: list[frozenset[str]] = [frozenset()] * n
    cursor = 0
    current_set = initial_set
    for idx in range(n):
        while cursor < len(transitions) and idx == transitions[cursor][0]:
            current_set = transitions[cursor][1]
            cursor += 1
        daily_sets[idx] = current_set

    events = [item[2] for item in transitions]
    return daily_sets, events


def build_intervals_and_frame(
    session_slice: list[str],
    daily_sets: list[frozenset[str]],
) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    all_codes = sorted({code for s in daily_sets for code in s})
    intervals: list[tuple[str, str, str]] = []
    rows: list[tuple[str, str, str, str]] = []

    for code in all_codes:
        in_idx = [i for i, s in enumerate(daily_sets) if code in s]
        if not in_idx:
            continue
        seg_start = in_idx[0]
        prev = in_idx[0]
        segments: list[tuple[int, int]] = []
        for idx in in_idx[1:]:
            if idx == prev + 1:
                prev = idx
            else:
                segments.append((seg_start, prev))
                seg_start = idx
                prev = idx
        segments.append((seg_start, prev))

        for s_idx, e_idx in segments:
            s_date = session_slice[s_idx]
            e_date = session_slice[e_idx]
            intervals.append((code, s_date, e_date))
            for day_idx in range(s_idx, e_idx + 1):
                rows.append((session_slice[day_idx], code, s_date, e_date))

    members = pd.DataFrame(rows, columns=["date", "instrument", "membership_start", "membership_end"])
    if members.empty or members.duplicated(["date", "instrument"]).any():
        raise ValueError("empty universe or overlapping membership intervals")
    members = members.sort_values(["date", "instrument"]).reset_index(drop=True)
    intervals.sort(key=lambda item: (item[0], item[1]))
    return members, intervals


def write_qlib_instruments(intervals: list[tuple[str, str, str]], path: Path) -> bytes:
    content = "".join(f"{code}\t{start}\t{end}\n" for code, start, end in intervals).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        tmp.write_bytes(content)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return content


def load_community_csi300(qlib_dir: Path, session_slice: list[str]) -> list[frozenset[str]]:
    by_day: list[set[str]] = [set() for _ in session_slice]
    instruments = qlib_dir / "instruments" / "csi300.txt"
    for line in instruments.read_text().splitlines():
        if not line.strip():
            continue
        code, entry, exit_ = line.split()
        entry, exit_ = str(date.fromisoformat(entry)), str(date.fromisoformat(exit_))
        lo, hi = bisect_left(session_slice, entry), bisect_right(session_slice, exit_)
        if lo < hi:
            norm = normalized_instrument(code)
            for idx in range(lo, hi):
                by_day[idx].add(norm)
    return [frozenset(s) for s in by_day]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build BaoStock-verified daily CSI 300 universe and Qlib instrument file."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--qlib-dir", type=Path, default=QLIB)
    parser.add_argument("--output", type=Path, default=MEMBERS)
    parser.add_argument("--qlib-instrument", default="csi300_verified")
    parser.add_argument("--quotes-instrument", default=None,
                        help="Optional Qlib instrument file granting full-span quotes to all historical names.")
    parser.add_argument("--apply-delisting-fixes", action="store_true",
                        help="Apply verified delisting effective-date corrections (e.g. SH600837 2025-03-04).")
    parser.add_argument("--audit-output", type=Path, default=PROCESSED / "universe_audit.json")
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()

    if args.step < 1 or args.timeout < 1:
        parser.error("step and timeout must be positive")

    start, end = default_dates(load_config(args.config))
    start, end = str(date.fromisoformat(args.start or start)), str(date.fromisoformat(args.end or end))

    calendar = [str(date.fromisoformat(day)) for day in (args.qlib_dir / "calendars/day.txt").read_text().split()]
    if not calendar or calendar != sorted(set(calendar)):
        raise ValueError("Qlib trading calendar is empty or has unordered/duplicate dates")
    if start < calendar[0] or end > calendar[-1] or start > end:
        raise ValueError(f"requested dates exceed available calendar {calendar[0]}–{calendar[-1]}")
    session_slice = calendar[bisect_left(calendar, start):bisect_right(calendar, end)]

    socket.setdefaulttimeout(min(args.timeout, 15))
    client = BaoStockUniverseClient(timeout=args.timeout)
    try:
        daily_sets, change_events = discover_piecewise_membership(
            client, session_slice, step=args.step, apply_delisting_fixes=args.apply_delisting_fixes
        )
    finally:
        client.close()

    members, intervals = build_intervals_and_frame(session_slice, daily_sets)
    counts = members.groupby("date")["instrument"].size().reindex(session_slice, fill_value=0)
    if not counts.between(295, 305).all():
        bad = counts.loc[~counts.between(295, 305)].head(5).to_dict()
        raise ValueError(f"abnormal daily constituent counts: {bad}")

    unique_codes = sorted(members["instrument"].unique())
    missing_qlib = [c for c in unique_codes if not (args.qlib_dir / "features" / c.lower()).is_dir()]
    if missing_qlib:
        raise FileNotFoundError(
            f"missing Qlib features for {len(missing_qlib)} verified instruments: {missing_qlib[:10]}"
        )

    qlib_inst_path = args.qlib_dir / "instruments" / f"{args.qlib_instrument}.txt"
    qlib_inst_bytes = write_qlib_instruments(intervals, qlib_inst_path)
    if args.quotes_instrument:
        full_span_intervals = [(code, session_slice[0], session_slice[-1]) for code in unique_codes]
        quotes_inst_path = args.qlib_dir / "instruments" / f"{args.quotes_instrument}.txt"
        write_qlib_instruments(full_span_intervals, quotes_inst_path)
        print(f"Qlib quotes instrument file: {quotes_inst_path.resolve()} ({len(full_span_intervals)} full-span intervals)")

    provenance = {
        "request_start": start,
        "request_end": end,
        "source": "baostock_query_hs300_stocks",
        "calendar_sha256": hashlib.sha256((args.qlib_dir / "calendars/day.txt").read_bytes()).hexdigest(),
        "verified_instruments_sha256": hashlib.sha256(qlib_inst_bytes).hexdigest(),
        "change_events_count": len(change_events),
    }
    manifest = args.qlib_dir / ".release_manifest.json"
    if manifest.exists():
        provenance["qlib_release"] = json.loads(manifest.read_text())["release_tag"]
    write_parquet(members, args.output, {MEMBER_KEY: json.dumps(provenance).encode()})

    community_sets = load_community_csi300(args.qlib_dir, session_slice)
    diff_rows = []
    for day, verified, comm in zip(session_slice, daily_sets, community_sets):
        if verified != comm:
            diff_rows.append({
                "date": day,
                "symmetric_diff": len(verified ^ comm),
                "in_verified_only": len(verified - comm),
                "in_community_only": len(comm - verified),
            })

    audit = {
        "start": start,
        "end": end,
        "trading_days": len(session_slice),
        "unique_instruments": len(unique_codes),
        "per_day_min": int(counts.min()),
        "per_day_max": int(counts.max()),
        "baostock_api_calls": client.calls,
        "change_events_count": len(change_events),
        "change_events": change_events,
        "diff_vs_community_qlib_csi300": {
            "diff_days_count": len(diff_rows),
            "max_symmetric_diff_count": max((r["symmetric_diff"] for r in diff_rows), default=0),
            "sample_diff_dates": diff_rows[:20],
        },
    }
    write_json(audit, args.audit_output)

    changes = counts.loc[counts.ne(300)]
    print(
        f"{args.output.resolve()}: {len(members):,} stock-days, {len(unique_codes)} historical names, "
        f"{len(session_slice)} dates; per-day constituents {counts.min()}–{counts.max()}; "
        f"{len(change_events)} rebalancing events ({client.calls} BaoStock calls)."
    )
    print(f"Qlib instrument file: {qlib_inst_path.resolve()} ({len(intervals)} intervals)")
    print(
        f"Diff vs community csi300.txt: {len(diff_rows)} dates differ "
        f"(max symmetric diff {audit['diff_vs_community_qlib_csi300']['max_symmetric_diff_count']})."
    )
    if not changes.empty:
        print(f"{len(changes)} days differ from 300 constituents. Examples: {changes.head(8).to_dict()}")


if __name__ == "__main__":
    main()
