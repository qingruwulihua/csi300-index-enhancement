"""Full-study minute QC and read leases shared with the BaoStock writer."""
import fcntl
import json
import subprocess
import sys
from contextlib import contextmanager

import pandas as pd

from common import MINUTES, PROCESSED, RAW, ROOT, write_json

QC = PROCESSED / "qc_report_v2.json"
DETAIL = PROCESSED / "qc_stock_days_v2.parquet"
MEMBERS_V2 = RAW / "hs300_members_v2.parquet"
CONFIG = ROOT / "configs/exp_config_v2.yaml"


@contextmanager
def minute_read_lease():
    # The writer intentionally leaves the inode in place after releasing flock.
    with (MINUTES / ".fetch.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        yield


def check_qc():
    report = json.loads(QC.read_text())
    if not (report["through_date"] == "2026-11-27" and report["scope_is_full_study"]
            and report["coverage_gate_passed"] and report.get("coverage_2026_ex_suspensions", 0) >= .95):
        raise ValueError(f"Step A coverage gate failed; inspect {QC}")
    return report


def main():
    with minute_read_lease():
        subprocess.run([sys.executable, str(ROOT / "src/03_data_qc.py"), "--config", str(CONFIG),
                        "--members", str(MEMBERS_V2), "--output", str(QC), "--details", str(DETAIL)],
                       check=True)
        report = json.loads(QC.read_text())
        subset = pd.read_parquet(DETAIL, columns=["status"], filters=[("date", ">=", "2026-01-01")])
        numerator = int(subset.status.eq("complete").sum())
        denominator = int(subset.status.ne("suspended").sum())
        report.update(complete_2026=numerator, nonsuspended_2026=denominator,
                      coverage_2026_ex_suspensions=numerator / denominator if denominator else 0)
        write_json(report, QC)
        check_qc()
        print(f"2026 minute coverage: {numerator:,}/{denominator:,} = {numerator/denominator:.4%}")


if __name__ == "__main__":
    main()
