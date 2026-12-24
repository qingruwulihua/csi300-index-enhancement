"""Recompute the headline numbers from the summary tables in this repository.

Standard library only; no network, no training, no market data required.
Adapted from the author's local verification script for the public layout
(reports/ and the paper tables live at the repository root).
"""
from pathlib import Path
import csv
import json

root = Path(__file__).resolve().parent.parent
reports = root / "reports"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def data(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


a = {r["model"]: r for r in table(reports / "v6/alpha.csv") if r["metric"] == "night3"}
tests = table(reports / "v6/alpha_tests.csv")
ic_test, = [r for r in tests if (r["metric"], r["value"], r["model"], r["base"]) == ("night3", "ic", "Full3", "Base3")]
x, y = (float(a[k]["ic"]) for k in ("Base3", "Full3"))
require(a["Base3"]["days"] == a["Full3"]["days"] == "699", "prediction days mismatch")
require(len(tests) == 26 and float(ic_test["holm"]) < 0.05, "corrected test mismatch")
print(f"Three-night RankIC  {x:.4f} -> {y:.4f}, relative gain {(y/x-1):.1%}, Holm p = {float(ic_test['holm']):.3g} (26 comparisons)")

p = {r["model"]: r for r in table(reports / "v7/portfolio.csv") if r["case"] == "guard"}
old, new = p["Early"], p["Main"]
require(old["days"] == new["days"] == "702", "portfolio days mismatch")
delta = float(new["active"]) - float(old["active"])
print(f"Annualized net excess  {float(old['active']):.2%} -> {float(new['active']):.2%} (+{delta*10000:.0f} bp)")
print(f"Information ratio  {float(old['ir']):.2f} -> {float(new['ir']):.2f}")

risk = next(r for r in table(reports / "v7/risk.csv") if r["model"] == "Open5Guard")
print(f"Industry-deviation days  {p['Open5']['industry_days']} -> {risk['industry_days']}, "
      f"exploratory annualized net excess {float(p['Open5']['active']):.2%} -> {float(risk['active']):.2%}")
for f, n in (("primary", "Main_vs_V6early"), ("risk_tests", "Open5Guard_vs_Open5")):
    r = next(r for r in table(reports / ("v7/" + f + ".csv")) if r["name"] == n)
    print(f"{n}  raw p = {float(r['p']):.3f}, Holm p = {float(r['holm']):.3f}")
    require(float(r["holm"]) > 0.05, "return-significance verdict changed")

times = {r["key"]: float(r["pp"]) * 100 for r in table(root / "论文/源码/tables/decision.csv")}
print(f"Timing-contribution gap  {times['open']:.1f} -> {times['post940']:.1f} bp")

bench = data(reports / "tables/v2_cpp_benchmark.json")
s = bench["kernel_compute_seconds"]
print(f"{bench['n_stocks']} stocks, {bench['n_stock_session_rows']:,} stock-days, "
      f"kernel speedup {s['numpy_pandas_rolling']/s['cpp17_8threads']:.1f}x (excluding I/O)")
