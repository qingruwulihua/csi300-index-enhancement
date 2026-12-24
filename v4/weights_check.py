"""Independent checks, including an out-of-sample-date index snapshot for context only."""
from pathlib import Path
import io
import json
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v4"
CACHE = DATA / "weights_raw"
REFERENCE = "https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/autofile/closeweight/000300closeweight.xls"


def check():
    weights = pd.read_csv(DATA / "weights.csv")
    audit = pd.read_csv(DATA / "weights_audit.csv")
    mem = pd.read_parquet(ROOT / "data/raw/hs300_members_v2.parquet", columns=["date", "instrument"])
    mem = mem[(mem.date >= "2023-12-29") & (mem.date <= "2026-11-27")]
    assert weights[["date", "instrument"]].reset_index(drop=True).equals(mem.reset_index(drop=True))
    assert weights.industry.notna().all() and weights.weight.between(0, 1).all()
    assert (weights.groupby("date").weight.sum() - 1).abs().max() < 1e-10
    assert (audit.date > audit.published).all() and (audit.date > audit.price_date).all()
    assert (audit.date > audit.pcf).all() and (audit.date > audit.industry_update).all()
    assert (audit.date >= audit.industry_query).all()
    assert ((audit.report_names + audit.pcf_names + audit.zero_names) == 300).all()
    m = np.load(DATA / "market.npz")
    dates = pd.to_datetime(m["dates"].astype(str)).strftime("%Y-%m-%d")
    prices = pd.DataFrame(m["close"], index=dates, columns=m["codes"]).ffill()
    w = weights.pivot(index="date", columns="instrument", values="weight").reindex(columns=prices.columns).fillna(0)
    r = prices.pct_change(fill_method=None).reindex(index=w.index).fillna(0)
    proxy = (w * r).sum(axis=1).loc["2024-01-01":]
    bench = pd.Series(m["bench"], index=dates).pct_change(fill_method=None).reindex(proxy.index)
    assert bench.notna().all()
    results = {"method": "510310 public holdings with lagged PCF supplement; not official CSI weights",
               "dates": len(w), "first": w.index[0], "last": w.index[-1],
               "rows": len(weights), "industry_levels": weights.industry.nunique(),
               "missing_industry": int(weights.industry.isna().sum()), "avg_zero": audit.zero_names.mean(),
               "max_zero": int(audit.zero_names.max()), "avg_pcf_fraction": audit.pcf_weight.mean(),
               "close_to_close": {}}
    for key in ["all", "2024", "2025", "2026"]:
        a = proxy if key == "all" else proxy[proxy.index.str.startswith(key)]
        b = bench.reindex(a.index)
        results["close_to_close"][key] = dict(n=len(a), correlation=a.corr(b),
                                               mean_diff_ann=(a-b).mean()*252,
                                               tracking_error_ann=(a-b).std()*np.sqrt(252))
    # The file on this URL rolls forward. Use only the known dated snapshot when present.
    reference = CACHE / "official_check_2026-11-30.xls"
    if not reference.exists():
        response = requests.get(REFERENCE, timeout=20)
        response.raise_for_status()
        snapshot = pd.read_excel(io.BytesIO(response.content))
        if snapshot.iloc[:,0].astype(str).eq("20261130").all():
            reference.write_bytes(response.content)
    if reference.exists():
        x = pd.read_excel(reference)
        assert x.iloc[:,0].astype(str).eq("20261130").all() and len(x) == 300
        actual = pd.Series(x.iloc[:,-1].astype(float).values/100, index=x.iloc[:,4].astype(str).str.zfill(6))
        last = w.iloc[-1].copy()
        last.index = last.index.str[2:]
        estimate = last.reindex(actual.index)
        assert estimate.notna().all() and abs(actual.sum()-1) < .0005
        results["different_date_check_only"] = dict(url=REFERENCE, official="2026-11-30", proxy=w.index[-1],
                                                    correlation=estimate.corr(actual),
                                                    half_l1=float((estimate-actual).abs().sum()/2),
                                                    largest_abs_weight_diff=float((estimate-actual).abs().max()))
    payload = json.dumps(results, indent=2, ensure_ascii=False)
    (DATA / "weights_check.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    check()
