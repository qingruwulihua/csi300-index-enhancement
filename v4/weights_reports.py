"""Download dated ETF reporting snapshots using the publicly announced PDF only."""
from pathlib import Path
import re
import hashlib

import pandas as pd
import pypdfium2 as pdf
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/v4/weights_raw"
LISTING = "https://api.fund.eastmoney.com/f10/JJGG"


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.headers["Referer"] = "https://fundf10.eastmoney.com/"
        response = session.get(LISTING, params={"fundcode": "510310", "pageIndex": 1, "pageSize": 100, "type": 3}, timeout=15)
        response.raise_for_status()
        for item in response.json()["Data"]:
            match = re.search(r"(20\d\d)年(中期|年度)报告$", item["TITLE"])
            if not match or item["FUNDCODE"] != "510310":
                continue
            end = match[1] + ("-06-30" if match[2] == "中期" else "-12-31")
            if not "2023-06-30" <= end <= "2026-06-30":
                continue
            pub = item["PUBLISHDATEDesc"]
            assert pub > end
            url = "https://pdf.dfcfw.com/pdf/H2_" + item["ID"] + "_1.pdf"
            dest = CACHE / f"holdings_{end}.csv"
            if dest.exists():
                continue
            response = session.get(url, timeout=20)
            response.raise_for_status()
            with pdf.PdfDocument(response.content) as doc:
                pages = [page.get_textpage().get_text_bounded() for page in doc]
            text = "\n".join(pages)
            print(end, pub, url, pages[0][:100], flush=True)
            rows = re.findall(r"(?m)^ *(\d+) +(\d{6}) +.+? +([\d,]+) +([\d,]+\.\d\d) +(\d+\.\d\d) *\r?$", text)
            x = pd.DataFrame(rows, columns=["rank", "code", "shares", "market_value", "pct"])
            for c in ["rank", "shares", "market_value", "pct"]:
                x[c] = pd.to_numeric(x[c].str.replace(",", "", regex=False))
            print(len(x), x.pct.sum(), x.head(1), set(range(1,301)) - set(x["rank"]), flush=True)
            if len(x) < 300 or not x.code.is_unique or not 95 < x.pct.sum() < 102:
                continue
            x["period_end"], x["published"], x["url"] = end, pub, url
            x["sha256"] = hashlib.sha256(response.content).hexdigest()
            x.to_csv(dest, index=False)


if __name__ == "__main__":
    fetch()
