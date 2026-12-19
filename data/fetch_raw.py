"""
Download the raw source files that data/build_dataset.py needs.

  * FAOSTAT bulk downloads (crops & livestock, pesticides use)
  * World Bank Climate Change Knowledge Portal API (CRU TS annual temperature & rainfall)

Used by the GitHub Action (.github/workflows/refresh-data.yml), which runs on
GitHub's servers where these sites are reachable.

Run:  python data/fetch_raw.py rawdata
"""
import datetime as dt
import json
import sys
import urllib.request
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "rawdata")
OUT.mkdir(parents=True, exist_ok=True)

FAO = {
    "qcl.zip": "https://bulks-faostat.fao.org/production/Production_Crops_Livestock_E_All_Data.zip",
    "pest.zip": "https://bulks-faostat.fao.org/production/Inputs_Pesticides_Use_E_All_Data_(Normalized).zip",
}
# CCKP names its series by the last year covered, e.g. ..._annual_1901-2023_...
# Try the newest possible end year first and step back until one exists.
CCKP = ("https://cckpapi.worldbank.org/cckp/v1/cru-x0.5_timeseries_{var}_timeseries_annual_"
        "1901-{end}_mean_historical_cru_ts4.{ver:02d}_mean/all_countries?_format=json")


def get(url, timeout=300):
    req = urllib.request.Request(url, headers={"User-Agent": "crop-yield-ml data refresh"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


for name, url in FAO.items():
    data = get(url)
    (OUT / name).write_bytes(data)
    print(f"{name}: {len(data) / 1e6:.1f} MB")

for var, fname in [("tas", "cckp_temperature.csv"), ("pr", "cckp_rainfall.csv")]:
    payload = None
    for end in range(dt.date.today().year, 2021, -1):
        for ver in range(12, 7, -1):   # CRU TS version 4.12 ... 4.08
            try:
                payload = json.loads(get(CCKP.format(var=var, end=end, ver=ver)))
                if payload.get("data"):
                    break
                payload = None
            except Exception:
                payload = None
        if payload:
            break
    if not payload:
        sys.exit(f"Could not download CCKP series for {var}")
    rows = ["iso3,year,value"]
    for iso, series in payload["data"].items():
        for key, value in series.items():
            if value is not None:
                rows.append(f"{iso},{key[:4]},{value}")
    (OUT / fname).write_text("\n".join(rows))
    print(f"{fname}: {len(rows) - 1:,} rows, CRU TS 4.{ver:02d}, 1901-{end}")
