"""
Build the crop-yield dataset from the original public sources.

Sources (first downloaded 20 Dec 2026: FAOSTAT release of 31 Dec 2025, CCKP CRU TS 4.08):
  * FAOSTAT  "Crops and livestock products" (QCL)  -> yield per country, crop, year
  * FAOSTAT  "Pesticides Use" (RP)                 -> pesticides, tonnes of active ingredient
  * World Bank Climate Change Knowledge Portal     -> yearly mean temperature (C) and
    (CRU TS 4.08, country averages)                   yearly total precipitation (mm)

Output has the same columns as the old Kaggle file (yield_df.csv), so the
notebook and app work unchanged:
  Area, Item, Year, hg/ha_yield, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp

Run:  python data/fetch_raw.py rawdata   # download the sources
      python data/build_dataset.py rawdata data/yield_fao_wb.csv
"""
import datetime as dt
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pycountry

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "rawdata")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "data/yield_fao_wb.csv")

# FAOSTAT renamed a few crops since the Kaggle file was made; keep the old names.
CROPS = {
    "Cassava, fresh": "Cassava",
    "Maize (corn)": "Maize",
    "Plantains and cooking bananas": "Plantains and others",
    "Potatoes": "Potatoes",
    "Rice": "Rice, paddy",
    "Sorghum": "Sorghum",
    "Soya beans": "Soybeans",
    "Sweet potatoes": "Sweet potatoes",
    "Wheat": "Wheat",
    "Yams": "Yams",
}
FIRST_YEAR = 1990

# Short, familiar country names (FAOSTAT uses official long forms)
SHORT_NAMES = {
    "Bolivia (Plurinational State of)": "Bolivia", "China, mainland": "China",
    "China, Taiwan Province of": "Taiwan", "Iran (Islamic Republic of)": "Iran",
    "Lao People's Democratic Republic": "Laos", "Micronesia (Federated States of)": "Micronesia",
    "Netherlands (Kingdom of the)": "Netherlands", "Türkiye": "Turkey",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "United Republic of Tanzania": "Tanzania", "United States of America": "United States",
    "Venezuela (Bolivarian Republic of)": "Venezuela", "Republic of Korea": "South Korea",
    "Democratic People's Republic of Korea": "North Korea", "Russian Federation": "Russia",
    "Republic of Moldova": "Moldova", "Syrian Arab Republic": "Syria", "Viet Nam": "Vietnam",
}


def m49_to_iso3(code):
    """FAOSTAT stores M49 codes as text like "'050"; M49 = ISO 3166 numeric for countries."""
    try:
        c = pycountry.countries.get(numeric=str(code).strip("'").zfill(3))
        return c.alpha_3 if c else None
    except (KeyError, LookupError):
        return None


def countries_only(df):
    # Area Code >= 5000 are regions/aggregates; 351 is "China" (= mainland + HK + Macao + Taiwan)
    return df[(df["Area Code"] < 5000) & (df["Area Code"] != 351)].copy()


# ---------- 1. yields (wide file: one column per year) ----------
with zipfile.ZipFile(RAW / "qcl.zip").open("Production_Crops_Livestock_E_All_Data_NOFLAG.csv") as f:
    qcl = pd.read_csv(f, encoding="utf-8", low_memory=False)
qcl = countries_only(qcl[(qcl.Element == "Yield") & qcl.Item.isin(CROPS)])
years = [c for c in qcl.columns if c.startswith("Y") and c[1:].isdigit() and int(c[1:]) >= FIRST_YEAR]
yld = qcl.melt(id_vars=["Area Code (M49)", "Area", "Item", "Unit"], value_vars=years,
               var_name="Year", value_name="yield")
yld["Year"] = yld["Year"].str[1:].astype(int)
assert set(yld.Unit) == {"kg/ha"}, yld.Unit.unique()
yld["hg/ha_yield"] = yld["yield"] * 10          # kg/ha -> hg/ha (unit of the old dataset)
yld["Item"] = yld["Item"].map(CROPS)
yld["Area"] = yld["Area"].replace(SHORT_NAMES)
yld["iso3"] = yld["Area Code (M49)"].map(m49_to_iso3)
yld = yld.dropna(subset=["hg/ha_yield", "iso3"])
yld = yld[yld["hg/ha_yield"] > 0]

# ---------- 2. pesticides (long file) ----------
with zipfile.ZipFile(RAW / "pest.zip").open("Inputs_Pesticides_Use_E_All_Data_(Normalized).csv") as f:
    pest = pd.read_csv(f, encoding="utf-8")
pest = countries_only(pest[(pest.Item == "Pesticides (total)") & (pest.Element == "Agricultural Use")])
assert set(pest.Unit) == {"t"}
pest["iso3"] = pest["Area Code (M49)"].map(m49_to_iso3)
pest = pest.dropna(subset=["iso3"]).groupby(["iso3", "Year"], as_index=False)["Value"].sum()
pest = pest.rename(columns={"Value": "pesticides_tonnes"})

# ---------- 3. climate (World Bank CCKP, CRU TS 4.08) ----------
rain = pd.read_csv(RAW / "cckp_rainfall.csv").rename(
    columns={"value": "average_rain_fall_mm_per_year", "year": "Year"})
temp = pd.read_csv(RAW / "cckp_temperature.csv").rename(columns={"value": "avg_temp", "year": "Year"})

# ---------- 4. merge ----------
df = (yld.merge(pest, on=["iso3", "Year"], how="inner")
         .merge(rain, on=["iso3", "Year"], how="inner")
         .merge(temp, on=["iso3", "Year"], how="inner")
         .dropna(subset=["pesticides_tonnes", "average_rain_fall_mm_per_year", "avg_temp"]))
df = df[df.pesticides_tonnes > 0]

cols = ["Area", "Item", "Year", "hg/ha_yield", "average_rain_fall_mm_per_year",
        "pesticides_tonnes", "avg_temp"]
df = df.sort_values(["Area", "Item", "Year"])[["iso3"] + cols]
OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)

# yields for the year after the climate data ends (for an honest out-of-sample check)
latest = yld[yld.Year > df.Year.max()][["iso3", "Area", "Item", "Year", "hg/ha_yield"]]
latest.to_csv(OUT.with_name(OUT.stem + "_latest_yields.csv"), index=False)

info = {"built_on": dt.date.today().isoformat(), "first_year": int(df.Year.min()),
        "last_year": int(df.Year.max()), "countries": int(df.Area.nunique()), "rows": int(len(df)),
        "latest_yield_year": int(latest.Year.max()) if len(latest) else None,
        "sources": ["FAOSTAT Crops and livestock products (QCL)", "FAOSTAT Pesticides Use (RP)",
                    "World Bank Climate Change Knowledge Portal, CRU TS (temperature, precipitation)"]}
OUT.with_name("data_info.json").write_text(json.dumps(info, indent=2))

print(f"{len(df):,} rows | {df.Area.nunique()} countries | {df.Item.nunique()} crops | "
      f"{df.Year.min()}-{df.Year.max()} -> {OUT}")
print(f"{len(latest):,} newer yield rows ({sorted(latest.Year.unique())}) -> "
      f"{OUT.with_name(OUT.stem + '_latest_yields.csv')}")
