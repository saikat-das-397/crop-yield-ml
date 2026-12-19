"""Crop Yield Forecaster: a Streamlit app for the crop-yield ML project.

Loads the models trained in crop_yield_ml_project.ipynb and, for any country and crop:
  * forecasts next season's yield, with what-if sliders (temperature, rainfall, pesticides)
  * forecasts the next 5 years with an 80% uncertainty range
Run locally with:  streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent          # repository root
DATA_PATH = ROOT / "data" / "yield_fao_wb.csv"
LATEST_PATH = ROOT / "data" / "yield_fao_wb_latest_yields.csv"
INFO_PATH = ROOT / "data" / "data_info.json"
MODEL_PATH = ROOT / "models" / "crop_yield_models.joblib"

st.set_page_config(page_title="Crop Yield Forecaster", page_icon="🌾", layout="wide")


# ---------- Data and model (loaded once, then cached) ----------
@st.cache_data
def load_history() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH).drop(columns=["iso3"]).rename(columns={
        "hg/ha_yield": "yield_hg_ha",
        "average_rain_fall_mm_per_year": "rainfall_mm",
        "pesticides_tonnes": "pesticides_t"})
    df["log_yield"] = np.log(df["yield_hg_ha"])
    df["log_pest"] = np.log1p(df["pesticides_t"])
    return df.sort_values(["Area", "Item", "Year"]).reset_index(drop=True)


@st.cache_data
def load_latest() -> pd.DataFrame:
    return pd.read_csv(LATEST_PATH) if LATEST_PATH.exists() else pd.DataFrame(columns=["Area", "Item", "Year", "hg/ha_yield"])


@st.cache_data
def load_info() -> dict:
    return json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {}


@st.cache_resource
def load_models() -> dict:
    return joblib.load(MODEL_PATH)


def next_season_row(hist: pd.DataFrame, temp_delta: float, rain_factor: float, pest_factor: float) -> pd.DataFrame:
    """Feature row for the season after the last one on record (same logic as notebook Section 12)."""
    last = hist.iloc[-1]
    roll3 = hist["log_yield"].tail(3).mean()
    log_pest_new = np.log1p(last["pesticides_t"] * pest_factor)
    return pd.DataFrame([{
        "Area": last["Area"], "Item": last["Item"],
        "lag1_log_yield": last["log_yield"], "roll3_log_yield": roll3,
        "dev_from_normal": last["log_yield"] - roll3,
        "log_pest": log_pest_new, "pest_change": log_pest_new - last["log_pest"],
        "avg_temp": last["avg_temp"] + temp_delta, "rainfall_mm": last["rainfall_mm"] * rain_factor,
        "years_since_1990": int(last["Year"]) + 1 - 1990}])


def horizon_row(hist: pd.DataFrame) -> pd.DataFrame:
    """Feature row 'as of today' for the 5 direct models (same logic as notebook Section 13)."""
    last = hist.iloc[-1]
    w = hist["log_yield"].tail(5).to_numpy()
    trend5 = np.polyfit(np.arange(len(w)), w, 1)[0] if len(w) >= 3 else np.nan
    return pd.DataFrame([{
        "Item": last["Item"], "log_yield_now": last["log_yield"],
        "roll3_now": hist["log_yield"].tail(3).mean(), "trend5": trend5,
        "log_pest": last["log_pest"], "avg_temp": last["avg_temp"], "rainfall_mm": last["rainfall_mm"],
        "years_since_1990": int(last["Year"]) - 1990}])


def five_year_forecast(hist: pd.DataFrame, models: dict) -> pd.DataFrame:
    X = horizon_row(hist)[models["horizon_features"]]
    now = float(X["log_yield_now"].iloc[0])
    rows = []
    for h, model in sorted(models["horizon_models"].items()):
        direct = now + model.predict(X)[0]
        pred = {"Blend": (direct + now) / 2, "Persistence": now}.get(models["horizon_method"], direct)
        lo, hi = models["horizon_intervals"][h]
        rows.append({"Year": int(hist["Year"].iloc[-1]) + h, "forecast": np.exp(pred) / 1e4,
                     "low": np.exp(pred + lo) / 1e4, "high": np.exp(pred + hi) / 1e4})
    return pd.DataFrame(rows)


df = load_history()
latest = load_latest()
info = load_info()
models = load_models()
FEATURES = models["features"]

# ---------- Sidebar: choices ----------
st.sidebar.title("🌾 Choose a forecast")
countries = sorted(df["Area"].unique())
country = st.sidebar.selectbox("Country", countries, index=countries.index("Bangladesh"))
crops = sorted(df.loc[df["Area"] == country, "Item"].unique())
crop = st.sidebar.selectbox("Crop", crops, index=crops.index("Rice, paddy") if "Rice, paddy" in crops else 0)

st.sidebar.markdown("### What if… (next season)")
temp_delta = st.sidebar.slider("Temperature change (°C)", -2.0, 2.0, 0.0, 0.5)
rain_pct = st.sidebar.slider("Rainfall change (%)", -40, 40, 0, 10)
pest_pct = st.sidebar.slider("Pesticide use change (%)", -50, 50, 0, 10)
st.sidebar.caption("Changes are applied to the last year on record.")

hist = df[(df["Area"] == country) & (df["Item"] == crop)]
last = hist.iloc[-1]
last_year = int(last["Year"])
last_t = last["yield_hg_ha"] / 1e4
actual_next = latest[(latest["Area"] == country) & (latest["Item"] == crop)]

st.title("Crop Yield Forecaster")
st.markdown(f"Yield forecasts for **{crop}** in **{country}**, from models trained on FAOSTAT and "
            f"World Bank data ({int(df['Year'].min())}–{int(df['Year'].max())}).")
if info:
    st.caption(f"Data built on {info['built_on']} from: {'; '.join(info['sources'])}.")

tab1, tab2 = st.tabs([f"Next season ({last_year + 1})", f"5-year outlook ({last_year + 1}–{last_year + 5})"])

# ---------- Tab 1: next season + what-if ----------
with tab1:
    X_base = next_season_row(hist, 0.0, 1.0, 1.0)[FEATURES]
    X_new = next_season_row(hist, temp_delta, 1 + rain_pct / 100, 1 + pest_pct / 100)[FEATURES]
    base_t = np.exp(models["regressor"].predict(X_base)[0]) / 1e4
    pred_t = np.exp(models["regressor"].predict(X_new)[0]) / 1e4
    tier = models["classifier"].predict(X_new)[0]
    proba = dict(zip(models["classifier"].classes_, models["classifier"].predict_proba(X_new)[0]))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{last_year} actual", f"{last_t:.2f} t/ha")
    c2.metric(f"{last_year + 1} forecast", f"{pred_t:.2f} t/ha", f"{(pred_t / last_t - 1) * 100:+.1f}% vs {last_year}")
    if len(actual_next):
        c2.caption(f"FAO's published {last_year + 1} figure: {actual_next['hg/ha_yield'].iloc[0] / 1e4:.2f} t/ha")
    c3.metric("Season tier", tier)
    c3.caption(f"{proba[tier]:.0%} probability")
    effect = round((pred_t / base_t - 1) * 100, 1) + 0.0   # + 0.0 turns -0.0 into 0.0
    c4.metric("What-if effect", f"{effect:+.1f}%")
    c4.caption("vs. the no-change forecast" if (temp_delta or rain_pct or pest_pct) else "Move the sliders on the left")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["Year"], y=hist["yield_hg_ha"] / 1e4, mode="lines+markers", name="Actual",
                             line=dict(color="#2e7d32"), hovertemplate="%{x}: %{y:.2f} t/ha<extra></extra>"))
    fig.add_trace(go.Scatter(x=[last_year, last_year + 1], y=[last_t, pred_t], mode="lines+markers", name="Forecast",
                             line=dict(color="#ef6c00", dash="dash"), marker=dict(size=[0, 12]),
                             hovertemplate="%{x}: %{y:.2f} t/ha<extra></extra>"))
    if len(actual_next):
        fig.add_trace(go.Scatter(x=actual_next["Year"], y=actual_next["hg/ha_yield"] / 1e4, mode="markers",
                                 name=f"FAO {last_year + 1} figure", marker=dict(symbol="star", size=14, color="black"),
                                 hovertemplate="%{x}: %{y:.2f} t/ha<extra></extra>"))
    tert = models["tertiles"].loc[crop] / 1e4
    fig.add_hrect(y0=0, y1=tert["low_upper"], fillcolor="#c62828", opacity=0.06, line_width=0,
                  annotation_text="Low tier", annotation_position="bottom left")
    fig.add_hrect(y0=tert["medium_upper"], y1=max(hist["yield_hg_ha"].max() / 1e4, pred_t) * 1.15,
                  fillcolor="#2e7d32", opacity=0.06, line_width=0,
                  annotation_text="High tier", annotation_position="top left")
    fig.update_layout(height=430, margin=dict(t=30, b=10), yaxis_title="Yield (tonnes / hectare)",
                      xaxis_title="Year", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    st.caption("Tiers compare the yield with this crop's history in all countries: "
               "Low = bottom third, High = top third, Medium in between.")

# ---------- Tab 2: 5-year outlook ----------
with tab2:
    f5 = five_year_forecast(hist, models)
    end = f5.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{last_year} actual", f"{last_t:.2f} t/ha")
    c2.metric(f"{int(end['Year'])} forecast", f"{end['forecast']:.2f} t/ha",
              f"{(end['forecast'] / last_t - 1) * 100:+.1f}% vs {last_year}")
    c3.metric("80% range", f"{end['low']:.2f} – {end['high']:.2f} t/ha")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(f5["Year"]) + list(f5["Year"][::-1]), y=list(f5["high"]) + list(f5["low"][::-1]),
                             fill="toself", fillcolor="rgba(239,108,0,0.15)", line=dict(width=0),
                             name="80% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist["Year"], y=hist["yield_hg_ha"] / 1e4, mode="lines+markers", name="Actual",
                             line=dict(color="#2e7d32"), hovertemplate="%{x}: %{y:.2f} t/ha<extra></extra>"))
    fig.add_trace(go.Scatter(x=[last_year] + list(f5["Year"]), y=[last_t] + list(f5["forecast"]),
                             mode="lines+markers", name="Forecast", line=dict(color="#ef6c00", dash="dash"),
                             hovertemplate="%{x}: %{y:.2f} t/ha<extra></extra>"))
    if len(actual_next):
        fig.add_trace(go.Scatter(x=actual_next["Year"], y=actual_next["hg/ha_yield"] / 1e4, mode="markers",
                                 name=f"FAO {last_year + 1} figure", marker=dict(symbol="star", size=14, color="black"),
                                 hovertemplate="%{x}: %{y:.2f} t/ha<extra></extra>"))
    fig.update_layout(height=430, margin=dict(t=30, b=10), yaxis_title="Yield (tonnes / hectare)",
                      xaxis_title="Year", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(f5.rename(columns={"forecast": "Forecast (t/ha)", "low": "Low end (t/ha)", "high": "High end (t/ha)"})
                   .set_index("Year").style.format("{:.2f}"), width="stretch")
    st.caption("The 80% range comes from how far the model's past forecasts missed, so in about 8 of 10 cases "
               "the real yield should land inside it. It widens with each year ahead.")

# ---------- About ----------
with st.expander("How good is the model, and what are its limits?"):
    st.markdown("""
- **Next-season accuracy:** tested on 2019–2023, years it never saw in training, the linear model explains **96.2%**
  of the variation in yield (R²). It reduces the largest misses by about 8.5% compared with simply repeating
  last season's yield (RMSE), but its typical error is no smaller.
- **Checked against reality:** for 2024, FAO's published yields were within 10% of the forecast for about 75% of
  country-crops. The simple "same as last year" rule did about as well, which shows how persistent yields are.
- **5-year outlook:** a blend of the machine-learning forecast and "stays at today's level". In tests, the real
  yield fell inside the 80% range 80–86% of the time. Recursive forecasting (feeding forecasts back in) was clearly worse.
- **What-if sliders show the model's sensitivity, not cause and effect.** The temperature effect is learned mostly
  from differences *between* countries.
- **Data:** country-level yearly averages only: no districts, monsoon timing, irrigation or fertiliser.
""")
    st.markdown("Built as an end-to-end ML course project: data integration, preprocessing, association rules, regression, "
                "classification, clustering, multi-year forecasting and model comparison. "
                "See the notebook in the repository for the full analysis.")
