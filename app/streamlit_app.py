"""Crop Yield Forecaster: a Streamlit app for the crop-yield ML project.

Loads the Random Forest models trained in crop_yield_ml_project.ipynb and forecasts
next season's yield for any country and crop in the dataset, with what-if sliders.
Run locally with:  streamlit run app/streamlit_app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent          # repository root
DATA_PATH = ROOT / "data" / "yield_df.csv"
MODEL_PATH = ROOT / "models" / "crop_yield_models.joblib"

st.set_page_config(page_title="Crop Yield Forecaster", page_icon="🌾", layout="wide")


# ---------- Data and model (loaded once, then cached) ----------
@st.cache_data
def load_history() -> pd.DataFrame:
    """Same cleaning as the notebook: drop duplicates, one row per country-crop-year."""
    raw = pd.read_csv(DATA_PATH)
    df = raw.drop(columns=["Unnamed: 0"]).rename(columns={
        "hg/ha_yield": "yield_hg_ha",
        "average_rain_fall_mm_per_year": "rainfall_mm",
        "pesticides_tonnes": "pesticides_t"}).drop_duplicates()
    df = (df.groupby(["Area", "Item", "Year"], as_index=False)
            .agg(yield_hg_ha=("yield_hg_ha", "first"), rainfall_mm=("rainfall_mm", "first"),
                 pesticides_t=("pesticides_t", "first"), avg_temp=("avg_temp", "mean")))
    df["log_yield"] = np.log(df["yield_hg_ha"])
    df["log_pest"] = np.log1p(df["pesticides_t"])
    return df.sort_values(["Area", "Item", "Year"]).reset_index(drop=True)


@st.cache_resource
def load_models() -> dict:
    return joblib.load(MODEL_PATH)


def build_next_season(hist: pd.DataFrame, temp_delta: float, pest_factor: float) -> pd.DataFrame:
    """Feature row for the season after the last one on record (same logic as the notebook)."""
    last = hist.iloc[-1]
    roll3 = hist["log_yield"].tail(3).mean()
    log_pest_new = np.log1p(last["pesticides_t"] * pest_factor)
    return pd.DataFrame([{
        "Area": last["Area"], "Item": last["Item"],
        "lag1_log_yield": last["log_yield"], "roll3_log_yield": roll3,
        "dev_from_normal": last["log_yield"] - roll3,
        "log_pest": log_pest_new, "pest_change": log_pest_new - last["log_pest"],
        "avg_temp": last["avg_temp"] + temp_delta, "rainfall_mm": last["rainfall_mm"],
        "years_since_1990": int(last["Year"]) + 1 - 1990}])


df = load_history()
models = load_models()
FEATURES = models["features"]

# ---------- Sidebar: choices ----------
st.sidebar.title("🌾 Choose a forecast")
countries = sorted(df["Area"].unique())
country = st.sidebar.selectbox("Country", countries, index=countries.index("Bangladesh"))
crops = sorted(df.loc[df["Area"] == country, "Item"].unique())
crop = st.sidebar.selectbox("Crop", crops, index=crops.index("Rice, paddy") if "Rice, paddy" in crops else 0)

st.sidebar.markdown("### What if…")
temp_delta = st.sidebar.slider("Temperature change (°C)", -2.0, 2.0, 0.0, 0.5)
pest_pct = st.sidebar.slider("Pesticide use change (%)", -50, 50, 0, 10)
st.sidebar.caption("Rainfall is fixed: the dataset only has one long-term average per country.")

# ---------- Forecast ----------
hist = df[(df["Area"] == country) & (df["Item"] == crop)]
last = hist.iloc[-1]
next_year = int(last["Year"]) + 1

X_base = build_next_season(hist, 0.0, 1.0)[FEATURES]
X_new = build_next_season(hist, temp_delta, 1 + pest_pct / 100)[FEATURES]
base_t = np.exp(models["regressor"].predict(X_base)[0]) / 1e4
pred_t = np.exp(models["regressor"].predict(X_new)[0]) / 1e4
tier = models["classifier"].predict(X_new)[0]
proba = dict(zip(models["classifier"].classes_, models["classifier"].predict_proba(X_new)[0]))
last_t = last["yield_hg_ha"] / 1e4

st.title("Crop Yield Forecaster")
st.markdown(f"Forecast of next season's yield for **{crop}** in **{country}**, "
            f"using a Random Forest trained on FAO / World Bank data (1990–{int(df['Year'].max())}).")

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{int(last['Year'])} actual", f"{last_t:.2f} t/ha")
c2.metric(f"{next_year} forecast", f"{pred_t:.2f} t/ha", f"{(pred_t / last_t - 1) * 100:+.1f}% vs {int(last['Year'])}")
c3.metric("Season tier", tier)
c3.caption(f"{proba[tier]:.0%} probability")
effect = round((pred_t / base_t - 1) * 100, 1) + 0.0   # + 0.0 turns -0.0 into 0.0
c4.metric("What-if effect", f"{effect:+.1f}%")
c4.caption("vs. the no-change forecast" if (temp_delta or pest_pct) else "Move the sliders on the left")

# ---------- Chart: history + forecast ----------
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist["Year"], y=hist["yield_hg_ha"] / 1e4, mode="lines+markers", name="Actual",
                         line=dict(color="#2e7d32"), hovertemplate="%{x}: %{y:.2f} t/ha<extra></extra>"))
fig.add_trace(go.Scatter(x=[last["Year"], next_year], y=[last_t, pred_t], mode="lines+markers", name="Forecast",
                         line=dict(color="#ef6c00", dash="dash"), marker=dict(size=[0, 12]),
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

# ---------- About ----------
with st.expander("How good is the model, and what are its limits?"):
    st.markdown("""
- **Accuracy:** tested on 2009–2013, years it never saw in training, the model explains **96.9%** of the
  variation in yield (R²) with an average error of about **12%**.
- **Honest comparison:** simply repeating last season's yield is already a strong forecast. The model beats
  that baseline by about 6% on large errors (RMSE): useful, but not magic.
- **What-if sliders show the model's sensitivity, not cause and effect.** Within a country, temperature varied by
  less than about 1 °C in the data, so large changes are outside what the model has seen.
- **Data:** country-level averages only, with no year-by-year rainfall or irrigation, ending in 2013.
""")
    st.markdown("Built as an end-to-end ML course project: preprocessing, association rules, regression, "
                "classification, clustering and model comparison. See the notebook in the repository for the full analysis.")
