# app.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from datetime import datetime
import pytz
import time

# ===============================
# 1. LIVE CLOCK (Top Right)
# ===============================
clock_placeholder = st.empty()
def update_clock():
    ist = pytz.timezone('Asia/Kolkata')
    now = datetime.now(ist).strftime("%B %d, %Y %I:%M %p IST")
    with clock_placeholder.container():
        st.markdown(
            f"""
            <div style="text-align:right; color:#555; font-size:0.9rem; margin-bottom:10px; font-family:Arial;">
                Current time: {now} | Country: IN
            </div>
            """,
            unsafe_allow_html=True
        )

# Auto-refresh every 30 seconds
if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = time.time()

if time.time() - st.session_state.last_refresh > 30:
    st.session_state.last_refresh = time.time()
    st.rerun()

# ===============================
# 2. CLIMATE ZONE MAPPING
# ===============================
STATE_ZONE = {
    "Tamil Nadu": "Coastal", "Kerala": "Coastal", "Andhra Pradesh": "Coastal",
    "Odisha": "Coastal", "West Bengal": "Coastal",
    "Telangana": "Inland", "Maharashtra": "Inland", "Karnataka": "Inland",
    "Madhya Pradesh": "Humid Subtropical", "Chhattisgarh": "Humid Subtropical",
    "Jharkhand": "Humid Subtropical", "Bihar": "Humid Subtropical",
    "Uttar Pradesh": "Humid Subtropical",
    "Haryana": "Semi-Arid (North)", "Punjab": "Semi-Arid (North)",
}

# ===============================
# 3. LOAD MODEL & DATA
# ===============================
@st.cache_resource
def load_model():
    try:
        model = joblib.load("stacking_model.pkl")
        selected_features = joblib.load("selected_features.pkl")
        return model, selected_features
    except Exception as e:
        st.error(f"Model load error: {e}")
        return None, None

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("india_rainfall_stationwise_2014_2024 (1).csv")
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"])
        return df
    except Exception as e:
        st.error(f"CSV load error: {e}")
        return None

model, selected_features = load_model()
df = load_data()
if df is None or model is None:
    st.stop()

# ===============================
# 4. FEATURE ENGINEERING
# ===============================
def engineer_features(station_df):
    station_df = station_df.sort_values("Date").copy()
    station_df["PRECTOTCORR_roll3_mean"] = station_df["PRECTOTCORR"].rolling(3, min_periods=1).mean()
    station_df["PRECTOTCORR_roll7_mean"] = station_df["PRECTOTCORR"].rolling(7, min_periods=1).mean()
    station_df["PRECTOTCORR_roll3_std"]  = station_df["PRECTOTCORR"].rolling(3, min_periods=1).std().fillna(0)
    station_df["PRECTOTCORR_roll7_std"]  = station_df["PRECTOTCORR"].rolling(7, min_periods=1).std().fillna(0)
    if len(station_df) >= 3:
        hw = SimpleExpSmoothing(station_df["PRECTOTCORR"], initialization_method="legacy-heuristic").fit(smoothing_level=0.2, optimized=False)
        station_df["PRECTOTCORR_holtwinters"] = hw.fittedvalues
    else:
        station_df["PRECTOTCORR_holtwinters"] = station_df["PRECTOTCORR"]
    return station_df

# ===============================
# 5. PREPARE INPUT
# ===============================
def prepare_input_data(city_row, temp, precipitation, humidity, pressure,
                       specific_humidity, solar_radiation, clearness_index, rain_today):
    city_hist = df[df["City"] == location].copy()
    new_row = {
        "Date": city_hist["Date"].max() + pd.Timedelta(days=1),
        "City": location, "T2M": float(temp), "PRECTOTCORR": float(precipitation),
        "RH2M": float(humidity), "PS": float(pressure), "QV2M": float(specific_humidity),
        "ALLSKY_SFC_SW_DWN": float(solar_radiation), "ALLSKY_KT": float(clearness_index),
        "RainToday": int(rain_today),
        "Latitude": city_row.get("Latitude", 20.59), "Longitude": city_row.get("Longitude", 78.96),
    }
    city_hist = pd.concat([city_hist, pd.DataFrame([new_row])], ignore_index=True)
    city_hist = engineer_features(city_hist)
    latest = city_hist.iloc[-1]
    return pd.DataFrame([latest[selected_features].values], columns=selected_features)

# ===============================
# 6. UI: TITLE + CLOCK
# ===============================
st.set_page_config(page_title="RainSense", layout="wide")
st.markdown("<h1 style='color:#0066cc; text-align:center; margin-bottom:8px;'>RainSense: AI Forecast</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#555; margin-bottom:20px;'>Enter weather conditions to predict tomorrow's rainfall</p>", unsafe_allow_html=True)

# Update clock
update_clock()

# ===============================
# 7. INPUTS: 2 COLUMNS
# ===============================
st.markdown("### Enter Weather Conditions")
col_a, col_b = st.columns(2)

with col_a:
    available_states = [s for s in STATE_ZONE.keys() if s in df["City"].unique()]
    location = st.selectbox("State", options=available_states)
    temp = st.number_input("Temperature (°C)", -50.0, 60.0, 29.5, 0.1)
    humidity = st.number_input("Relative Humidity (%)", 0.0, 100.0, 72.0, 0.5)
    pressure = st.number_input("Pressure (hPa)", 800.0, 1200.0, 1008.0, 0.5)

with col_b:
    precipitation = st.number_input("Precipitation (mm)", 0.0, 1000.0, 3.5, 0.1)
    specific_humidity = st.number_input("Specific Humidity", 0.0, 0.05, 0.012, 0.001)
    solar_radiation = st.number_input("Solar Radiation (W/m²)", 0.0, 1000.0, 380.0, 1.0)
    clearness_index = st.number_input("Clearness Index", 0.0, 1.0, 0.55, 0.01)

rain_today = st.radio("Was there rain today?", ["No", "Yes"], horizontal=True, index=1)
predict_button = st.button("Get Prediction", type="primary", use_container_width=True)

# ===============================
# 8. OUTPUT: CLEAN & PROFESSIONAL (NO RAIN DROPLETS)
# ===============================
if predict_button:
    city_data = df[df["City"] == location]
    if city_data.empty:
        st.error("No data for this state")
    else:
        input_df = prepare_input_data(
            city_data.iloc[-1], temp, precipitation, humidity, pressure,
            specific_humidity, solar_radiation, clearness_index, 1 if rain_today == "Yes" else 0
        )
        prob = model.predict_proba(input_df)[:, 1][0]
        category = "No Rain" if prob < 0.4 else "Light Rain" if prob < 0.6 else "Heavy Rain"
        zone = STATE_ZONE.get(location, "Unknown")

        st.markdown(
            f"""
            <div style="background:#f0f8ff; padding:25px; border-radius:15px; border-left:6px solid #0066cc; margin-top:20px;">
                <h3 style="margin:8px 0; color:#000;">Location: <strong>{location}</strong></h3>
                <h3 style="margin:8px 0; color:#000;">Climate Zone: <strong>{zone}</strong></h3>
                <h3 style="margin:8px 0; color:#006400;">Prediction: <strong>{category}</strong></h3>
                <h3 style="margin:8px 0; color:#cc0000;">Rain Probability: <strong>{prob*100:.2f}%</strong></h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Your original messages
        if category == "Heavy Rain":
            st.warning("Heavy Rain Alert: Carry an umbrella and plan indoor activities.")
        elif category == "Light Rain":
            st.info("Light Rain Expected: You might see drizzles — stay cautious.")
        else:
            st.success("Clear Weather: Enjoy your day outdoors!")
else:
    st.info("Fill inputs and click **Get Prediction**")