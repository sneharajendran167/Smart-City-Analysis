import streamlit as st
import numpy as np
import pandas as pd
import pickle

# -----------------------------
# LOAD MODEL & DATA
# -----------------------------
model = pickle.load(open("rf_model.pkl", "rb"))
df = pd.read_csv("df_clean_air_data.csv")

# -----------------------------
# FEATURES
# -----------------------------
features = ['PM2.5','PM10','NO2','CO','SO2']

# -----------------------------
# AQI CATEGORY
# -----------------------------
def get_bucket(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    else:
        return "Severe"

# -----------------------------
# ADVICE FUNCTION
# -----------------------------
def get_advice(category):
    if category == "Good":
        return "Air quality is good. Enjoy outdoor activities."
    elif category == "Satisfactory":
        return "Air quality is acceptable. Sensitive people should take care."
    elif category == "Moderate":
        return "Limit prolonged outdoor exertion."
    elif category == "Poor":
        return "Avoid outdoor activities."
    elif category == "Very Poor":
        return "Stay indoors. Wear a mask if outside."
    else:
        return "Health alert! Avoid going outside."

# -----------------------------
# COLOR FUNCTION
# -----------------------------
def get_color(category):
    if category == "Good":
        return "#00e400"
    elif category == "Satisfactory":
        return "#9cff00"
    elif category == "Moderate":
        return "#ffff00"
    elif category == "Poor":
        return "#ff7e00"
    elif category == "Very Poor":
        return "#ff0000"
    else:
        return "#8f3f97"

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AQI Predictor",
    page_icon="🌫️",
    layout="centered"
)

st.title("🌫️ Air Quality Prediction System")

# -----------------------------
# SIDEBAR CITY
# -----------------------------
st.sidebar.header("📍 Select City")

city = st.sidebar.selectbox(
    "Choose City",
    sorted(df['City'].dropna().unique())
)

df_city = df[df['City'] == city]

# -----------------------------
# CITY STATS
# -----------------------------
st.subheader(f"City: {city}")

col1, col2, col3 = st.columns(3)
col1.metric("Avg AQI", int(df_city['AQI'].mean()))
col2.metric("Max AQI", int(df_city['AQI'].max()))
col3.metric("Min AQI", int(df_city['AQI'].min()))

# -----------------------------
# INPUT SECTION
# -----------------------------
st.subheader("🔮 Enter Pollution Values")

col1, col2 = st.columns(2)

pm25 = col1.number_input("PM2.5", value=50.0)
pm10 = col2.number_input("PM10", value=80.0)
no2 = col1.number_input("NO2", value=30.0)
co = col2.number_input("CO", value=1.0)
so2 = col1.number_input("SO2", value=10.0)

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("🔍 Predict AQI"):

    input_df = pd.DataFrame(
        [[pm25, pm10, no2, co, so2]],
        columns=features
    )

    prediction = model.predict(input_df)

    aqi_val = int(prediction[0])
    category = get_bucket(aqi_val)

    color = get_color(category)
    advice = get_advice(category)

    # -----------------------------
    # GOOGLE STYLE OUTPUT
    # -----------------------------
    st.markdown(
        f"""
        <div style="
            background-color:{color};
            padding:30px;
            border-radius:15px;
            text-align:center;
            color:black;
            font-family:Arial;
        ">
            <h1 style="font-size:60px;">{aqi_val}</h1>
            <h2>{category}</h2>
            <p style="font-size:18px;">{advice}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.caption("AQI Prediction using Random Forest | Final Year Project")