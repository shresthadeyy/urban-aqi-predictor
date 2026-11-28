import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# Load trained model and dataset
with open("aqi_model.pkl", "rb") as f:
    model = pickle.load(f)

df = pd.read_csv("urban_air_quality_data.csv")

st.set_page_config(page_title="Urban AQI Predictor", layout="centered")
st.title("Urban Air Quality Index (AQI) Predictor")
st.write("Machine Learning model predicting AQI from particulate matter, gas concentrations, and weather parameters.")

st.sidebar.header("Input Sensor Readings")
pm25 = st.sidebar.slider("PM2.5 (µg/m³)", 10.0, 350.0, 95.0)
pm10 = st.sidebar.slider("PM10 (µg/m³)", 20.0, 500.0, 160.0)
no2 = st.sidebar.slider("NO2 (µg/m³)", 5.0, 150.0, 45.0)
so2 = st.sidebar.slider("SO2 (µg/m³)", 2.0, 80.0, 18.0)
co = st.sidebar.slider("CO (mg/m³)", 0.1, 5.0, 1.2)
temp = st.sidebar.slider("Temperature (°C)", 5.0, 45.0, 26.0)
humidity = st.sidebar.slider("Humidity (%)", 15.0, 95.0, 60.0)

input_data = pd.DataFrame([[pm25, pm10, no2, so2, co, temp, humidity]],
                          columns=['PM2_5', 'PM10', 'NO2', 'SO2', 'CO', 'Temperature', 'Humidity'])

prediction = model.predict(input_data)[0]

# Categorize AQI severity
if prediction <= 50:
    category = "Good"
elif prediction <= 100:
    category = "Satisfactory"
elif prediction <= 200:
    category = "Moderate"
elif prediction <= 300:
    category = "Poor"
else:
    category = "Very Poor / Severe"

st.subheader(f"Predicted AQI: {prediction:.1f} ({category})")

# Show Feature Importance Chart
st.subheader("Model Feature Importance")
fig, ax = plt.subplots()
importances = pd.Series(model.feature_importances_, index=input_data.columns).sort_values()
importances.plot(kind='barh', ax=ax, color='#2b6cb0')
ax.set_xlabel("Relative Importance")
st.pyplot(fig)