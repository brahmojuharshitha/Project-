import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Smart Crop Prediction", page_icon="🌱", layout="centered")
st.title("🌱 Agriculture Crop Prediction")
st.write("Enter soil nutrient and weather values to get a machine-learning crop recommendation.")

MODEL_PATH = Path(__file__).parent / "crop_model.pkl"
if not MODEL_PATH.exists():
    st.error("Model not found. Run: python train_model.py")
    st.stop()
model = joblib.load(MODEL_PATH)

c1, c2 = st.columns(2)
with c1:
    n = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=50.0)
    p = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=50.0)
    k = st.number_input("Potassium (K)", min_value=0.0, max_value=250.0, value=50.0)
    temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=55.0, value=25.0)
with c2:
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=70.0)
    ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=100.0)

if st.button("Predict Suitable Crop", type="primary", use_container_width=True):
    sample = pd.DataFrame([[n,p,k,temp,humidity,ph,rainfall]],
        columns=["N","P","K","temperature","humidity","ph","rainfall"])
    prediction = model.predict(sample)[0]
    st.success(f"Recommended crop: **{prediction.replace('_',' ').title()}**")
    if hasattr(model, "predict_proba"):
        confidence = model.predict_proba(sample).max() * 100
        st.caption(f"Model confidence for this input: {confidence:.1f}%")
    st.info("This is an educational decision-support result. Confirm with local soil testing and an agriculture expert before planting.")
st.divider()
st.caption("Model trained using the included demonstration dataset. Replace it with verified local field data for real-world use.")
