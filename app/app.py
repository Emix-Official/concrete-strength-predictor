import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Concrete Strength Predictor", page_icon="🏗️", layout="centered")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best_model.joblib")

# Must match the columns the model was trained on (same names, same order).
BASE_FEATURES = ["Cement", "Slag", "FlyAsh", "Water", "Superplasticizer",
                 "CoarseAggregate", "FineAggregate", "Age"]

# Set True if Member 5's pipeline trains on the engineered features too.
USE_ENGINEERED = False


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if USE_ENGINEERED:
        df["WaterCementRatio"] = df["Water"] / df["Cement"].replace(0, 1e-9)
        df["TotalBinder"] = df["Cement"] + df["Slag"] + df["FlyAsh"]
    return df


@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


def dummy_predict(r):
    # Placeholder until the real model exists. NOT a real prediction.
    s = (0.10 * r["Cement"] + 0.08 * r["Slag"] + 0.05 * r["FlyAsh"]
         - 0.20 * r["Water"] + 0.20 * r["Superplasticizer"]
         + 6 * (r["Age"] ** 0.3) - 20)
    return max(s, 2.0)


model = load_model()

st.title("🏗️ Concrete Compressive Strength Predictor")
st.caption("Enter the mix design and curing age to predict compressive strength (MPa).")

if model is None:
    st.warning("No trained model found in `models/best_model.joblib`. Showing a demo estimate only.")

col1, col2 = st.columns(2)
with col1:
    cement = st.number_input("Cement (kg/m³)", 0.0, 600.0, 280.0, 1.0)
    slag = st.number_input("Blast Furnace Slag (kg/m³)", 0.0, 400.0, 70.0, 1.0)
    fly_ash = st.number_input("Fly Ash (kg/m³)", 0.0, 250.0, 50.0, 1.0)
    water = st.number_input("Water (kg/m³)", 100.0, 260.0, 180.0, 1.0)
with col2:
    sp = st.number_input("Superplasticizer (kg/m³)", 0.0, 35.0, 6.0, 0.1)
    coarse = st.number_input("Coarse Aggregate (kg/m³)", 700.0, 1200.0, 970.0, 1.0)
    fine = st.number_input("Fine Aggregate (kg/m³)", 550.0, 1000.0, 770.0, 1.0)
    age = st.number_input("Age (days)", 1, 365, 28, 1)

if st.button("Predict Strength", type="primary"):
    row = {"Cement": cement, "Slag": slag, "FlyAsh": fly_ash, "Water": water,
           "Superplasticizer": sp, "CoarseAggregate": coarse,
           "FineAggregate": fine, "Age": age}
    if cement == 0:
        st.error("Cement can't be 0.")
    else:
        if model is not None:
            X = build_features(pd.DataFrame([row])[BASE_FEATURES])
            pred = float(model.predict(X)[0])
        else:
            pred = dummy_predict(row)
        st.metric("Predicted Compressive Strength", f"{pred:.2f} MPa")
        st.caption(f"Water/Cement ratio: {water / cement:.2f}")
        if water / cement > 0.8:
            st.info("High water/cement ratio, expect lower strength.")
