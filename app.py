import json
import numpy as np
import pandas as pd
import streamlit as st
from joblib import load

ARTIFACTS = "artifacts"

@st.cache_resource
def load_artifacts():
    preprocessor = load(f"{ARTIFACTS}/preprocessor.pkl")
    model = load(f"{ARTIFACTS}/model.pkl")
    thr = 0.5
    metrics = {}
    try:
        with open(f"{ARTIFACTS}/metrics.json", "r") as f:
            metrics = json.load(f)
            thr = metrics.get("chosen_threshold", 0.5)
    except FileNotFoundError:
        pass
    return preprocessor, model, thr, metrics

st.title("Stroke Risk Predictor (Demo)")
st.caption("Educational demo only — not for clinical decisions.")

preprocessor, model, thr, metrics = load_artifacts()
if metrics:
    st.write("Validation metrics:", metrics)

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=0, max_value=120, value=45)
    hypertension = st.selectbox("Hypertension (0/1)", [0, 1], index=0)
    heart_disease = st.selectbox("Heart disease (0/1)", [0, 1], index=0)
    avg_glucose_level = st.number_input("Avg glucose level", min_value=0.0, value=95.0)
with col2:
    bmi = st.number_input("BMI", min_value=0.0, value=27.0)
    gender = st.selectbox("Gender", ["Male", "Female", "Other"], index=1)
    ever_married = st.selectbox("Ever married", ["No", "Yes"], index=1)
    Residence_type = st.selectbox("Residence type", ["Urban", "Rural"], index=0)

work_type = st.selectbox("Work type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"], index=0)
smoking_status = st.selectbox("Smoking status", ["never smoked", "formerly smoked", "smokes", "Unknown"], index=3)

if st.button("Predict"):
    row = pd.DataFrame([{
        "gender": gender,
        "age": age,
        "hypertension": int(hypertension),
        "heart_disease": int(heart_disease),
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": Residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status
    }])
    X = preprocessor.transform(row)
    p = model.predict_proba(X)[:, 1][0]
    pred = int(p >= thr)
    st.metric("Stroke probability", f"{p:.3f}")
    st.write("Predicted class:", "**Stroke**" if pred == 1 else "No stroke")
    st.caption(f"Decision threshold = {thr:.2f}")
