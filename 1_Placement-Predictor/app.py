import streamlit as st
import numpy as np
import joblib


model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Placement Predictor", page_icon="🎓")

st.title(" Placement Predictor")
st.write(
    "Enter a student's CGPA and IQ to predict whether they are "
    "likely to be placed."
)

cgpa = st.number_input("CGPA (e.g. 7.5)", min_value=0.0, max_value=10.0, value=7.0, step=0.1)
iq = st.number_input("IQ (e.g. 110)", min_value=0.0, max_value=200.0, value=100.0, step=1.0)

if st.button("Predict"):
    input_data = np.array([[cgpa, iq]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.success(f" Likely to be PLACED (confidence: {probability:.0%})")
    else:
        st.error(f" Likely NOT to be placed (confidence: {1 - probability:.0%})")

st.caption(
    "This is a toy model trained on a small synthetic dataset "
)
