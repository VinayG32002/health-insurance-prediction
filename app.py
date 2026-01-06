import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Insurance Prediction", layout="centered")
st.title("Health Insurance Payment Prediction")

required_files = [
    "best_model.pkl",
    "scaler.pkl",
    "label_encoder_gender.pkl",
    "label_encoder_diabetic.pkl",
    "label_encoder_smoker.pkl"
]

missing_files = [f for f in required_files if not os.path.exists(f)]

if missing_files:
    st.error("Missing required files:")
    for f in missing_files:
        st.write(f"- {f}")
    st.stop()

model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
le_gender = joblib.load("label_encoder_gender.pkl")
le_diabetic = joblib.load("label_encoder_diabetic.pkl")
le_smoker = joblib.load("label_encoder_smoker.pkl")

with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 0, 100, 30)
        bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
        children = st.number_input("Number of Children", 0, 8, 0)

    with col2:
        bloodpressure = st.number_input("Blood Pressure", 60, 200, 120)
        gender = st.selectbox("Gender", le_gender.classes_)
        diabetic = st.selectbox("Diabetic", le_diabetic.classes_)
        smoker = st.selectbox("Smoker", le_smoker.classes_)

    submitted = st.form_submit_button("Predict Payment")

if submitted:
    input_data = pd.DataFrame([{
        "age": age,
        "bmi": bmi,
        "children": children,
        "bloodpressure": bloodpressure,
        "gender": gender,
        "diabetic": diabetic,
        "smoker": smoker
    }])

input_data["gender"] = le_gender.transform(input_data["gender"])
input_data["diabetic"] = le_diabetic.transform(input_data["diabetic"])
input_data["smoker"] = le_smoker.transform(input_data["smoker"])

num_cols = ["age", "bmi", "bloodpressure", "children"]
input_data[num_cols] = scaler.transform(input_data[num_cols])

input_data = input_data[
    ['age', 'gender', 'bmi', 'bloodpressure', 'diabetic', 'children', 'smoker']
]

prediction = model.predict(input_data)[0]

st.success(f"Estimated Insurance Payment Amount: ₹{prediction:,.2f}")

