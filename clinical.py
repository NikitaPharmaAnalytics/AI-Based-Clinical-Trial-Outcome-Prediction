import streamlit as st
import pandas as pd
import joblib

# Load your saved model
saved = joblib.load("best_clinical_trial_model.pkl")
model = saved["model"]
preprocessor = saved["preprocessor"]

st.title("Clinical Trial Outcome Prediction")
st.write("Enter the trial details and click Predict.")

# Enter trial details
study_type = st.selectbox("Study Type", ["INTERVENTIONAL", "OBSERVATIONAL"])
phase = st.selectbox("Phase", ["PHASE1", "EARLY_PHASE1", "PHASE2", "PHASE3", "PHASE4", "NA", "Unknown"])
enrollment = st.number_input("Enrollment", min_value=1, value=100)
sponsor_class = st.selectbox("Sponsor Class", ["INDUSTRY", "NIH", "OTHER_GOVERNMENT", "OTHER"])
intervention_type = st.selectbox("Intervention Type", ["DRUG", "BIOLOGICAL", "DEVICE", "BEHAVIORAL", "PROCEDURE", "OTHER"])
allocation = st.selectbox("Allocation", ["RANDOMIZED", "NON_RANDOMIZED", "NA", "Unknown"])
masking = st.selectbox("Masking", ["SINGLE", "DOUBLE", "NONE", "QUADRUPLE", "NA", "Unknown"])
primary_purpose = st.selectbox("Primary Purpose", ["TREATMENT", "DIAGNOSTIC", "SUPPORTIVE_CARE", "OTHER", "PREVENTION", "NA", "Unknown"])
number_of_arms = st.number_input("Number of Arms", min_value=1, value=2)
start_year = st.number_input("Start Year", min_value=1900, max_value=2100, value=2024)
countries_count = st.number_input("Countries Count", min_value=1, value=1)

if st.button("Predict"):
    trial = pd.DataFrame([{
        "Study_Type": study_type,
        "Phase": phase,
        "Enrollment": enrollment,
        "Sponsor_Class": sponsor_class,
        "Intervention_Type": intervention_type,
        "Allocation": allocation,
        "Masking": masking,
        "Primary_Purpose": primary_purpose,
        "Number_of_Arms": number_of_arms,
        "Start_Year": start_year,
        "Countries_Count": countries_count
    }])

    # Arrange columns in the same order used during training
    trial = trial[saved.get("feature_columns", trial.columns.tolist())]

    trial_ready = preprocessor.transform(trial)
    prediction = model.predict(trial_ready)[0]

    if prediction == 1:
        st.error("Predicted Outcome: Discontinued")
    else:
        st.success("Predicted Outcome: Completed")

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(trial_ready)[0]
        st.write("Completed probability:", round(float(probability[0]) * 100, 2), "%")
        st.write("Discontinued probability:", round(float(probability[1]) * 100, 2), "%")

st.caption("Educational project using synthetic data. Not for real clinical decisions.")


