# dashboard.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="Beneficiary Credit Scoring", layout="wide")

model = joblib.load("credit_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")
st.title("Beneficiary Credit Scoring Dashboard")


uploaded_file = st.file_uploader("Upload CSV with new beneficiaries", type="csv")

if uploaded_file is not None:
    new_df = pd.read_csv(uploaded_file)
    st.write("New Data Preview:")
    st.dataframe(new_df)

    new_df["on_time_ratio"] = new_df["on_time_payments"] / new_df["total_payments"]
    X_new = new_df[features]
    X_new_scaled = scaler.transform(X_new)

    probs = model.predict_proba(X_new_scaled)[:,1] 
    new_df["repayment_score"] = (1 - probs) * 100  
    
    new_df["income_need_score"] = new_df["loan_amount"].apply(lambda x: 70 if x < 20000 else 40)

    
    new_df["CBCS"] = 0.7*new_df["repayment_score"] + 0.3*new_df["income_need_score"]
    def risk_band(score):
        if score >= 75:
            return "Low Risk - High Need"
        elif score >= 50:
            return "Medium Risk"
        else:
            return "High Risk"
    new_df["risk_band"] = new_df["CBCS"].apply(risk_band)

    st.subheader("Predicted Scores & Risk Bands")
    st.dataframe(new_df[["beneficiary_id", "repayment_score", "income_need_score", "CBCS", "risk_band"]])

    st.subheader("CBCS Distribution")
    st.bar_chart(new_df[["beneficiary_id","CBCS"]].set_index("beneficiary_id"))
