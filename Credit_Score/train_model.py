import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
import joblib

df = pd.read_csv('data/beneficiary_data_large.csv')

df["on_time_ratio"] = df["on_time_payments"] / df["total_payments"]
features = ["on_time_ratio", "loan_amount", "avg_recharge", "electricity_kwh"]
X = df[features]
y = df["default_flag"]

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression()
model.fit(X_scaled, y)

joblib.dump(model, "credit_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(features, "features.pkl")

print("Model, scaler, and feature list saved successfully!")
