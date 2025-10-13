import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# ===========================
# Fraud Detection Streamlit App
# ===========================

st.set_page_config(page_title="Fraud Detection System", page_icon="🛡️", layout="wide")
st.title("🛡️ Credit Card Fraud Detection System")
st.write("Upload a CSV file containing transactions to detect potential frauds!")

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("fraud_detection_model.pkl")

model = load_model()

# File uploader
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.write("Data Preview:")
    st.dataframe(data.head())

    # Ensure 'Class' column is dropped if present
    X = data.drop("Class", axis=1, errors='ignore')

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Predict fraud
    predictions = model.predict(X_scaled)
    data['Fraud_Prediction'] = predictions
    st.write("Prediction Results:")
    st.dataframe(data.head())

    # Summary statistics
    total_transactions = len(data)
    fraud_count = sum(predictions)
    st.write(f"Total transactions: {total_transactions}")
    st.write(f"Fraudulent transactions detected: {fraud_count}")

    # Visual summary
    st.bar_chart(pd.Series(predictions).value_counts())

    st.success("✅ Fraud detection complete!")
else:
    st.info("📄 Please upload a CSV file to start predictions.")
