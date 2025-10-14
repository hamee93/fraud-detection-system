import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay
)

# ===========================
# Fraud Detection Dashboard
# ===========================

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

st.title("🛡️ Credit Card Fraud Detection System")
st.markdown("### Detect fraudulent transactions using Machine Learning (Random Forest)")

# Sidebar
st.sidebar.header("📁 Upload Transaction Data")
uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])

st.sidebar.header("📦 Upload Training Data (creditcard.csv)")
training_file = st.sidebar.file_uploader("Upload the creditcard.csv for training", type=["csv"])


if uploaded_file and training_file:
    # Load uploaded data
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Uploaded Data Preview")
    st.dataframe(df.head(), use_container_width=True)

    # Load training data
    train_df = pd.read_csv(training_file)

    # Prepare features
    X_upload = df.drop("Class", axis=1, errors="ignore")
    scaler = StandardScaler()
    X_train = train_df.drop("Class", axis=1)
    y_train = train_df["Class"]
    X_train_scaled = scaler.fit_transform(X_train)

    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    model.fit(X_train_scaled, y_train)

    # Predict on uploaded data
    X_upload_scaled = scaler.transform(X_upload)
    predictions = model.predict(X_upload_scaled)
    df["Fraud_Prediction"] = predictions

    # Show summary
    fraud_count = sum(predictions)
    nonfraud_count = len(predictions) - fraud_count

    st.markdown("## 🧾 Fraud Prediction Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", len(predictions))
    col2.metric("Fraudulent", fraud_count)
    col3.metric("Legitimate", nonfraud_count)

    # Visualization
    st.markdown("## 📈 Fraud vs Non-Fraud Transactions")
    fig, ax = plt.subplots()
    sns.countplot(x=df["Fraud_Prediction"], palette=["#00C853", "#D50000"], ax=ax)
    plt.title("Predicted Fraud Distribution")
    plt.xlabel("Fraud Prediction (0=Legit, 1=Fraud)")
    plt.ylabel("Count")
    st.pyplot(fig)

    # Evaluation (if ground truth available)
    if "Class" in df.columns:
        st.markdown("## 🧠 Model Evaluation (with Ground Truth)")
        y_true = df["Class"]
        y_pred = df["Fraud_Prediction"]
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, output_dict=True)
        auc = roc_auc_score(y_true, y_pred)

        # Confusion Matrix
        st.write("### Confusion Matrix")
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

        # Classification report
        st.write("### Classification Report")
        st.json(report)
        st.metric("ROC-AUC Score", f"{auc:.4f}")

    st.success("✅ Fraud Detection Completed Successfully!")

elif uploaded_file and not training_file:
    st.info("👈 Please upload the training data (creditcard.csv) in the sidebar.")

else:
    st.info("👈 Upload both transaction and training CSV files in the sidebar to begin.")
    st.markdown(
        "You can use the [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)"
    )

st.markdown("---")
st.caption("Developed by [Your Name] | Data Science Mini Project")
