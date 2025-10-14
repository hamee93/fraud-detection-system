import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# ===========================
# Functions
# ===========================

def load_data(file):
    try:
        return pd.read_csv(file)
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        return None

def train_model(X, y, n_estimators=100, max_depth=None):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X, y)
    return model

def preprocess_data(df, scaler=None, fit_scaler=False):
    X = df.copy()
    if "Class" in X.columns:
        X = X.drop("Class", axis=1)
    if scaler:
        if fit_scaler:
            X_scaled = scaler.fit_transform(X)
        else:
            X_scaled = scaler.transform(X)
        return X_scaled
    else:
        return X.values

def evaluate_model(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)
    auc = roc_auc_score(y_true, y_pred)
    return cm, report, auc

def plot_fraud_distribution(df, column="Fraud_Prediction"):
    fig, ax = plt.subplots()
    sns.countplot(x=df[column], palette=["#00C853", "#D50000"], ax=ax)
    ax.set_title("Fraud vs Non-Fraud Transactions")
    ax.set_xlabel("0 = Legitimate, 1 = Fraud")
    ax.set_ylabel("Count")
    st.pyplot(fig)

def plot_confusion_matrix(cm):
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

# ===========================
# Streamlit App
# ===========================

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")
st.title("🛡️ Credit Card Fraud Detection System")
st.markdown("### Detect fraudulent transactions using Machine Learning (Random Forest)")

# Sidebar
st.sidebar.header("📁 Upload CSV Files")
uploaded_file = st.sidebar.file_uploader("Upload your transaction data CSV", type=["csv"])
training_file = st.sidebar.file_uploader("Upload the training dataset (creditcard.csv)", type=["csv"])

st.sidebar.header("⚙️ Model Parameters")
n_estimators = st.sidebar.number_input("Number of trees (n_estimators)", min_value=10, max_value=1000, value=100, step=10)
max_depth = st.sidebar.number_input("Max depth (0=None)", min_value=0, value=0, step=1)
if max_depth == 0:
    max_depth = None

if uploaded_file and training_file:
    df = load_data(uploaded_file)
    train_df = load_data(training_file)

    if df is not None and train_df is not None:
        st.subheader("📊 Uploaded Data Preview")
        st.dataframe(df.head(), use_container_width=True)
        st.write("**Data Shape:**", df.shape)
        st.write("**Missing Values:**")
        st.dataframe(df.isnull().sum())

        # Prepare training data
        X_train = train_df.drop("Class", axis=1)
        y_train = train_df["Class"]

        scaler = StandardScaler()
        X_train_scaled = preprocess_data(train_df, scaler=scaler, fit_scaler=True)

        # Train model
        with st.spinner("Training model..."):
            model = train_model(X_train_scaled, y_train, n_estimators=n_estimators, max_depth=max_depth)

        # Preprocess uploaded data
        common_cols = X_train.columns.intersection(df.columns)
        if len(common_cols) == 0:
            st.error("Uploaded CSV does not have matching columns with training data.")
        else:
            X_upload_scaled = scaler.transform(df[common_cols])
            predictions = model.predict(X_upload_scaled)
            df["Fraud_Prediction"] = predictions

            # Summary
            fraud_count = predictions.sum()
            nonfraud_count = len(predictions) - fraud_count
            st.markdown("## 🧾 Fraud Prediction Summary")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Transactions", len(predictions))
            col2.metric("Fraudulent", fraud_count)
            col3.metric("Legitimate", nonfraud_count)

            # Visualization
            st.markdown("## 📈 Fraud vs Non-Fraud Transactions")
            plot_fraud_distribution(df)

            # Evaluation (if ground truth available)
            if "Class" in df.columns:
                st.markdown("## 🧠 Model Evaluation (with Ground Truth)")
                y_true = df["Class"]
                y_pred = df["Fraud_Prediction"]
                cm, report, auc = evaluate_model(y_true, y_pred)

                st.write("### Confusion Matrix")
                plot_confusion_matrix(cm)

                st.write("### Classification Report")
                st.json(report)
                st.metric("ROC-AUC Score", f"{auc:.4f}")

            # Download predictions
            st.download_button(
                "💾 Download Predictions",
                data=df.to_csv(index=False),
                file_name="predicted_transactions.csv",
                mime="text/csv"
            )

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
