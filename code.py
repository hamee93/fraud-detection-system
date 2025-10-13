# ===========================
# Fraud Detection System
# ===========================

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile # Import zipfile

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, ConfusionMatrixDisplay

# Set plot style
sns.set_style("whitegrid")

# 2. Load Dataset
# Unzip the dataset first if it's zipped
try:
    with zipfile.ZipFile("creditcard.csv.zip", 'r') as zip_ref:
        zip_ref.extractall(".")
    df = pd.read_csv("creditcard.csv") # Load from the current directory after unzipping
except FileNotFoundError:
    # If the zip file is not found, try loading the csv directly (if it's already unzipped)
    try:
        df = pd.read_csv("creditcard.csv")
    except FileNotFoundError:
        print("Error: creditcard.csv or creditcard.csv.zip not found. Please upload the dataset.")
        exit() # Exit or handle the error appropriately if the file is not found


print("Dataset Shape:", df.shape)
print(df.head())
print("\nClass Distribution:\n", df['Class'].value_counts())

# 3. Exploratory Data Analysis (EDA)
plt.figure(figsize=(6,4))
sns.countplot(x='Class', data=df)
plt.title("Fraud (1) vs Non-Fraud (0)")
plt.show()

plt.figure(figsize=(10,4))
sns.histplot(df['Amount'], bins=50, kde=True)
plt.title("Transaction Amount Distribution")
plt.show()

# 4. Data Preprocessing
X = df.drop("Class", axis=1)
y = df["Class"]

# Handle missing values in 'Class' if any
if y.isnull().any():
    print("Warning: Missing values found in the 'Class' column. Dropping rows with NaNs in 'Class'.")
    df.dropna(subset=['Class'], inplace=True)
    X = df.drop("Class", axis=1)
    y = df["Class"]


# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train Random Forest Model
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)

# 6. Predictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

# 7. Evaluation
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
ConfusionMatrixDisplay(cm).plot(cmap="Blues")
plt.show()

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

roc_score = roc_auc_score(y_test, y_proba)
print("ROC-AUC Score:", roc_score)

# 8. Feature Importance
feature_importance = model.feature_importances_
features = df.drop("Class", axis=1).columns

importance_df = pd.DataFrame({'Feature': features, 'Importance': feature_importance})
importance_df = importance_df.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x='Importance', y='Feature', data=importance_df)
plt.title("Feature Importance - Random Forest")
plt.show()

# 9. Save the trained model (optional)
import joblib
joblib.dump(model, "fraud_detection_model.pkl")
print("Trained model saved as 'fraud_detection_model.pkl'")
