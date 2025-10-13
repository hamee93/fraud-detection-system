# 🛡️ Fraud Detection System (Credit Card Transactions)

This project implements a **Fraud Detection System** using **Machine Learning** to detect fraudulent credit card transactions.  
It includes a **Jupyter Notebook** for model development and a **Streamlit app** for real-time predictions.

---

## 🔹 Project Overview

- **Objective:** Detect fraudulent credit card transactions.  
- **Dataset:** [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
- **Approach:** 
  - Exploratory Data Analysis (EDA)
  - Data Preprocessing (Standard Scaling)
  - Random Forest Classifier (with class balancing)
  - Model Evaluation: Confusion Matrix, Classification Report, ROC-AUC Score
  - Feature Importance Visualization


---

## 🚀 Project Workflow
1. **Data Preprocessing**  
   - Standard scaling of features  
   - Train-test split (80-20)  

2. **Model Training**  
   - Random Forest Classifier (handles class imbalance with `class_weight="balanced"`)  

3. **Evaluation**  
   - Confusion Matrix  
   - Classification Report  
   - ROC-AUC Score  

4. **Visualization**  
   - Fraud vs Non-Fraud distribution  
   - Confusion Matrix heatmap  

---

## 📊 Sample Output
- Fraud distribution graph
- Confusion Matrix
- ROC-AUC Score (~0.98 with Random Forest)


---

## 🔹 Future Improvements

- **Use SMOTE or other oversampling techniques for imbalanced data**

- **Try XGBoost / LightGBM / Neural Networks for better accuracy**

- **Add real-time monitoring dashboard in Streamlit**

- **Deploy the app online using Streamlit Cloud or Heroku**
