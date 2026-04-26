# Loan Prediction Model

## Overview

This project builds a machine learning model to predict whether a loan application will be approved or rejected based on applicant financial and demographic data.

The goal is to support **risk-aware decision-making** by identifying patterns associated with loan default and approval outcomes.

---

## Problem Statement

Financial institutions must balance **growth (approving loans)** with **risk management (avoiding defaults)**.

This project answers:

* Which applicants are likely to be approved?
* What factors most strongly influence loan decisions?
* How can we reduce the risk of approving high-risk applicants?

---

## Dataset

* Source: Loan application dataset (academic / Kaggle-style dataset)
* Observations: ~11,000 records
* Features include:

  * `person_age`
  * `credit_score`
  * `loan_int_rate`
  * `loan_percent_income`
  * `previous_loan_defaults_on_file`
  * `person_home_ownership`
  * and others

---

## Approach

### 1. Data Cleaning

* Removed unrealistic age outliers (kept range: 18–100)
* Checked distributions and data quality

### 2. Exploratory Data Analysis (EDA)

* Identified strong relationships between:

  * Previous defaults and loan rejection
  * Credit score and approval likelihood
* Used box plots, KDE plots, and categorical comparisons

### 3. Feature Engineering

* Standardized numerical variables using `StandardScaler`
* Applied one-hot encoding to categorical features

### 4. Model

* Algorithm: **Logistic Regression**
* Train-test split: 80/20 with stratification
* Reason: interpretable baseline model for classification

---

## Results

| Metric    | Score |
| --------- | ----: |
| Accuracy  |  0.89 |
| Precision |  0.77 |
| Recall    |  0.75 |
| F1 Score  |  0.76 |

![Confusion Matrix](outputs/figures/confusion_matrix.png)
*The model performs strongly on the "Rejected" class, with higher precision and recall compared to the "Approved" class.*


### Interpretation

* The model performs strongly overall
* Recall (0.75) indicates reasonable ability to identify approved loans
* Precision (0.77) shows controlled false approvals

---

## Key Insights

### 1. Previous Loan Defaults (Strongest Predictor)

* Applicants with prior defaults are **significantly less likely** to be approved
* Aligns with real-world credit risk practices

### 2. Credit Score Matters (as expected)

* Higher credit scores strongly correlate with approval

### 3. Counter-Intuitive Findings

* `loan_percent_income` showed a **positive relationship with approval**
* `person_home_ownership_OWN` showed a **negative relationship**

These suggest:

* Possible dataset bias
* Feature interactions not captured by the model
* Need for deeper investigation or more advanced models

---

## Project Structure

```
loan-prediction-project/
│
├── data/                # Dataset (or link to dataset)
├── notebooks/           # EDA and visual exploration
├── src/                 # Modular ML pipeline
│   ├── data.py
│   ├── preprocess.py
│   ├── model.py
│   ├── evaluate.py
│   └── features.py
│
├── main.py              # End-to-end pipeline
├── requirements.txt
└── README.md
```

---

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

## Limitations

* Only one model (Logistic Regression) was used
* No hyperparameter tuning
* Potential class imbalance not explicitly handled
* Some feature relationships require deeper validation

---

## Future Improvements

* Add tree-based models (Random Forest, XGBoost)
* Perform hyperparameter tuning
* Handle class imbalance (e.g., SMOTE or class weights)
* Add ROC curve and AUC analysis
* Deploy as a simple API or dashboard

---

## Takeaway

This project demonstrates an **end-to-end machine learning workflow**:

* Data cleaning
* Feature engineering
* Model building
* Evaluation
* Interpretation

More importantly, it highlights the ability to move beyond metrics and **critically analyze model behavior**, which is essential in real-world decision systems.

---
