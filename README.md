# SentinelPay — Financial Fraud Detection System

An end-to-end machine learning application for detecting fraudulent credit card transactions, featuring leak-free preprocessing with SMOTE, comparative model evaluation tailored to severe class imbalance, and a dark-navy Streamlit security dashboard.

## Project Structure

```text
fraud_detection/
├── app.py                  # Streamlit dashboard (EDA, Model Comparison, Prediction, Pipeline)
├── preprocessing.py        # Dataset loading, synthetic generator, cleaning, stratified split, scaling, SMOTE
├── eda.py                  # Fraud KPIs and interactive Plotly + Seaborn/Matplotlib visualizations
├── model_training.py       # Trains Logistic Regression, Random Forest, and Isolation Forest; saves artifacts
├── fraud_prediction.py     # Input validation, saved artifact loading, fraud risk scoring
├── requirements.txt        # Python dependencies
├── README.md               # Documentation & setup instructions
├── data/                   # Dataset folder (creditcard.csv and/or synthetic_creditcard.csv)
└── models/                 # Persisted models, scaler, metrics JSON, and test samples
```

## Dataset Setup

### Option 1: Kaggle European Credit Card Fraud Dataset (Recommended)
1. Visit the [Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Download and extract `creditcard.csv` (`Time`, `V1`–`V28`, `Amount`, `Class`).
3. Place `creditcard.csv` inside the `data/` folder:
   ```text
   fraud_detection/data/creditcard.csv
   ```
4. Re-run `python model_training.py` (or click **Train / Retrain Models** inside the **Dataset & Pipeline** tab).

### Option 2: Built-In Synthetic Test Dataset
If `data/creditcard.csv` is not present, the system automatically generates and uses `data/synthetic_creditcard.csv` (5,000 transactions with realistic class imbalance and feature distributions) so you can run, test, and explore every component immediately.

## Methodology & Leakage Prevention

- **Data Quality & Deduplication**: Missing target values and exact duplicate rows are removed before splitting.
- **Stratified Split**: 80/20 train-test split preserving the original fraud ratio in both sets.
- **Leak-Free Imputation & Scaling**: `SimpleImputer(strategy="median")` and `StandardScaler()` are fitted **only on the training split** and applied to the test set and live inference inputs.
- **Version-Matched Artifacts**: Saved models record their scikit-learn version. If artifacts from another or unrecorded version are loaded, the app retrains them in the current environment to avoid incompatible serialized estimator state.
- **SMOTE on Training Data Only**: Synthetic Minority Over-sampling Technique (`SMOTE`) balances the training set for supervised models; the test set remains untouched to reflect real-world class imbalance.
- **Imbalanced Evaluation**: Models are evaluated on **Precision**, **Recall**, **F1-score**, **ROC-AUC**, and **Confusion Matrices** rather than relying on accuracy alone.

## Installation & Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Generate synthetic data & train/save all models
python model_training.py

# 3. Launch the Streamlit dashboard
streamlit run app.py
```

## Disclaimer

All fraud classifications, probabilities, and risk tiers produced by this system are statistical estimates from machine learning models—not confirmed fraud determinations. Always pair model outputs with human review and verification workflows.
