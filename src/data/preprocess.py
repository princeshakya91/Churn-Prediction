"""
Data preprocessing pipeline for Telco Customer Churn dataset.
Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Fix TotalCharges — it comes in as string with spaces
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Drop customerID — not predictive
    df.drop(columns=["customerID"], inplace=True)

    # Encode target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Replace 'No internet service' / 'No phone service' with 'No'
    cols_to_fix = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "MultipleLines"
    ]
    for col in cols_to_fix:
        df[col] = df[col].replace({"No internet service": "No", "No phone service": "No"})

    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    binary_cols = [
        "gender", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "PaperlessBilling"
    ]
    for col in binary_cols:
        df[col] = LabelEncoder().fit_transform(df[col])

    # One-hot encode multi-class categoricals
    df = pd.get_dummies(df, columns=["InternetService", "Contract", "PaymentMethod"], drop_first=False)

    return df


def split_and_scale(df: pd.DataFrame, target: str = "Churn", test_size: float = 0.2):
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # Save scaler for API use
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(list(X_train.columns), "models/feature_names.pkl")

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Churn rate in train: {y_train.mean():.2%}")
    return X_train, X_test, y_train, y_test


def run_pipeline(raw_path: str = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"):
    df = load_data(raw_path)
    df = clean_data(df)
    df = encode_features(df)
    df.to_csv("data/processed/churn_processed.csv", index=False)
    print("Saved processed data.")
    return split_and_scale(df)


if __name__ == "__main__":
    run_pipeline()
