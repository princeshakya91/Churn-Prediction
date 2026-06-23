"""
Feature engineering — adds derived features on top of the cleaned dataset.
Run AFTER preprocess.py, BEFORE model training.
"""

import pandas as pd
import numpy as np


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Charge per month of tenure (avg spend rate)
    df["ChargePerTenure"] = df["TotalCharges"] / (df["tenure"] + 1)

    # Monthly vs average spend ratio (deviation from personal average)
    df["MonthlyVsAvg"] = df["MonthlyCharges"] / (df["ChargePerTenure"] + 1e-5)

    # Number of services subscribed
    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies"
    ]
    # These are already label-encoded (0/1) after preprocess
    existing = [c for c in service_cols if c in df.columns]
    df["NumServices"] = df[existing].sum(axis=1)

    # Tenure buckets (new customer, mid, long-term)
    df["TenureBucket"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 36, 72],
        labels=[0, 1, 2],
        include_lowest=True
    ).astype(int)

    print(f"Added 4 new features. Final shape: {df.shape}")
    return df


if __name__ == "__main__":
    df = pd.read_csv("data/processed/churn_processed.csv")
    df = add_features(df)
    df.to_csv("data/processed/churn_features.csv", index=False)
    print("Feature-engineered data saved.")
