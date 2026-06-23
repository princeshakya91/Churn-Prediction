"""
Unit tests for data preprocessing pipeline.
Run: pytest tests/ -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.preprocess import clean_data, encode_features


@pytest.fixture
def sample_df():
    """Minimal sample matching Telco Churn schema."""
    return pd.DataFrame({
        "customerID":       ["123-ABC", "456-DEF", "789-GHI"],
        "gender":           ["Male", "Female", "Male"],
        "SeniorCitizen":    [0, 1, 0],
        "Partner":          ["Yes", "No", "No"],
        "Dependents":       ["No", "No", "Yes"],
        "tenure":           [1, 34, 60],
        "PhoneService":     ["No", "Yes", "Yes"],
        "MultipleLines":    ["No phone service", "No", "Yes"],
        "InternetService":  ["DSL", "Fiber optic", "No"],
        "OnlineSecurity":   ["No", "Yes", "No internet service"],
        "OnlineBackup":     ["Yes", "No", "No internet service"],
        "DeviceProtection": ["No", "Yes", "No internet service"],
        "TechSupport":      ["No", "No", "No internet service"],
        "StreamingTV":      ["No", "Yes", "No internet service"],
        "StreamingMovies":  ["No", "Yes", "No internet service"],
        "Contract":         ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["Yes", "No", "Yes"],
        "PaymentMethod":    ["Electronic check", "Mailed check", "Bank transfer (automatic)"],
        "MonthlyCharges":   [29.85, 56.95, 53.85],
        "TotalCharges":     ["29.85", "1889.5", " "],   # space = missing
        "Churn":            ["No", "No", "Yes"],
    })


class TestCleanData:
    def test_drops_customer_id(self, sample_df):
        df = clean_data(sample_df)
        assert "customerID" not in df.columns

    def test_churn_is_binary(self, sample_df):
        df = clean_data(sample_df)
        assert set(df["Churn"].unique()).issubset({0, 1})

    def test_total_charges_numeric(self, sample_df):
        df = clean_data(sample_df)
        assert pd.api.types.is_float_dtype(df["TotalCharges"])

    def test_no_service_replaced(self, sample_df):
        df = clean_data(sample_df)
        assert "No internet service" not in df["OnlineSecurity"].values
        assert "No phone service"    not in df["MultipleLines"].values

    def test_no_nulls_after_clean(self, sample_df):
        df = clean_data(sample_df)
        assert df.isnull().sum().sum() == 0


class TestEncodeFeatures:
    def test_no_object_columns(self, sample_df):
        df = clean_data(sample_df)
        df = encode_features(df)
        object_cols = df.select_dtypes(include="object").columns.tolist()
        assert object_cols == [], f"Object columns remain: {object_cols}"

    def test_one_hot_columns_created(self, sample_df):
        df = clean_data(sample_df)
        df = encode_features(df)
        assert "InternetService_DSL" in df.columns
        assert "Contract_Month-to-month" in df.columns

    def test_shape_after_encoding(self, sample_df):
        df = clean_data(sample_df)
        df = encode_features(df)
        # Should have more columns than original after one-hot
        assert df.shape[1] > 10
