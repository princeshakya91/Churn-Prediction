"""
FastAPI app — serves churn predictions with SHAP-based explanations.

Run locally:
    uvicorn src.api.app:app --reload

Swagger UI:
    http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
import numpy as np
import joblib
import os

from src.models.evaluate import get_shap_reasons

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts telecom customer churn probability with SHAP explanations.",
    version="1.0.0"
)

# Load artifacts at startup
MODEL_PATH   = os.getenv("MODEL_PATH", "models/best_model.pkl")
SCALER_PATH  = os.getenv("SCALER_PATH", "models/scaler.pkl")
FEATURE_PATH = os.getenv("FEATURE_PATH", "models/feature_names.pkl")

model, scaler, feature_names = None, None, None

@app.on_event("startup")
def load_artifacts():
    global model, scaler, feature_names
    try:
        model         = joblib.load(MODEL_PATH)
        scaler        = joblib.load(SCALER_PATH)
        feature_names = joblib.load(FEATURE_PATH)
        print("Model artifacts loaded successfully.")
    except FileNotFoundError:
        print("WARNING: Model files not found. Run train.py first.")


# ── Request schema ────────────────────────────────────────────────────────────

class ChurnRequest(BaseModel):
    tenure: int = Field(..., ge=0, le=72, example=12)
    MonthlyCharges: float = Field(..., ge=0, example=65.5)
    TotalCharges: float = Field(..., ge=0, example=786.0)
    SeniorCitizen: int = Field(0, ge=0, le=1, example=0)
    gender: Literal["Male", "Female"] = "Male"
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    PhoneService: Literal["Yes", "No"] = "Yes"
    MultipleLines: Literal["Yes", "No"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["Yes", "No"] = "No"
    OnlineBackup: Literal["Yes", "No"] = "No"
    DeviceProtection: Literal["Yes", "No"] = "No"
    TechSupport: Literal["Yes", "No"] = "No"
    StreamingTV: Literal["Yes", "No"] = "No"
    StreamingMovies: Literal["Yes", "No"] = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: Literal["Yes", "No"] = "Yes"
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ] = "Electronic check"


# ── Response schema ───────────────────────────────────────────────────────────

class ShapReason(BaseModel):
    feature: str
    impact: float

class ChurnResponse(BaseModel):
    churn_probability: float
    prediction: Literal["High Risk", "Low Risk"]
    confidence: str
    top_reasons: list[ShapReason]


# ── Helpers ───────────────────────────────────────────────────────────────────

def preprocess_input(req: ChurnRequest) -> pd.DataFrame:
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    data = {
        "SeniorCitizen":    req.SeniorCitizen,
        "tenure":           req.tenure,
        "MonthlyCharges":   req.MonthlyCharges,
        "TotalCharges":     req.TotalCharges,
        "gender":           binary_map[req.gender],
        "Partner":          binary_map[req.Partner],
        "Dependents":       binary_map[req.Dependents],
        "PhoneService":     binary_map[req.PhoneService],
        "MultipleLines":    binary_map[req.MultipleLines],
        "OnlineSecurity":   binary_map[req.OnlineSecurity],
        "OnlineBackup":     binary_map[req.OnlineBackup],
        "DeviceProtection": binary_map[req.DeviceProtection],
        "TechSupport":      binary_map[req.TechSupport],
        "StreamingTV":      binary_map[req.StreamingTV],
        "StreamingMovies":  binary_map[req.StreamingMovies],
        "PaperlessBilling": binary_map[req.PaperlessBilling],
        # One-hot: InternetService
        "InternetService_DSL":          1 if req.InternetService == "DSL" else 0,
        "InternetService_Fiber optic":  1 if req.InternetService == "Fiber optic" else 0,
        "InternetService_No":           1 if req.InternetService == "No" else 0,
        # One-hot: Contract
        "Contract_Month-to-month":      1 if req.Contract == "Month-to-month" else 0,
        "Contract_One year":            1 if req.Contract == "One year" else 0,
        "Contract_Two year":            1 if req.Contract == "Two year" else 0,
        # One-hot: PaymentMethod
        "PaymentMethod_Electronic check":        1 if req.PaymentMethod == "Electronic check" else 0,
        "PaymentMethod_Mailed check":            1 if req.PaymentMethod == "Mailed check" else 0,
        "PaymentMethod_Bank transfer (automatic)": 1 if req.PaymentMethod == "Bank transfer (automatic)" else 0,
        "PaymentMethod_Credit card (automatic)": 1 if req.PaymentMethod == "Credit card (automatic)" else 0,
    }
    df = pd.DataFrame([data])

    # Scale numeric columns
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    df[num_cols] = scaler.transform(df[num_cols])

    # Align to training feature order
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_names]

    return df


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "Churn Prediction API is running. Visit /docs for Swagger UI."}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=ChurnResponse)
def predict(req: ChurnRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    try:
        df = preprocess_input(req)
        prob = float(model.predict_proba(df)[0][1])
        label = "High Risk" if prob >= 0.5 else "Low Risk"

        if prob >= 0.75:
            confidence = "Very High"
        elif prob >= 0.5:
            confidence = "High"
        elif prob >= 0.3:
            confidence = "Medium"
        else:
            confidence = "Low"

        reasons = get_shap_reasons(model, df, feature_names, top_n=3)

        return ChurnResponse(
            churn_probability=round(prob, 4),
            prediction=label,
            confidence=confidence,
            top_reasons=reasons
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
