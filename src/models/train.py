"""
Train multiple models, log all runs to MLflow, register the best model.

Run:
    python src/models/train.py

Then view results:
    mlflow ui   (opens at http://localhost:5000)
"""

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score,
    recall_score, classification_report
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from src.data.preprocess import run_pipeline
from src.features.build_features import add_features
from src.models.evaluate import plot_shap, plot_roc_curve


MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42
    ),
}


def train_and_log(model_name, model, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=model_name):
        # Log model hyperparameters
        mlflow.log_params(model.get_params())

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        # Metrics
        metrics = {
            "auc_roc":   roc_auc_score(y_test, y_prob),
            "f1":        f1_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
        }
        mlflow.log_metrics(metrics)

        print(f"\n{'='*40}")
        print(f"Model: {model_name}")
        print(f"AUC-ROC : {metrics['auc_roc']:.4f}")
        print(f"F1 Score: {metrics['f1']:.4f}")
        print(classification_report(y_test, y_pred))

        # Log model artifact
        mlflow.sklearn.log_model(model, artifact_path="model")

        # Log SHAP and ROC plots as artifacts
        os.makedirs("reports", exist_ok=True)
        shap_path = f"reports/shap_{model_name}.png"
        roc_path  = f"reports/roc_{model_name}.png"
        plot_shap(model, X_test, model_name, save_path=shap_path)
        plot_roc_curve(y_test, y_prob, model_name, save_path=roc_path)
        mlflow.log_artifact(shap_path)
        mlflow.log_artifact(roc_path)

        return metrics["auc_roc"], model


def main():
    # 1. Build features
    X_train, X_test, y_train, y_test = run_pipeline()
    df_train = pd.DataFrame(X_train)
    df_train["Churn"] = y_train.values
    df_train = add_features(df_train)
    y_train_new = df_train.pop("Churn")
    X_train = df_train

    df_test = pd.DataFrame(X_test)
    df_test["Churn"] = y_test.values
    df_test = add_features(df_test)
    y_test_new = df_test.pop("Churn")
    X_test = df_test

    # 2. Handle class imbalance with SMOTE
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train_new)
    print(f"After SMOTE — Churn rate: {y_train_res.mean():.2%}")

    # 3. Train all models, track with MLflow
    mlflow.set_experiment("churn_prediction")
    best_auc, best_model, best_name = 0, None, ""

    for name, model in MODELS.items():
        auc, trained_model = train_and_log(
            name, model, X_train_res, X_test, y_train_res, y_test_new
        )
        if auc > best_auc:
            best_auc, best_model, best_name = auc, trained_model, name

    # 4. Save best model
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.pkl")
    print(f"\nBest model: {best_name} (AUC={best_auc:.4f}) saved to models/best_model.pkl")


if __name__ == "__main__":
    main()
