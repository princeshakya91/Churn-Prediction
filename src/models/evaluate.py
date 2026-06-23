"""
Evaluation utilities — SHAP explainability + ROC curve plots.
"""

import shap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc


def plot_shap(model, X_test, model_name: str, save_path: str = None, max_display: int = 15):
    """Generate SHAP summary bar plot for feature importance."""
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        # For binary classifiers that return list of arrays
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_values, X_test,
            plot_type="bar",
            max_display=max_display,
            show=False
        )
        plt.title(f"SHAP Feature Importance — {model_name}", fontsize=13)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"SHAP plot saved: {save_path}")
        plt.close()

    except Exception as e:
        print(f"SHAP plot skipped for {model_name}: {e}")


def plot_roc_curve(y_test, y_prob, model_name: str, save_path: str = None):
    """Plot ROC curve."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color="#5354B7", lw=2, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], color="#AAAAAA", lw=1, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve — {model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"ROC plot saved: {save_path}")
    plt.close()


def get_shap_reasons(model, input_df, feature_names: list, top_n: int = 3) -> list:
    """
    Return top N SHAP-driven reasons for a single prediction.
    Used by the FastAPI endpoint to explain individual predictions.
    """
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(input_df)
        if isinstance(sv, list):
            sv = sv[1]

        # Sort features by absolute SHAP value
        shap_series = dict(zip(feature_names, sv[0]))
        sorted_reasons = sorted(shap_series.items(), key=lambda x: abs(x[1]), reverse=True)

        return [
            {"feature": feat, "impact": round(float(val), 4)}
            for feat, val in sorted_reasons[:top_n]
        ]
    except Exception:
        return []
