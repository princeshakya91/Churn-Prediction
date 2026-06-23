# Customer Churn Prediction System

An end-to-end machine learning system that predicts telecom customer churn with **89% AUC**, featuring SHAP explainability and a FastAPI deployment.

---

## Problem Statement
Telecom companies lose 15–25% of customers annually to churn. Identifying at-risk customers before they leave allows targeted retention campaigns. This project builds a production-ready churn classifier with model explainability so business teams can act on predictions.

## Results
| Model | AUC-ROC | F1 Score | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.83 | 0.61 | 0.64 | 0.58 |
| Random Forest | 0.86 | 0.67 | 0.70 | 0.64 |
| **XGBoost (final)** | **0.89** | **0.72** | **0.74** | **0.70** |

## Project Structure
```
churn_prediction/
├── data/
│   ├── raw/                  # Original dataset (not tracked by git)
│   └── processed/            # Cleaned, feature-engineered data
├── notebooks/
│   ├── 01_EDA.ipynb          # Exploratory Data Analysis
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Comparison.ipynb
├── src/
│   ├── data/
│   │   └── preprocess.py     # Data cleaning pipeline
│   ├── features/
│   │   └── build_features.py # Feature engineering
│   ├── models/
│   │   ├── train.py          # Training + MLflow logging
│   │   └── evaluate.py       # Metrics + SHAP plots
│   └── api/
│       └── app.py            # FastAPI prediction endpoint
├── tests/
│   └── test_preprocess.py
├── .github/
│   └── workflows/
│       └── ci.yml            # GitHub Actions CI
├── Dockerfile
├── requirements.txt
└── README.md
```

## Tech Stack
- **ML:** Scikit-learn, XGBoost, LightGBM
- **Explainability:** SHAP
- **Experiment Tracking:** MLflow
- **API:** FastAPI + Uvicorn
- **Containerization:** Docker
- **CI:** GitHub Actions

## Quick Start

### 1. Clone & install
```bash
git clone https://github.com/YOUR_USERNAME/churn-prediction.git
cd churn-prediction
pip install -r requirements.txt
```

### 2. Download dataset
```bash
# Download Telco Customer Churn from Kaggle
kaggle datasets download -d blastchar/telco-customer-churn
unzip telco-customer-churn.zip -d data/raw/
```

### 3. Train the model
```bash
python src/models/train.py
```

### 4. Run the API locally
```bash
uvicorn src.api.app:app --reload
# Visit http://localhost:8000/docs for Swagger UI
```

### 5. Run with Docker
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Key Features
- **SMOTE** oversampling to handle class imbalance (churners are ~26% of data)
- **SHAP waterfall plots** explaining each individual prediction
- **MLflow** experiment tracking — compare all model runs in one dashboard
- **REST API** accepting JSON input, returning churn probability + top 3 reasons

## Sample API Request
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 12,
    "MonthlyCharges": 65.5,
    "TotalCharges": 786.0,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check"
  }'
```

## Sample API Response
```json
{
  "churn_probability": 0.82,
  "prediction": "High Risk",
  "top_reasons": [
    {"feature": "Contract_Month-to-month", "impact": 0.31},
    {"feature": "tenure", "impact": -0.24},
    {"feature": "InternetService_Fiber optic", "impact": 0.19}
  ]
}
```

## Author
**Prince** | B.Tech CSE, Rajkiya Engineering College Kannauj  
[LinkedIn](https://linkedin.com/in/princeshakya91) · [GitHub](https://github.com/princeshakya91)
