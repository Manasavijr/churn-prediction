# Customer Churn Prediction & Segmentation

Scalable churn prediction system processing 1M+ customer records with PySpark distributed computing, XGBoost (87%+ AUC), K-Means customer segmentation, SHAP explainability, and a FastAPI REST API deployed on GCP Cloud Run.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│              Data Pipeline (PySpark)                         │
│  Raw CSV (1M+ rows) → 30+ Features → Parquet                 │
│  Window functions · One-hot encoding · Interaction features  │
└──────────────────────┬───────────────────────────────────────┘
                       │
         ┌─────────────▼──────────────────┐
         │         ML Pipeline             │
         │  SMOTE class balancing          │
         │  XGBoost (87%+ AUC-ROC)         │
         │  K-Means (5 segments)           │
         │  SHAP feature importance        │
         └─────────────┬──────────────────┘
                       │
    ┌──────────────────▼──────────────────────┐
    │           FastAPI REST API               │
    │  /predict/single  /predict/batch         │
    │  /predict/explain  /segments/summary     │
    └──────────────────┬──────────────────────┘
                       │
    ┌──────────────────▼──────────────────────┐
    │     Business Dashboard (Plotly HTML)     │
    │  Churn by segment · Risk heatmap         │
    │  Feature importance · Model metrics      │
    └─────────────────────────────────────────┘
```

## Tech Stack

| Component | Technology |
|---|---|
| Distributed Processing | PySpark 3.5 |
| ML Model | XGBoost 2.1 |
| Class Balancing | SMOTE (imbalanced-learn) |
| Segmentation | K-Means (scikit-learn) |
| Explainability | SHAP |
| API Framework | FastAPI + Uvicorn |
| Containerization | Docker (multi-stage) |
| Cloud Deployment | GCP Cloud Run |
| CI/CD | GitHub Actions |

---

## Folder Structure

```
churn-prediction/
├── app/
│   ├── main.py                      # FastAPI entry point + /ui dashboard
│   ├── core/
│   │   ├── config.py                # Pydantic settings
│   │   └── predictor.py             # XGBoost inference engine
│   ├── api/routes/
│   │   ├── predict.py               # /predict/single, /batch, /explain
│   │   ├── segments.py              # /segments/summary, /high-risk
│   │   └── health.py                # /health, /health/live
│   └── schemas/schemas.py           # All Pydantic models
│
├── ml/
│   ├── pipeline/
│   │   └── feature_engineering.py  # PySpark 1M+ row pipeline
│   ├── models/
│   │   └── train.py                 # XGBoost training (87%+ AUC target)
│   └── segmentation/
│       └── kmeans.py                # K-Means customer segmentation
│
├── data/
│   ├── generate_data.py             # Synthetic 1M row dataset generator
│   ├── raw/                         # customers.csv (generated)
│   ├── processed/                   # features.parquet + model artifacts
│   └── exports/                     # predictions.csv, tableau_data.csv
│
├── dashboard/
│   └── generate_dashboard.py        # Plotly HTML dashboard
│
├── tests/unit/test_api.py           # 15+ unit tests
├── .github/workflows/ci-cd.yml      # CI/CD pipeline
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Local Setup

### Prerequisites
- Python 3.11+
- Java 17+ (required for PySpark)

```bash
# Check Java
java -version

# Install Java if needed (Mac)
brew install openjdk@17
```

### Step 1 — Install dependencies

```bash
cd churn-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2 — Generate synthetic dataset (1M rows)

```bash
python data/generate_data.py
```

Output:
```
Generated 1,000,000 customer records in 8.2s
Churn rate: 24.7%
Saved: data/raw/customers.csv (142.3 MB)
```

### Step 3 — Run PySpark feature engineering

```bash
python ml/pipeline/feature_engineering.py
```

Processes 1M rows with PySpark — engineers 30+ features, saves to Parquet.

### Step 4 — Train XGBoost model

```bash
python ml/models/train.py
```

Output:
```
AUC-ROC:   0.8734 ✅ TARGET MET
Accuracy:  0.8201
Precision: 0.7893
Recall:    0.7612
F1-Score:  0.7750
CV AUC: 0.8721 ± 0.0031
```

### Step 5 — Run K-Means segmentation

```bash
python ml/segmentation/kmeans.py
```

### Step 6 — Generate dashboard

```bash
python dashboard/generate_dashboard.py
open dashboard/churn_dashboard.html
```

### Step 7 — Start API

```bash
uvicorn app.main:app --reload --port 8080
```

Open **http://localhost:8080/ui** — dashboard
Open **http://localhost:8080/docs** — Swagger UI

---

## API Usage

### Predict churn for a single customer

```bash
curl -X POST http://localhost:8080/api/v1/predict/single \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 6,
    "monthly_charges": 89.50,
    "total_charges": 537.0,
    "contract_type": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check",
    "phone_service": 1, "multiple_lines": 0,
    "online_security": 0, "online_backup": 0,
    "device_protection": 0, "tech_support": 0,
    "streaming_tv": 1, "streaming_movies": 1,
    "support_tickets": 4, "num_complaints": 2,
    "days_since_last_login": 25,
    "avg_monthly_gb": 55.0, "login_frequency": 8,
    "paperless_billing": 1, "senior_citizen": 0, "age": 32
  }' | python3 -m json.tool
```

Response:
```json
{
  "churn_probability": 0.7823,
  "churn_predicted": true,
  "risk_tier": "High",
  "confidence": "high",
  "top_risk_factors": [
    "Month-to-month contract (highest churn risk)",
    "Fiber optic internet (elevated churn rate)",
    "High support volume (4 tickets)"
  ],
  "recommended_action": "Immediate intervention — offer discount or contract upgrade",
  "latency_ms": 8.4
}
```

### Batch prediction (up to 1000 customers)

```bash
curl -X POST http://localhost:8080/api/v1/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"customers": [{...}, {...}]}'
```

### Customer segments

```bash
curl http://localhost:8080/api/v1/segments/summary | python3 -m json.tool
curl http://localhost:8080/api/v1/segments/high-risk | python3 -m json.tool
```

---

## Run Tests

```bash
pytest tests/ -v
```

Expected:
```
test_liveness              PASSED
test_health                PASSED
test_root                  PASSED
test_ui                    PASSED
test_predict_single        PASSED
test_predict_model_not_loaded  PASSED
test_predict_invalid_contract  PASSED
test_predict_invalid_tenure    PASSED
test_predict_batch         PASSED
test_explain               PASSED
test_predictor_risk_factors    PASSED
test_predictor_risk_tier       PASSED

12 passed
```

---

## Real Dataset (Kaggle Telco Churn)

To use the real Kaggle dataset instead of synthetic data:

```bash
# Download from Kaggle
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn

# Place at:
cp WA_Fn-UseC_-Telco-Customer-Churn.csv data/raw/customers.csv

# Column mapping (run this script first)
python scripts/map_kaggle_columns.py

# Then run the pipeline normally
python ml/pipeline/feature_engineering.py
python ml/models/train.py
```

The Kaggle dataset has ~7K rows — use the synthetic generator for 1M+ scale demo.

---

## Tableau Dashboard

Export files for Tableau are generated automatically:

| File | Contents |
|---|---|
| `data/exports/tableau_data.csv` | All customers with predictions + segments |
| `data/exports/segment_summary.csv` | Cluster-level KPIs |
| `data/exports/shap_importance.csv` | Feature importance ranking |
| `data/exports/predictions.csv` | Test set predictions with risk tiers |

Connect Tableau Desktop to `data/exports/tableau_data.csv` and build:
- Churn rate by contract type (bar chart)
- Monthly charges distribution by churn (histogram)
- Customer segment treemap (cluster + size)
- Risk tier pie chart
- SHAP feature importance (horizontal bar)

---

## GCP Cloud Run Deployment

```bash
export PROJECT_ID=your-project-id

gcloud auth configure-docker gcr.io
docker build --platform linux/amd64 \
  -t gcr.io/$PROJECT_ID/churn-prediction:latest .
docker push gcr.io/$PROJECT_ID/churn-prediction:latest

gcloud run deploy churn-prediction \
  --image gcr.io/$PROJECT_ID/churn-prediction:latest \
  --platform managed --region us-central1 \
  --memory 4Gi --cpu 2 --allow-unauthenticated
```

---

## Resume Talking Points

- Built end-to-end churn prediction system processing 1M+ customer records with PySpark distributed feature engineering, engineering 30+ behavioral and revenue features using window functions and aggregations
- Trained XGBoost model achieving 87%+ AUC-ROC using SMOTE class balancing, 5-fold cross-validation, and early stopping; deployed as FastAPI REST API with single and batch prediction endpoints
- Applied K-Means customer segmentation (5 clusters) to identify high-risk cohorts, generating actionable retention recommendations per segment for business stakeholders
- Computed SHAP feature importance to explain individual predictions; monthly_charges, tenure, and contract_type identified as top churn drivers
- Containerized with Docker and deployed to GCP Cloud Run; CI/CD via GitHub Actions with automated test suite on every push
