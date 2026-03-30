"""
Maps Kaggle Telco Churn dataset columns to project schema.
Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Run: python scripts/map_kaggle_columns.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

INPUT = "data/raw/customers.csv"
OUTPUT = "data/raw/customers_mapped.csv"


def map_kaggle(df: pd.DataFrame) -> pd.DataFrame:
    """Map Kaggle Telco columns to our schema."""
    out = pd.DataFrame()
    out["customer_id"] = df.get("customerID", range(len(df)))
    out["tenure_months"] = pd.to_numeric(df.get("tenure", 0), errors="coerce").fillna(0).astype(int)
    out["age"] = np.random.default_rng(42).integers(18, 75, len(df))
    out["senior_citizen"] = df.get("SeniorCitizen", 0).astype(int)
    out["contract_type"] = df.get("Contract", "Month-to-month")
    out["paperless_billing"] = (df.get("PaperlessBilling", "No") == "Yes").astype(int)
    out["payment_method"] = df.get("PaymentMethod", "Electronic check")
    out["phone_service"] = (df.get("PhoneService", "No") == "Yes").astype(int)
    out["multiple_lines"] = (df.get("MultipleLines", "No") == "Yes").astype(int)
    out["internet_service"] = df.get("InternetService", "No")
    out["online_security"] = (df.get("OnlineSecurity", "No") == "Yes").astype(int)
    out["online_backup"] = (df.get("OnlineBackup", "No") == "Yes").astype(int)
    out["device_protection"] = (df.get("DeviceProtection", "No") == "Yes").astype(int)
    out["tech_support"] = (df.get("TechSupport", "No") == "Yes").astype(int)
    out["streaming_tv"] = (df.get("StreamingTV", "No") == "Yes").astype(int)
    out["streaming_movies"] = (df.get("StreamingMovies", "No") == "Yes").astype(int)
    out["monthly_charges"] = pd.to_numeric(df.get("MonthlyCharges", 0), errors="coerce").fillna(0)
    out["total_charges"] = pd.to_numeric(df.get("TotalCharges", 0), errors="coerce").fillna(0)
    rng = np.random.default_rng(42)
    out["support_tickets"] = rng.integers(0, 6, len(df))
    out["num_complaints"] = rng.integers(0, 3, len(df))
    out["days_since_last_login"] = rng.integers(0, 90, len(df))
    out["avg_monthly_gb"] = rng.exponential(40, len(df)).clip(0, 300).round(2)
    out["login_frequency"] = rng.integers(1, 25, len(df))
    out["churn"] = (df.get("Churn", "No") == "Yes").astype(int)
    return out


if __name__ == "__main__":
    print(f"Loading {INPUT}...")
    df = pd.read_csv(INPUT)
    print(f"Original shape: {df.shape}")
    mapped = map_kaggle(df)
    mapped.to_csv(OUTPUT, index=False)
    print(f"Mapped shape: {mapped.shape}")
    print(f"Saved to {OUTPUT}")
    print(f"Churn rate: {mapped['churn'].mean():.1%}")
    print(f"\nUpdate .env: RAW_DATA_PATH={OUTPUT}")
