"""Pandas-based feature engineering fallback (no Java/PySpark needed)."""
import logging, sys, json
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[2]))
from app.core.config import settings
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def engineer(df):
    df["avg_revenue_per_month"] = df["total_charges"] / df["tenure_months"].clip(1)
    df["lifetime_value"] = df["monthly_charges"] * df["tenure_months"]
    df["monthly_charge_ratio"] = df["monthly_charges"] / 120.0
    svc = ["phone_service","multiple_lines","online_security","online_backup",
           "device_protection","tech_support","streaming_tv","streaming_movies"]
    df["service_count"] = df[svc].sum(axis=1)
    df["service_adoption_rate"] = df["service_count"] / 8.0
    df["charge_per_service"] = df["monthly_charges"] / (df["service_count"]+1)
    df["login_recency_score"] = 1.0 - (df["days_since_last_login"]/365.0)
    df["gb_per_login"] = df["avg_monthly_gb"] / df["login_frequency"].clip(1)
    df["support_burden"] = df["support_tickets"] + df["num_complaints"]*2
    df["complaint_rate"] = df["num_complaints"] / df["tenure_months"].clip(1)
    df["ticket_rate"] = df["support_tickets"] / df["tenure_months"].clip(1)
    df["is_new_customer"] = (df["tenure_months"]<=6).astype(int)
    df["is_loyal_customer"] = (df["tenure_months"]>=48).astype(int)
    df["contract_month_to_month"] = (df["contract_type"]=="Month-to-month").astype(int)
    df["contract_one_year"] = (df["contract_type"]=="One year").astype(int)
    df["contract_two_year"] = (df["contract_type"]=="Two year").astype(int)
    df["internet_fiber"] = (df["internet_service"]=="Fiber optic").astype(int)
    df["internet_dsl"] = (df["internet_service"]=="DSL").astype(int)
    df["internet_none"] = (df["internet_service"]=="No").astype(int)
    df["payment_electronic_check"] = (df["payment_method"]=="Electronic check").astype(int)
    df["payment_credit_card"] = (df["payment_method"]=="Credit card").astype(int)
    df["tenure_x_monthly"] = df["tenure_months"] * df["monthly_charges"]
    df["fiber_x_monthly"] = df["internet_fiber"] * df["monthly_charges"]
    df["mtm_x_monthly"] = df["contract_month_to_month"] * df["monthly_charges"]
    df["high_value_at_risk"] = ((df["monthly_charges"]>70) & (df["contract_month_to_month"]==1)).astype(int)
    df["disengaged"] = ((df["days_since_last_login"]>60) & (df["login_frequency"]<5)).astype(int)
    df["complaint_and_fiber"] = df["num_complaints"] * df["internet_fiber"]
    df["tenure_sq"] = df["tenure_months"]**2
    df["log_monthly"] = np.log1p(df["monthly_charges"])
    df["log_total"] = np.log1p(df["total_charges"].clip(0))
    # segment stats
    df["contract_avg_churn"] = df["contract_type"].map(
        df.groupby("contract_type")["churn"].mean())
    df["internet_avg_churn"] = df["internet_service"].map(
        df.groupby("internet_service")["churn"].mean())
    return df

if __name__ == "__main__":
    logger.info("Loading CSV...")
    df = pd.read_csv(settings.RAW_DATA_PATH)
    logger.info(f"Loaded {len(df):,} rows")
    df = engineer(df)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    out = "data/processed/features.parquet"
    df.to_parquet(out, index=False)
    logger.info(f"Saved {out} with {len(df.columns)} columns")
    feature_cols = [c for c in df.columns if c not in
        ("customer_id","contract_type","payment_method","internet_service","churn")]
    with open("data/processed/feature_cols.json","w") as f:
        json.dump(feature_cols, f)
    logger.info(f"Feature cols: {len(feature_cols)}")
