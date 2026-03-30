"""
Churn Prediction Engine — loads trained XGBoost model and serves predictions.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from app.core.config import settings

logger = logging.getLogger(__name__)

RISK_ACTIONS = {
    "High": "Immediate intervention — offer discount or contract upgrade",
    "Medium": "Proactive outreach — schedule customer success call",
    "Low": "Standard retention — loyalty rewards and upsell opportunity",
}


class ChurnPredictor:
    """Loads and serves the trained XGBoost churn model."""

    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_cols: List[str] = []
        self.model_metrics: Dict[str, Any] = {}
        self._is_loaded = False
        self._predictions_served = 0

    def load(self) -> None:
        """Load model artifacts from disk."""
        try:
            self.model = joblib.load(settings.MODEL_PATH)
            self.scaler = joblib.load(settings.SCALER_PATH)
            self.feature_cols = joblib.load(settings.FEATURE_COLS_PATH)

            metrics_path = "data/exports/model_metrics.json"
            if Path(metrics_path).exists():
                with open(metrics_path) as f:
                    self.model_metrics = json.load(f)

            self._is_loaded = True
            logger.info(f"Model loaded — AUC: {self.model_metrics.get('auc_roc', 'N/A')}")
        except FileNotFoundError as e:
            logger.warning(f"Model not found: {e}. Run training pipeline first.")
            self._is_loaded = False

    def _engineer_features(self, customer: Dict[str, Any]) -> pd.DataFrame:
        """Apply same feature engineering as training pipeline."""
        df = pd.DataFrame([customer])

        # Revenue features
        df["avg_revenue_per_month"] = df["total_charges"] / df["tenure_months"].clip(1)
        df["lifetime_value"] = df["monthly_charges"] * df["tenure_months"]
        df["monthly_charge_ratio"] = df["monthly_charges"] / 120.0

        # Service count
        service_cols = ["phone_service", "multiple_lines", "online_security",
                        "online_backup", "device_protection", "tech_support",
                        "streaming_tv", "streaming_movies"]
        df["service_count"] = df[[c for c in service_cols if c in df.columns]].sum(axis=1)
        df["service_adoption_rate"] = df["service_count"] / 8.0
        df["charge_per_service"] = df["monthly_charges"] / (df["service_count"] + 1)

        # Engagement
        df["login_recency_score"] = 1.0 - (df["days_since_last_login"] / 365.0)
        df["gb_per_login"] = df["avg_monthly_gb"] / df["login_frequency"].clip(1)

        # Risk
        df["support_burden"] = df["support_tickets"] + df["num_complaints"] * 2
        df["complaint_rate"] = df["num_complaints"] / df["tenure_months"].clip(1)
        df["ticket_rate"] = df["support_tickets"] / df["tenure_months"].clip(1)

        # Tenure flags
        df["is_new_customer"] = (df["tenure_months"] <= 6).astype(int)
        df["is_loyal_customer"] = (df["tenure_months"] >= 48).astype(int)

        # Contract encoding
        df["contract_month_to_month"] = (df["contract_type"] == "Month-to-month").astype(int)
        df["contract_one_year"] = (df["contract_type"] == "One year").astype(int)
        df["contract_two_year"] = (df["contract_type"] == "Two year").astype(int)

        # Internet encoding
        df["internet_fiber"] = (df["internet_service"] == "Fiber optic").astype(int)
        df["internet_dsl"] = (df["internet_service"] == "DSL").astype(int)
        df["internet_none"] = (df["internet_service"] == "No").astype(int)

        # Payment encoding
        df["payment_electronic_check"] = (df["payment_method"] == "Electronic check").astype(int)
        df["payment_credit_card"] = (df["payment_method"] == "Credit card").astype(int)

        # Interaction features
        df["tenure_x_monthly"] = df["tenure_months"] * df["monthly_charges"]
        df["fiber_x_monthly"] = df["internet_fiber"] * df["monthly_charges"]
        df["mtm_x_monthly"] = df["contract_month_to_month"] * df["monthly_charges"]

        # Segment-level stats (approximated from training data)
        contract_churn_map = {"Month-to-month": 0.45, "One year": 0.12, "Two year": 0.03}
        df["contract_avg_churn"] = df["contract_type"].map(contract_churn_map).fillna(0.2)
        internet_churn_map = {"Fiber optic": 0.42, "DSL": 0.19, "No": 0.07}
        df["internet_avg_churn"] = df["internet_service"].map(internet_churn_map).fillna(0.2)

        return df

    def predict(self, customer: Dict[str, Any]) -> Dict[str, Any]:
        """Predict churn for a single customer."""
        if not self._is_loaded:
            raise RuntimeError("Model not loaded. Run training pipeline first.")

        df = self._engineer_features(customer)

        # Align to training features
        X = pd.DataFrame(columns=self.feature_cols)
        for col in self.feature_cols:
            if col in df.columns:
                X[col] = df[col].values
            else:
                X[col] = 0.0
        X = X.fillna(0)

        X_scaled = self.scaler.transform(X)
        prob = float(self.model.predict_proba(X_scaled)[0, 1])

        # Risk tier
        if prob >= 0.6:
            risk_tier = "High"
        elif prob >= 0.3:
            risk_tier = "Medium"
        else:
            risk_tier = "Low"

        # Top risk factors from feature values
        risk_factors = self._get_risk_factors(customer, prob)

        self._predictions_served += 1

        return {
            "churn_probability": round(prob, 4),
            "churn_predicted": prob >= 0.5,
            "risk_tier": risk_tier,
            "confidence": "high" if abs(prob - 0.5) > 0.2 else "medium",
            "top_risk_factors": risk_factors,
            "recommended_action": RISK_ACTIONS[risk_tier],
        }

    def _get_risk_factors(self, customer: Dict, prob: float) -> List[str]:
        """Identify top risk factors for this customer."""
        factors = []
        if customer.get("contract_type") == "Month-to-month":
            factors.append("Month-to-month contract (highest churn risk)")
        if customer.get("internet_service") == "Fiber optic":
            factors.append("Fiber optic internet (elevated churn rate)")
        if customer.get("tenure_months", 99) <= 6:
            factors.append("New customer (<6 months tenure)")
        if customer.get("support_tickets", 0) >= 3:
            factors.append(f"High support volume ({customer['support_tickets']} tickets)")
        if customer.get("num_complaints", 0) >= 2:
            factors.append(f"Multiple complaints ({customer['num_complaints']})")
        if customer.get("days_since_last_login", 0) >= 30:
            factors.append("Low engagement (30+ days since last login)")
        if customer.get("monthly_charges", 0) >= 80:
            factors.append(f"High monthly charges (${customer['monthly_charges']:.0f})")
        return factors[:3] if factors else ["No major risk factors identified"]

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def predictions_served(self) -> int:
        return self._predictions_served

    @property
    def model_auc(self) -> Optional[float]:
        return self.model_metrics.get("auc_roc")
