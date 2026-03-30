from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class CustomerFeatures(BaseModel):
    """Single customer feature vector for prediction."""
    model_config = ConfigDict(protected_namespaces=())

    tenure_months: int = Field(..., ge=0, le=120)
    monthly_charges: float = Field(..., ge=0, le=200)
    total_charges: float = Field(..., ge=0)
    contract_type: str = Field(..., pattern="^(Month-to-month|One year|Two year)$")
    internet_service: str = Field(..., pattern="^(DSL|Fiber optic|No)$")
    payment_method: str
    phone_service: int = Field(0, ge=0, le=1)
    multiple_lines: int = Field(0, ge=0, le=1)
    online_security: int = Field(0, ge=0, le=1)
    online_backup: int = Field(0, ge=0, le=1)
    device_protection: int = Field(0, ge=0, le=1)
    tech_support: int = Field(0, ge=0, le=1)
    streaming_tv: int = Field(0, ge=0, le=1)
    streaming_movies: int = Field(0, ge=0, le=1)
    support_tickets: int = Field(0, ge=0, le=20)
    num_complaints: int = Field(0, ge=0, le=10)
    days_since_last_login: int = Field(0, ge=0, le=365)
    avg_monthly_gb: float = Field(0.0, ge=0)
    login_frequency: int = Field(0, ge=0, le=31)
    paperless_billing: int = Field(0, ge=0, le=1)
    senior_citizen: int = Field(0, ge=0, le=1)
    age: int = Field(35, ge=18, le=100)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    churn_predicted: bool
    risk_tier: str
    confidence: str
    top_risk_factors: List[str]
    recommended_action: str
    model_version: str = "1.0.0"
    latency_ms: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class BatchPredictionRequest(BaseModel):
    customers: List[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_customers: int
    predicted_churners: int
    avg_churn_probability: float
    latency_ms: float


class SegmentResponse(BaseModel):
    cluster_id: int
    segment_name: str
    segment_size: int
    avg_churn_probability: float
    avg_monthly_revenue: float
    recommended_action: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    version: str
    model_loaded: bool
    model_auc: Optional[float] = None
    total_customers_scored: int = 0
    uptime_seconds: float
