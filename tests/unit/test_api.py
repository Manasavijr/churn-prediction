"""
Unit tests for Churn Prediction API.
Run: pytest tests/ -v --asyncio-mode=auto
"""

import os
from unittest.mock import MagicMock, patch
import pytest

os.environ.setdefault("DEBUG", "true")

SAMPLE_CUSTOMER = {
    "tenure_months": 12,
    "monthly_charges": 65.5,
    "total_charges": 786.0,
    "contract_type": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check",
    "phone_service": 1,
    "multiple_lines": 0,
    "online_security": 0,
    "online_backup": 0,
    "device_protection": 0,
    "tech_support": 0,
    "streaming_tv": 1,
    "streaming_movies": 1,
    "support_tickets": 3,
    "num_complaints": 1,
    "days_since_last_login": 15,
    "avg_monthly_gb": 45.2,
    "login_frequency": 12,
    "paperless_billing": 1,
    "senior_citizen": 0,
    "age": 34,
}


@pytest.fixture
def mock_predictor():
    p = MagicMock()
    p.is_loaded = True
    p.model_auc = 0.872
    p.predictions_served = 100
    p.predict.return_value = {
        "churn_probability": 0.73,
        "churn_predicted": True,
        "risk_tier": "High",
        "confidence": "high",
        "top_risk_factors": [
            "Month-to-month contract",
            "Fiber optic internet",
            "High support volume"
        ],
        "recommended_action": "Immediate intervention — offer discount or contract upgrade",
        "latency_ms": 12.5,
    }
    return p


@pytest.fixture
def client(mock_predictor):
    with patch(
        "app.core.predictor.ChurnPredictor.load",
        return_value=None,
    ):
        from app.main import app
        from fastapi.testclient import TestClient
        app.state.predictor = mock_predictor
        with TestClient(app, raise_server_exceptions=False) as c:
            app.state.predictor = mock_predictor
            yield c


# ── Health ────────────────────────────────────────────────────────────────────

def test_liveness(client):
    assert client.get("/health/live").status_code == 200


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["model_loaded"] is True
    assert data["model_auc"] == 0.872


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "docs" in r.json()


def test_ui(client):
    r = client.get("/ui")
    assert r.status_code == 200
    assert "Churn" in r.text


# ── Prediction ────────────────────────────────────────────────────────────────

def test_predict_single(client, mock_predictor):
    client.app.state.predictor = mock_predictor
    r = client.post("/api/v1/predict/single", json=SAMPLE_CUSTOMER)
    assert r.status_code == 200
    data = r.json()
    assert data["churn_probability"] == 0.73
    assert data["churn_predicted"] is True
    assert data["risk_tier"] == "High"
    assert len(data["top_risk_factors"]) > 0
    assert "recommended_action" in data


def test_predict_model_not_loaded(client, mock_predictor):
    mock_predictor.is_loaded = False
    client.app.state.predictor = mock_predictor
    r = client.post("/api/v1/predict/single", json=SAMPLE_CUSTOMER)
    assert r.status_code == 503


def test_predict_invalid_contract(client):
    bad = SAMPLE_CUSTOMER.copy()
    bad["contract_type"] = "Invalid"
    r = client.post("/api/v1/predict/single", json=bad)
    assert r.status_code == 422


def test_predict_invalid_tenure(client):
    bad = SAMPLE_CUSTOMER.copy()
    bad["tenure_months"] = -1
    r = client.post("/api/v1/predict/single", json=bad)
    assert r.status_code == 422


def test_predict_batch(client, mock_predictor):
    mock_predictor.is_loaded = True
    client.app.state.predictor = mock_predictor
    r = client.post(
        "/api/v1/predict/batch",
        json={"customers": [SAMPLE_CUSTOMER, SAMPLE_CUSTOMER, SAMPLE_CUSTOMER]}
    )
    assert r.status_code == 200
    data = r.json()
    assert data["total_customers"] == 3
    assert "predicted_churners" in data
    assert "avg_churn_probability" in data


def test_explain(client, mock_predictor):
    client.app.state.predictor = mock_predictor
    r = client.post("/api/v1/predict/explain", json=SAMPLE_CUSTOMER)
    assert r.status_code == 200
    data = r.json()
    assert "churn_probability" in data
    assert "top_risk_factors" in data
    assert "explanation" in data


# ── Predictor Unit Tests ──────────────────────────────────────────────────────

def test_predictor_risk_factors():
    from app.core.predictor import ChurnPredictor
    p = ChurnPredictor()
    factors = p._get_risk_factors({
        "contract_type": "Month-to-month",
        "internet_service": "Fiber optic",
        "tenure_months": 3,
        "support_tickets": 5,
    }, prob=0.8)
    assert len(factors) > 0
    assert any("Month-to-month" in f for f in factors)


def test_predictor_risk_tier():
    from app.core.predictor import ChurnPredictor, RISK_ACTIONS
    assert "High" in RISK_ACTIONS
    assert "Medium" in RISK_ACTIONS
    assert "Low" in RISK_ACTIONS
