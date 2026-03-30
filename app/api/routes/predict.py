"""
Prediction endpoints — single and batch churn scoring.
"""

import logging
import time
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Request

from app.schemas.schemas import (
    BatchPredictionRequest, BatchPredictionResponse,
    CustomerFeatures, PredictionResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def get_predictor(request: Request):
    return request.app.state.predictor


@router.post("/single", response_model=PredictionResponse)
async def predict_single(
    customer: CustomerFeatures,
    predictor=Depends(get_predictor),
):
    """
    Score a single customer for churn risk.
    Returns probability, risk tier, top risk factors, and recommended action.
    """
    if not predictor.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run: python ml/models/train.py"
        )
    t0 = time.perf_counter()
    try:
        result = predictor.predict(customer.model_dump())
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return PredictionResponse(**result)
    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    payload: BatchPredictionRequest,
    predictor=Depends(get_predictor),
):
    """
    Score up to 1000 customers in a single request.
    Returns individual predictions + aggregate statistics.
    """
    if not predictor.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    t0 = time.perf_counter()
    predictions = []
    for customer in payload.customers:
        try:
            result = predictor.predict(customer.model_dump())
            result["latency_ms"] = 0.0
            predictions.append(PredictionResponse(**result))
        except Exception as e:
            logger.warning(f"Failed to score customer: {e}")

    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    churners = sum(1 for p in predictions if p.churn_predicted)
    avg_prob = sum(p.churn_probability for p in predictions) / len(predictions) if predictions else 0

    return BatchPredictionResponse(
        predictions=predictions,
        total_customers=len(predictions),
        predicted_churners=churners,
        avg_churn_probability=round(avg_prob, 4),
        latency_ms=total_ms,
    )


@router.post("/explain")
async def explain_prediction(
    customer: CustomerFeatures,
    predictor=Depends(get_predictor),
):
    """Return detailed explanation of prediction with all risk factors."""
    if not predictor.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    result = predictor.predict(customer.model_dump())
    return {
        "churn_probability": result["churn_probability"],
        "risk_tier": result["risk_tier"],
        "top_risk_factors": result["top_risk_factors"],
        "recommended_action": result["recommended_action"],
        "explanation": {
            "contract_risk": "Month-to-month contracts have 3x higher churn than 2-year contracts",
            "tenure_risk": "Customers under 6 months are 2x more likely to churn",
            "support_risk": "Each additional support ticket increases churn risk by ~8%",
        }
    }
