import time
from fastapi import APIRouter, Request
from app.core.config import settings
from app.schemas.schemas import HealthResponse

router = APIRouter()
_START = time.time()


@router.get("", response_model=HealthResponse)
async def health(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    return HealthResponse(
        status="healthy" if predictor and predictor.is_loaded else "degraded",
        version=settings.VERSION,
        model_loaded=predictor.is_loaded if predictor else False,
        model_auc=predictor.model_auc if predictor else None,
        total_customers_scored=predictor.predictions_served if predictor else 0,
        uptime_seconds=round(time.time() - _START, 1),
    )


@router.get("/live")
async def liveness():
    return {"status": "alive"}


@router.get("/ready")
async def readiness(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    if predictor and predictor.is_loaded:
        return {"status": "ready"}
    return {"status": "not_ready"}
