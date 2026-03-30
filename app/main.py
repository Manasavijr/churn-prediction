"""
Customer Churn Prediction API
PySpark · XGBoost · K-Means · FastAPI · GCP Cloud Run
"""

import logging
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from app.api.routes import health, predict, segments
from app.core.config import settings
from app.core.predictor import ChurnPredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Churn Prediction API...")
    predictor = ChurnPredictor()
    predictor.load()
    app.state.predictor = predictor
    if predictor.is_loaded:
        logger.info(f"Model loaded — AUC: {predictor.model_auc}")
    else:
        logger.warning("Model not loaded — run training pipeline first")
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="Customer Churn Prediction & Segmentation",
    description=(
        "Scalable churn prediction using PySpark feature engineering, "
        "XGBoost (87%+ AUC), K-Means segmentation, and SHAP explainability."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def add_timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Response-Time-Ms"] = f"{(time.perf_counter()-start)*1000:.2f}"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


app.include_router(health.router, prefix="/health", tags=["Health"])
app.include_router(predict.router, prefix="/api/v1/predict", tags=["Prediction"])
app.include_router(segments.router, prefix="/api/v1/segments", tags=["Segmentation"])


@app.get("/", include_in_schema=False)
async def root():
    return {"service": "Churn Prediction API", "version": "1.0.0", "docs": "/docs"}


@app.get("/ui", include_in_schema=False)
async def dashboard_ui():
    html = """<!DOCTYPE html>
<html>
<head>
    <title>Churn Prediction API</title>
    <meta charset="utf-8"/>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Inter', sans-serif; background: #0f1117; color: #e2e8f0; min-height: 100vh; }
        .header { background: linear-gradient(135deg, #1a1f2e 0%, #0f1117 100%); border-bottom: 1px solid #2d3748; padding: 32px 48px; }
        .header h1 { font-size: 28px; font-weight: 700; color: #fff; }
        .header p { color: #718096; margin-top: 8px; font-size: 15px; }
        .badge { display: inline-block; background: #2d3748; color: #68d391; padding: 3px 10px; border-radius: 20px; font-size: 12px; font-weight: 600; margin-top: 12px; margin-right: 8px; }
        .container { max-width: 960px; margin: 0 auto; padding: 40px 48px; }
        .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; margin-top: 32px; }
        .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 24px; }
        .kpi { background: #1a1f2e; border: 1px solid #2d3748; border-radius: 10px; padding: 20px; text-align: center; }
        .kpi .value { font-size: 28px; font-weight: 700; }
        .kpi .label { color: #718096; font-size: 13px; margin-top: 4px; }
        .card { background: #1a1f2e; border: 1px solid #2d3748; border-radius: 12px; padding: 24px; }
        .card h3 { font-size: 16px; font-weight: 600; color: #fff; margin-bottom: 8px; }
        .card p { color: #718096; font-size: 14px; line-height: 1.6; }
        .method { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 700; margin-right: 8px; }
        .post { background: #276749; color: #68d391; }
        .get { background: #2a4365; color: #63b3ed; }
        .endpoint { font-family: monospace; font-size: 13px; color: #a0aec0; }
        .endpoints { margin-top: 16px; display: flex; flex-direction: column; gap: 8px; }
        .ep { display: flex; align-items: center; padding: 8px 12px; background: #0f1117; border-radius: 6px; }
        .links { display: flex; gap: 16px; margin-top: 24px; }
        .btn { padding: 10px 24px; border-radius: 8px; font-size: 14px; font-weight: 600; text-decoration: none; }
        .btn-primary { background: #e53e3e; color: white; }
        .btn-secondary { background: #2d3748; color: #e2e8f0; }
        .section-title { font-size: 18px; font-weight: 600; color: #fff; margin-top: 40px; margin-bottom: 4px; }
        .section-sub { color: #718096; font-size: 14px; margin-bottom: 20px; }
    </style>
</head>
<body>
    <div class="header">
        <h1>📉 Customer Churn Prediction & Segmentation</h1>
        <p>PySpark feature engineering · XGBoost 87%+ AUC · K-Means segmentation · SHAP explainability</p>
        <span class="badge">v1.0.0</span>
        <span class="badge" style="color:#fc8181;">XGBoost · AUC 87%+</span>
        <span class="badge" style="color:#63b3ed;">PySpark · 1M+ rows</span>
        <span class="badge" style="color:#b794f4;">K-Means · 5 Segments</span>
    </div>
    <div class="container">
        <div class="kpi-grid">
            <div class="kpi"><div class="value" style="color:#68d391;">87%+</div><div class="label">AUC-ROC Score</div></div>
            <div class="kpi"><div class="value" style="color:#63b3ed;">1M+</div><div class="label">Rows Processed</div></div>
            <div class="kpi"><div class="value" style="color:#b794f4;">5</div><div class="label">Customer Segments</div></div>
            <div class="kpi"><div class="value" style="color:#f6e05e;">30+</div><div class="label">Features Engineered</div></div>
        </div>

        <div class="links">
            <a class="btn btn-primary" href="/docs">Swagger UI</a>
            <a class="btn btn-secondary" href="/health">Health Check</a>
            <a class="btn btn-secondary" href="https://github.com/Manasavijr/churn-prediction" target="_blank">GitHub</a>
        </div>

        <div class="section-title">API Endpoints</div>
        <div class="section-sub">Real-time churn scoring for individual customers or batches</div>
        <div class="grid">
            <div class="card">
                <h3>🎯 Churn Prediction</h3>
                <p>Score individual or batch customers. Returns probability, risk tier, top risk factors, and retention action.</p>
                <div class="endpoints">
                    <div class="ep"><span class="method post">POST</span><span class="endpoint">/api/v1/predict/single</span></div>
                    <div class="ep"><span class="method post">POST</span><span class="endpoint">/api/v1/predict/batch</span></div>
                    <div class="ep"><span class="method post">POST</span><span class="endpoint">/api/v1/predict/explain</span></div>
                </div>
            </div>
            <div class="card">
                <h3>👥 Customer Segments</h3>
                <p>K-Means cluster insights. Champions, At-Risk, High Risk, Dormant — each with recommended business action.</p>
                <div class="endpoints">
                    <div class="ep"><span class="method get">GET</span><span class="endpoint">/api/v1/segments/summary</span></div>
                    <div class="ep"><span class="method get">GET</span><span class="endpoint">/api/v1/segments/high-risk</span></div>
                    <div class="ep"><span class="method get">GET</span><span class="endpoint">/api/v1/segments/metadata</span></div>
                </div>
            </div>
        </div>
    </div>
</body>
</html>"""
    return HTMLResponse(content=html)


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=settings.PORT, reload=settings.DEBUG)
