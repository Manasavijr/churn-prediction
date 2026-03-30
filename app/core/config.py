from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    # ── Service ──────────────────────────────────────────────────────────────
    APP_NAME: str = "churn-prediction"
    VERSION: str = "1.0.0"
    DEBUG: bool = False
    PORT: int = 8080

    # ── Model ────────────────────────────────────────────────────────────────
    MODEL_PATH: str = "data/processed/churn_model.joblib"
    SCALER_PATH: str = "data/processed/scaler.joblib"
    KMEANS_PATH: str = "data/processed/kmeans_model.joblib"
    FEATURE_COLS_PATH: str = "data/processed/feature_cols.joblib"

    # ── PySpark ──────────────────────────────────────────────────────────────
    SPARK_APP_NAME: str = "ChurnPrediction"
    SPARK_MASTER: str = "local[*]"
    SPARK_EXECUTOR_MEMORY: str = "4g"
    SPARK_DRIVER_MEMORY: str = "4g"

    # ── ML ───────────────────────────────────────────────────────────────────
    TARGET_AUC: float = 0.87
    N_CLUSTERS: int = 5
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    CV_FOLDS: int = 5

    # ── Data ─────────────────────────────────────────────────────────────────
    RAW_DATA_PATH: str = "data/raw/customers.csv"
    PROCESSED_DATA_PATH: str = "data/processed/features.parquet"
    EXPORTS_PATH: str = "data/exports"
    N_SYNTHETIC_ROWS: int = 1_000_000

    # ── GCP ──────────────────────────────────────────────────────────────────
    GCP_PROJECT_ID: Optional[str] = None
    GCS_BUCKET_NAME: Optional[str] = None


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
