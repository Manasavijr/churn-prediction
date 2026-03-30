"""
PySpark Feature Engineering Pipeline
Processes 1M+ customer records at scale.

Features engineered:
  - Revenue features (ARPU, charge ratios, tenure value)
  - Engagement features (login recency, service adoption rate)
  - Risk features (support burden, complaint rate)
  - Contract features (one-hot encoded)
  - Interaction features (tenure × monthly charges)

Run: python ml/pipeline/feature_engineering.py
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_spark_session(app_name: str = "ChurnFeatureEngineering"):
    """Create and configure Spark session."""
    from pyspark.sql import SparkSession
    from app.core.config import settings

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master(settings.SPARK_MASTER)
        .config("spark.executor.memory", settings.SPARK_EXECUTOR_MEMORY)
        .config("spark.driver.memory", settings.SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.default.parallelism", "200")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    logger.info(f"Spark session created: {spark.version}")
    return spark


def engineer_features(spark, input_path: str, output_path: str):
    """
    Full PySpark feature engineering pipeline.
    Processes raw CSV → engineered Parquet.
    """
    from pyspark.sql import functions as F
    from pyspark.sql.types import IntegerType, DoubleType

    logger.info(f"Loading data from {input_path}...")
    t0 = time.time()

    df = spark.read.csv(input_path, header=True, inferSchema=True)
    n_rows = df.count()
    logger.info(f"Loaded {n_rows:,} rows")

    # ── Revenue Features ─────────────────────────────────────────────────────
    logger.info("Engineering revenue features...")
    df = df.withColumn(
        "avg_revenue_per_month",
        F.col("total_charges") / F.greatest(F.col("tenure_months"), F.lit(1))
    )
    df = df.withColumn(
        "charge_per_service",
        F.col("monthly_charges") / F.greatest(
            (F.col("phone_service") + F.col("multiple_lines") +
             F.col("online_security") + F.col("online_backup") +
             F.col("device_protection") + F.col("tech_support") +
             F.col("streaming_tv") + F.col("streaming_movies") + F.lit(1)),
            F.lit(1)
        )
    )
    df = df.withColumn(
        "lifetime_value",
        F.col("monthly_charges") * F.col("tenure_months")
    )
    df = df.withColumn(
        "monthly_charge_ratio",
        F.col("monthly_charges") / F.lit(120.0)   # normalized to max
    )

    # ── Engagement Features ───────────────────────────────────────────────────
    logger.info("Engineering engagement features...")
    df = df.withColumn(
        "login_recency_score",
        F.lit(1.0) - (F.col("days_since_last_login") / F.lit(365.0))
    )
    df = df.withColumn(
        "service_count",
        (F.col("phone_service") + F.col("multiple_lines") +
         F.col("online_security") + F.col("online_backup") +
         F.col("device_protection") + F.col("tech_support") +
         F.col("streaming_tv") + F.col("streaming_movies"))
    )
    df = df.withColumn(
        "service_adoption_rate",
        F.col("service_count") / F.lit(8.0)
    )
    df = df.withColumn(
        "gb_per_login",
        F.col("avg_monthly_gb") / F.greatest(F.col("login_frequency"), F.lit(1))
    )

    # ── Risk Features ─────────────────────────────────────────────────────────
    logger.info("Engineering risk features...")
    df = df.withColumn(
        "support_burden",
        F.col("support_tickets") + F.col("num_complaints") * 2
    )
    df = df.withColumn(
        "complaint_rate",
        F.col("num_complaints") / F.greatest(F.col("tenure_months"), F.lit(1))
    )
    df = df.withColumn(
        "ticket_rate",
        F.col("support_tickets") / F.greatest(F.col("tenure_months"), F.lit(1))
    )

    # ── Tenure Buckets ────────────────────────────────────────────────────────
    df = df.withColumn(
        "tenure_bucket",
        F.when(F.col("tenure_months") <= 12, "new")
         .when(F.col("tenure_months") <= 36, "mid")
         .otherwise("loyal")
    )
    df = df.withColumn("is_new_customer", (F.col("tenure_months") <= 6).cast(IntegerType()))
    df = df.withColumn("is_loyal_customer", (F.col("tenure_months") >= 48).cast(IntegerType()))

    # ── Contract One-Hot Encoding ─────────────────────────────────────────────
    df = df.withColumn(
        "contract_month_to_month",
        (F.col("contract_type") == "Month-to-month").cast(IntegerType())
    )
    df = df.withColumn(
        "contract_one_year",
        (F.col("contract_type") == "One year").cast(IntegerType())
    )
    df = df.withColumn(
        "contract_two_year",
        (F.col("contract_type") == "Two year").cast(IntegerType())
    )

    # ── Internet Service Encoding ─────────────────────────────────────────────
    df = df.withColumn(
        "internet_fiber",
        (F.col("internet_service") == "Fiber optic").cast(IntegerType())
    )
    df = df.withColumn(
        "internet_dsl",
        (F.col("internet_service") == "DSL").cast(IntegerType())
    )
    df = df.withColumn(
        "internet_none",
        (F.col("internet_service") == "No").cast(IntegerType())
    )

    # ── Payment Method Encoding ───────────────────────────────────────────────
    df = df.withColumn(
        "payment_electronic_check",
        (F.col("payment_method") == "Electronic check").cast(IntegerType())
    )
    df = df.withColumn(
        "payment_credit_card",
        (F.col("payment_method") == "Credit card").cast(IntegerType())
    )

    # ── Interaction Features ──────────────────────────────────────────────────
    df = df.withColumn(
        "tenure_x_monthly",
        F.col("tenure_months") * F.col("monthly_charges")
    )
    df = df.withColumn(
        "fiber_x_monthly",
        F.col("internet_fiber") * F.col("monthly_charges")
    )
    df = df.withColumn(
        "mtm_x_monthly",
        F.col("contract_month_to_month") * F.col("monthly_charges")
    )

    # ── Compute churn statistics per segment (window functions) ───────────────
    logger.info("Computing segment-level statistics...")
    from pyspark.sql.window import Window

    contract_window = Window.partitionBy("contract_type")
    df = df.withColumn(
        "contract_avg_churn",
        F.mean("churn").over(contract_window)
    )

    internet_window = Window.partitionBy("internet_service")
    df = df.withColumn(
        "internet_avg_churn",
        F.mean("churn").over(internet_window)
    )

    # ── Save to Parquet ───────────────────────────────────────────────────────
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving engineered features to {output_path}...")
    df.write.mode("overwrite").parquet(output_path)

    elapsed = time.time() - t0
    logger.info(f"Feature engineering complete in {elapsed:.1f}s")
    logger.info(f"Output: {output_path}")
    logger.info(f"Total features: {len(df.columns)}")

    # Save feature list
    feature_cols = [
        c for c in df.columns
        if c not in ("customer_id", "contract_type", "payment_method",
                     "internet_service", "tenure_bucket", "churn")
    ]
    import json
    with open("data/processed/feature_cols.json", "w") as f:
        json.dump(feature_cols, f, indent=2)
    logger.info(f"Saved {len(feature_cols)} feature column names")

    return df, feature_cols


def main():
    from app.core.config import settings

    spark = create_spark_session()
    try:
        df, features = engineer_features(
            spark,
            input_path=settings.RAW_DATA_PATH,
            output_path=settings.PROCESSED_DATA_PATH,
        )
        logger.info(f"\nFeature engineering summary:")
        logger.info(f"  Input rows: {df.count():,}")
        logger.info(f"  Features engineered: {len(features)}")
        logger.info(f"  Output: {settings.PROCESSED_DATA_PATH}")
        logger.info("\nRun next: python ml/models/train.py")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
