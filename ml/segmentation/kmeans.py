"""
K-Means Customer Segmentation
Groups customers into 5 risk-scored clusters for business action.

Segments:
  0 - Champions (low churn, high value)
  1 - At-Risk High Value (medium churn, high value)
  2 - New Customers (short tenure, uncertain)
  3 - High Risk (high churn probability)
  4 - Dormant (low engagement, low value)

Run: python ml/segmentation/kmeans.py
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parents[2]))
from app.core.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SEGMENT_NAMES = {
    0: "Champions",
    1: "At-Risk High Value",
    2: "New Customers",
    3: "High Risk",
    4: "Dormant",
}

SEGMENT_ACTIONS = {
    "Champions": "Loyalty rewards program — retain and upsell",
    "At-Risk High Value": "Proactive outreach — priority retention",
    "New Customers": "Onboarding optimization — early engagement",
    "High Risk": "Immediate intervention — discount or contract offer",
    "Dormant": "Re-engagement campaign — win-back offers",
}


def load_data():
    """Load data with churn predictions if available."""
    pred_path = "data/exports/predictions.csv"
    if Path(pred_path).exists():
        logger.info(f"Loading predictions from {pred_path}")
        df = pd.read_csv(pred_path)
    else:
        logger.info("Loading raw data (no predictions found)")
        df = pd.read_csv(settings.RAW_DATA_PATH)
        df["churn_probability"] = df["churn"].astype(float)
    return df


def run_segmentation(df: pd.DataFrame, n_clusters: int = 5):
    """Run K-Means segmentation on key customer features."""
    logger.info(f"Running K-Means segmentation (k={n_clusters})...")

    # Features for segmentation — business-meaningful dimensions
    seg_features = [
        col for col in [
            "tenure_months", "monthly_charges", "total_charges",
            "support_tickets", "num_complaints", "login_frequency",
            "days_since_last_login", "avg_monthly_gb",
            "service_count", "churn_probability",
            "service_adoption_rate", "lifetime_value",
        ] if col in df.columns
    ]

    # Fallback if engineered features not available
    if len(seg_features) < 4:
        seg_features = [
            col for col in [
                "tenure_months", "monthly_charges", "total_charges",
                "support_tickets", "num_complaints", "login_frequency",
                "days_since_last_login", "avg_monthly_gb",
            ] if col in df.columns
        ]

    logger.info(f"Segmentation features: {seg_features}")

    X_seg = df[seg_features].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_seg)

    # Use mini-batch K-Means for large datasets (much faster)
    from sklearn.cluster import MiniBatchKMeans
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=settings.RANDOM_STATE,
        batch_size=10_000,
        n_init=10,
    )
    df["cluster"] = kmeans.fit_predict(X_scaled)
    logger.info(f"Inertia: {kmeans.inertia_:.2f}")

    # ── Assign segment names based on cluster characteristics ─────────────────
    cluster_stats = df.groupby("cluster").agg(
        size=("cluster", "count"),
        avg_tenure=("tenure_months", "mean"),
        avg_monthly=("monthly_charges", "mean"),
        avg_churn_prob=("churn_probability", "mean") if "churn_probability" in df.columns else ("tenure_months", "mean"),
        avg_support=("support_tickets", "mean"),
    ).reset_index()

    # Sort clusters by churn probability to assign meaningful names
    cluster_stats = cluster_stats.sort_values("avg_churn_prob")
    cluster_stats["segment_name"] = [
        "Champions", "Loyal Customers", "At-Risk", "High Risk", "Critical"
    ][:n_clusters]

    segment_map = dict(zip(cluster_stats["cluster"], cluster_stats["segment_name"]))
    df["segment"] = df["cluster"].map(segment_map)
    df["segment_action"] = df["segment"].map(SEGMENT_ACTIONS)

    logger.info("\nSegment Summary:")
    for _, row in cluster_stats.iterrows():
        logger.info(
            f"  {row['segment_name']:20s} | n={row['size']:>8,} | "
            f"tenure={row['avg_tenure']:.0f}mo | "
            f"MRR=${row['avg_monthly']:.0f} | "
            f"churn_prob={row['avg_churn_prob']:.1%}"
        )

    return df, kmeans, cluster_stats, seg_features


def main():
    Path("data/exports").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    df = load_data()

    # Sample for speed if dataset is very large
    if len(df) > 500_000:
        logger.info(f"Sampling 500K rows for segmentation (full dataset: {len(df):,})")
        df_sample = df.sample(500_000, random_state=42)
    else:
        df_sample = df

    df_seg, kmeans, cluster_stats, seg_features = run_segmentation(
        df_sample, n_clusters=settings.N_CLUSTERS
    )

    # ── Save outputs ──────────────────────────────────────────────────────────
    joblib.dump(kmeans, settings.KMEANS_PATH)
    logger.info(f"K-Means model saved to {settings.KMEANS_PATH}")

    # Segment summary for Tableau
    cluster_stats.to_csv("data/exports/segment_summary.csv", index=False)

    # Full segmented dataset for Tableau
    tableau_df = df_seg[[
        col for col in [
            "tenure_months", "monthly_charges", "total_charges",
            "churn", "churn_probability", "churn_predicted",
            "risk_tier", "cluster", "segment", "segment_action",
            "support_tickets", "num_complaints", "internet_service",
            "contract_type", "payment_method",
        ] if col in df_seg.columns
    ]]
    tableau_df.to_csv("data/exports/tableau_data.csv", index=False)
    logger.info("Tableau export saved to data/exports/tableau_data.csv")

    # Segment metadata
    segment_meta = {
        "n_clusters": settings.N_CLUSTERS,
        "features_used": seg_features,
        "segments": cluster_stats.to_dict(orient="records"),
    }
    with open("data/exports/segment_metadata.json", "w") as f:
        json.dump(segment_meta, f, indent=2, default=str)

    logger.info("\nSegmentation complete!")
    logger.info("Run next: python dashboard/generate_dashboard.py")


if __name__ == "__main__":
    main()
