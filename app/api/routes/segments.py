"""
Segmentation endpoints — customer cluster insights.
"""

import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/summary")
async def get_segment_summary():
    """Return K-Means cluster summary for all segments."""
    path = "data/exports/segment_summary.csv"
    if not Path(path).exists():
        raise HTTPException(
            status_code=404,
            detail="Segment data not found. Run: python ml/segmentation/kmeans.py"
        )
    import pandas as pd
    df = pd.read_csv(path)
    return {"segments": df.to_dict(orient="records"), "total_segments": len(df)}


@router.get("/metadata")
async def get_segment_metadata():
    """Return segmentation metadata including features used."""
    path = "data/exports/segment_metadata.json"
    if not Path(path).exists():
        raise HTTPException(status_code=404, detail="Segment metadata not found.")
    with open(path) as f:
        return json.load(f)


@router.get("/high-risk")
async def get_high_risk_segment():
    """Return customers in high-risk segments."""
    path = "data/exports/tableau_data.csv"
    if not Path(path).exists():
        raise HTTPException(status_code=404, detail="Segment data not found.")
    import pandas as pd
    df = pd.read_csv(path)
    high_risk = df[df["segment"].isin(["High Risk", "Critical"])] if "segment" in df.columns else df
    return {
        "high_risk_count": len(high_risk),
        "avg_churn_probability": round(high_risk["churn_probability"].mean(), 4)
        if "churn_probability" in high_risk.columns else None,
        "pct_of_total": round(len(high_risk) / len(df) * 100, 1),
    }
