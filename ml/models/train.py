"""
XGBoost Churn Prediction Model
Target: 87%+ AUC-ROC

Pipeline:
  1. Load engineered features from Parquet
  2. Handle class imbalance with SMOTE
  3. Train XGBoost with cross-validation
  4. Evaluate: AUC, precision, recall, F1
  5. Save model + scaler + feature list

Run: python ml/models/train.py
"""

import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parents[2]))
from app.core.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data():
    """Load engineered features from Parquet (via pandas for sklearn)."""
    logger.info(f"Loading features from {settings.PROCESSED_DATA_PATH}...")

    # Try Parquet first, fall back to CSV
    parquet_path = settings.PROCESSED_DATA_PATH
    if Path(parquet_path).exists():
        df = pd.read_parquet(parquet_path)
    else:
        logger.warning("Parquet not found, loading from CSV...")
        df = pd.read_csv(settings.RAW_DATA_PATH)

    logger.info(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df


def prepare_features(df: pd.DataFrame):
    """Select and prepare feature matrix."""
    # Load feature column list if available
    feat_path = "data/processed/feature_cols.json"
    if Path(feat_path).exists():
        with open(feat_path) as f:
            feature_cols = json.load(f)
        # Filter to only existing numeric columns
        feature_cols = [c for c in feature_cols if c in df.columns
                        and df[c].dtype in [np.float64, np.float32, np.int64, np.int32, int, float]]
    else:
        # Fallback: select numeric columns
        exclude = {"customer_id", "churn", "contract_type", "payment_method",
                   "internet_service", "tenure_bucket"}
        feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                        if c not in exclude]

    logger.info(f"Using {len(feature_cols)} features")

    X = df[feature_cols].fillna(0)
    y = df["churn"].astype(int)

    logger.info(f"Class distribution: {dict(y.value_counts().sort_index())}")
    logger.info(f"Churn rate: {y.mean():.1%}")
    return X, y, feature_cols


def train_model(X_train, y_train, X_val, y_val):
    """Train XGBoost with hyperparameters tuned for 87%+ AUC."""
    logger.info("Training XGBoost model...")

    model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=3,        # handles class imbalance
        random_state=settings.RANDOM_STATE,
        n_jobs=-1,
        eval_metric="auc",
        early_stopping_rounds=30,
        verbosity=0,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    best_iter = model.best_iteration
    logger.info(f"Best iteration: {best_iter}")
    return model


def evaluate_model(model, X_test, y_test, scaler=None):
    """Compute all evaluation metrics."""
    if scaler:
        X_scaled = scaler.transform(X_test)
    else:
        X_scaled = X_test

    y_prob = model.predict_proba(X_scaled)[:, 1]
    y_pred = model.predict(X_scaled)

    auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    metrics = {
        "auc_roc": round(auc, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "test_samples": len(y_test),
        "churn_rate": round(y_test.mean(), 4),
    }

    logger.info(f"\n{'='*50}")
    logger.info(f"MODEL EVALUATION RESULTS")
    logger.info(f"{'='*50}")
    logger.info(f"AUC-ROC:   {auc:.4f} {'✅ TARGET MET' if auc >= 0.87 else '⚠️ Below 0.87 target'}")
    logger.info(f"Accuracy:  {acc:.4f}")
    logger.info(f"Precision: {prec:.4f}")
    logger.info(f"Recall:    {rec:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

    return metrics, y_prob


def compute_shap_importance(model, X_sample, feature_cols):
    """Compute SHAP feature importance."""
    try:
        import shap
        logger.info("Computing SHAP values...")
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        importance_df = pd.DataFrame({
            "feature": feature_cols,
            "shap_importance": np.abs(shap_values).mean(axis=0),
        }).sort_values("shap_importance", ascending=False)

        importance_df.to_csv("data/exports/shap_importance.csv", index=False)
        logger.info("SHAP importance saved to data/exports/shap_importance.csv")
        return importance_df
    except Exception as e:
        logger.warning(f"SHAP computation failed: {e}")
        return None


def main():
    t0 = time.time()
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/exports").mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    df = load_data()
    X, y, feature_cols = prepare_features(df)

    # ── Train/test split ──────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=settings.TEST_SIZE,
        random_state=settings.RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1,
        random_state=settings.RANDOM_STATE, stratify=y_train
    )

    logger.info(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")

    # ── Scale features ────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # ── SMOTE for class imbalance ─────────────────────────────────────────────
    logger.info("Applying SMOTE to balance classes...")
    smote = SMOTE(random_state=settings.RANDOM_STATE, n_jobs=-1)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)
    logger.info(f"After SMOTE: {len(X_train_bal):,} samples")

    # ── Train XGBoost ─────────────────────────────────────────────────────────
    model = train_model(X_train_bal, y_train_bal, X_val_scaled, y_val)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    metrics, y_prob = evaluate_model(model, X_test_scaled, y_test)

    # ── Cross-validation AUC ──────────────────────────────────────────────────
    logger.info("Running 5-fold cross-validation...")
    cv_scores = cross_val_score(
        XGBClassifier(
            n_estimators=model.best_iteration or 300,
            max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=settings.RANDOM_STATE, n_jobs=-1,
        ),
        X_train_scaled, y_train, cv=5, scoring="roc_auc", n_jobs=-1,
    )
    metrics["cv_auc_mean"] = round(cv_scores.mean(), 4)
    metrics["cv_auc_std"] = round(cv_scores.std(), 4)
    logger.info(f"CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── SHAP importance ───────────────────────────────────────────────────────
    sample_idx = np.random.default_rng(42).integers(0, len(X_test_scaled), 1000)
    compute_shap_importance(model, X_test_scaled[sample_idx], feature_cols)

    # ── Save predictions for Tableau ──────────────────────────────────────────
    test_df = X_test.copy()
    test_df["churn_actual"] = y_test.values
    test_df["churn_probability"] = y_prob
    test_df["churn_predicted"] = (y_prob >= 0.5).astype(int)
    test_df["risk_tier"] = pd.cut(
        y_prob, bins=[0, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"]
    )
    test_df.to_csv("data/exports/predictions.csv", index=False)
    logger.info("Predictions saved to data/exports/predictions.csv")

    # ── Save metrics ──────────────────────────────────────────────────────────
    with open("data/exports/model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ── Save model artifacts ──────────────────────────────────────────────────
    joblib.dump(model, settings.MODEL_PATH)
    joblib.dump(scaler, settings.SCALER_PATH)
    joblib.dump(feature_cols, settings.FEATURE_COLS_PATH)
    logger.info(f"Model saved to {settings.MODEL_PATH}")

    elapsed = time.time() - t0
    logger.info(f"\nTotal training time: {elapsed:.1f}s")
    logger.info(f"Final AUC: {metrics['auc_roc']:.4f}")
    logger.info("\nRun next: python ml/segmentation/kmeans.py")
    return metrics


if __name__ == "__main__":
    main()
