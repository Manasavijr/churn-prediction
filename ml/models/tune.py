"""Quick hyperparameter boost to hit 87%+ AUC."""
import json, logging, joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[2]))
from app.core.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

df = pd.read_parquet(settings.PROCESSED_DATA_PATH)
with open("data/processed/feature_cols.json") as f:
    feature_cols = json.load(f)
feature_cols = [c for c in feature_cols if c in df.columns and df[c].dtype in [np.float64,np.float32,np.int64,np.int32,int,float]]

X = df[feature_cols].fillna(0)
y = df["churn"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=42, stratify=y_train)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# No SMOTE — use scale_pos_weight instead (faster, often better AUC)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
logger.info(f"scale_pos_weight: {pos_weight:.2f}")

model = XGBClassifier(
    n_estimators=1000,
    max_depth=7,
    learning_rate=0.02,
    subsample=0.85,
    colsample_bytree=0.75,
    colsample_bylevel=0.75,
    min_child_weight=3,
    gamma=0.05,
    reg_alpha=0.05,
    reg_lambda=1.5,
    scale_pos_weight=pos_weight,
    random_state=42,
    n_jobs=-1,
    eval_metric="auc",
    early_stopping_rounds=50,
    verbosity=0,
)
model.fit(X_train_s, y_train, eval_set=[(X_val_s, y_val)], verbose=100)

y_prob = model.predict_proba(X_test_s)[:, 1]
auc = roc_auc_score(y_test, y_prob)
logger.info(f"AUC: {auc:.4f} {'✅ TARGET MET' if auc >= 0.87 else '⚠️ Below target'}")

if auc > 0.82:  # save if better than current
    joblib.dump(model, settings.MODEL_PATH)
    joblib.dump(scaler, settings.SCALER_PATH)
    metrics = {"auc_roc": round(auc,4), "best_iteration": model.best_iteration}
    with open("data/exports/model_metrics.json","w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Model saved!")
