"""
Model 1: Dynamic Premium Subscriptions (Q-Commerce)
XGBoost Regression Training Script
Target: weekly_premium_inr
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import json
import os

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATA_PATH   = "dynamic_premium_v2_dataset.csv"
MODEL_OUT   = "model1_xgboost.json"       # XGBoost native format
ENCODER_OUT = "zone_label_encoder.pkl"    # LabelEncoder for zone_category
METRICS_OUT = "training_metrics.json"

FEATURE_COLS = [
    "historical_zone_risk_score",
    "predictive_environmental_risk",
    "predictive_sociopolitical_risk",
    "dpdt_pct",
    "zone_category",     # categorical — label-encoded
    "zone_penalty_inr",  # engineered intermediate, kept for signal
    "subtotal_inr",      # engineered intermediate, kept for signal
]
TARGET_COL = "weekly_premium_inr"

RANDOM_STATE = 42
TEST_SIZE    = 0.20

# XGBoost hyperparameters (tuned for this dataset size)
XGB_PARAMS = {
    "objective":        "reg:squarederror",
    "n_estimators":     500,
    "learning_rate":    0.05,
    "max_depth":        5,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma":            0.1,
    "reg_alpha":        0.05,
    "reg_lambda":       1.0,
    "random_state":     RANDOM_STATE,
    "n_jobs":           -1,
    "tree_method":      "hist",   # fast histogram-based split finding
    "early_stopping_rounds": 30,  # guard against overfit on eval set
}

# ── 1. LOAD DATA ──────────────────────────────────────────────────────────────
print("=" * 60)
print("MODEL 1 — Dynamic Premium XGBoost Training")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n[1/6] Dataset loaded  →  {df.shape[0]:,} rows × {df.shape[1]} cols")
print(f"      Target range : ₹{df[TARGET_COL].min():.2f} – ₹{df[TARGET_COL].max():.2f}")
print(f"      Zone dist.   : {df['zone_category'].value_counts().to_dict()}")

# ── 2. FEATURE ENGINEERING ────────────────────────────────────────────────────
print("\n[2/6] Feature engineering …")

# Combined predictive risk signal
df["combined_predictive_risk"] = (
    df["predictive_environmental_risk"] + df["predictive_sociopolitical_risk"]
) / 2.0

# DPDT inverted (penalty signal — higher = more penalised)
df["dpdt_penalty_factor"] = (100.0 - df["dpdt_pct"]) / 100.0

# Zone × DPDT interaction (captures how badly a "lazy" rider is penalised in hot zones)
df["zone_penalty_x_dpdt"] = df["zone_penalty_inr"] * df["dpdt_penalty_factor"]

# Extend feature list with engineered columns
FEATURE_COLS_EXT = FEATURE_COLS + [
    "combined_predictive_risk",
    "dpdt_penalty_factor",
    "zone_penalty_x_dpdt",
]

# Label-encode zone_category  (GREEN=0, ORANGE=1, RED=2)
le = LabelEncoder()
df["zone_category"] = le.fit_transform(df["zone_category"])
joblib.dump(le, ENCODER_OUT)
print(f"      LabelEncoder saved  →  {ENCODER_OUT}")
print(f"      Classes: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ── 3. TRAIN / TEST SPLIT ─────────────────────────────────────────────────────
print("\n[3/6] Train/test split …")

X = df[FEATURE_COLS_EXT]
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print(f"      Train : {len(X_train):,} rows  |  Test : {len(X_test):,} rows")

# ── 4. TRAIN XGBOOST ─────────────────────────────────────────────────────────
print("\n[4/6] Training XGBoost regressor …")

model = xgb.XGBRegressor(**XGB_PARAMS)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=50,        # print every 50 rounds
)

model.save_model(MODEL_OUT)
print(f"\n      Model saved  →  {MODEL_OUT}")
print(f"      Best iteration : {model.best_iteration}")

# ── 5. EVALUATION ─────────────────────────────────────────────────────────────
print("\n[5/6] Evaluating …")

y_pred_test  = model.predict(X_test)
y_pred_train = model.predict(X_train)

def regression_report(y_true, y_pred, split_name):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    print(f"\n  [{split_name}]")
    print(f"    MAE  : ₹{mae:.4f}")
    print(f"    RMSE : ₹{rmse:.4f}")
    print(f"    R²   : {r2:.6f}")
    print(f"    MAPE : {mape:.4f}%")
    return {"mae": round(mae, 4), "rmse": round(rmse, 4),
            "r2": round(r2, 6), "mape_pct": round(mape, 4)}

train_metrics = regression_report(y_train, y_pred_train, "TRAIN")
test_metrics  = regression_report(y_test,  y_pred_test,  "TEST")

# 5-fold CV on full dataset for a robust generalisation estimate
print("\n  [5-fold CV on full dataset]")
cv_model = xgb.XGBRegressor(**{k: v for k, v in XGB_PARAMS.items()
                                if k != "early_stopping_rounds"})
cv_scores = cross_val_score(cv_model, X, y, cv=KFold(n_splits=5, shuffle=True,
                             random_state=RANDOM_STATE),
                             scoring="neg_mean_absolute_error")
cv_mae = -cv_scores.mean()
print(f"    CV MAE (mean ± std) : ₹{cv_mae:.4f} ± ₹{(-cv_scores).std():.4f}")

# ── 6. FEATURE IMPORTANCE ─────────────────────────────────────────────────────
print("\n[6/6] Feature importance (weight) …")
importance = dict(zip(X.columns, model.feature_importances_))
importance_sorted = sorted(importance.items(), key=lambda x: x[1], reverse=True)
for feat, score in importance_sorted:
    bar = "█" * int(score * 40)
    print(f"  {feat:<35} {score:.4f}  {bar}")

# ── SAVE METRICS ──────────────────────────────────────────────────────────────
metrics_out = {
    "train": train_metrics,
    "test":  test_metrics,
    "cv_mae_mean": round(cv_mae, 4),
    "cv_mae_std":  round((-cv_scores).std(), 4),
    "best_iteration": int(model.best_iteration),
    "feature_importance": {k: round(float(v), 6) for k, v in importance_sorted},
}
with open(METRICS_OUT, "w") as f:
    json.dump(metrics_out, f, indent=2)

print(f"\n  Metrics saved  →  {METRICS_OUT}")
print("\n" + "=" * 60)
print("Training complete.")
print("=" * 60)


# ── INFERENCE HELPER ──────────────────────────────────────────────────────────
def predict_premium(
    historical_zone_risk_score: float,
    predictive_environmental_risk: float,
    predictive_sociopolitical_risk: float,
    dpdt_pct: float,
    zone_category: str,     # "GREEN" | "ORANGE" | "RED"
    zone_penalty_inr: float,
    subtotal_inr: float,
) -> float:
    """
    Run a single inference with the trained model.
    Mirrors the feature engineering applied during training.
    """
    le_loaded    = joblib.load(ENCODER_OUT)
    model_loaded = xgb.XGBRegressor()
    model_loaded.load_model(MODEL_OUT)

    zone_enc             = int(le_loaded.transform([zone_category])[0])
    combined_risk        = (predictive_environmental_risk + predictive_sociopolitical_risk) / 2.0
    dpdt_penalty_factor  = (100.0 - dpdt_pct) / 100.0
    zone_penalty_x_dpdt  = zone_penalty_inr * dpdt_penalty_factor

    row = pd.DataFrame([{
        "historical_zone_risk_score":   historical_zone_risk_score,
        "predictive_environmental_risk": predictive_environmental_risk,
        "predictive_sociopolitical_risk": predictive_sociopolitical_risk,
        "dpdt_pct":                     dpdt_pct,
        "zone_category":                zone_enc,
        "zone_penalty_inr":             zone_penalty_inr,
        "subtotal_inr":                 subtotal_inr,
        "combined_predictive_risk":     combined_risk,
        "dpdt_penalty_factor":          dpdt_penalty_factor,
        "zone_penalty_x_dpdt":          zone_penalty_x_dpdt,
    }])
    return round(float(model_loaded.predict(row)[0]), 2)


# ── QUICK SMOKE TEST ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Orange zone rider, 80% DPDT — expected ≈ ₹100.80 (from spec example)
    pred = predict_premium(
        historical_zone_risk_score=0.55,
        predictive_environmental_risk=0.5,
        predictive_sociopolitical_risk=0.3,
        dpdt_pct=80.0,
        zone_category="ORANGE",
        zone_penalty_inr=24.0,
        subtotal_inr=84.0,
    )
    print(f"\nSmoke test prediction (ORANGE, DPDT=80%): ₹{pred}")
