"""
Aegesis Payout Engine v2 — Eligibility Classifier Training Script
=================================================================
Trains a GradientBoostingClassifier to predict is_eligible (binary 0/1).

Artefacts saved to ./models/
  - eligibility_classifier.joblib
  - feature_metadata.json
"""

import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH   = "payout_engine_v2_dataset.csv"
OUTPUT_DIR  = Path("models")
RANDOM_SEED = 42

OUTPUT_DIR.mkdir(exist_ok=True)

# ── 1. Load ───────────────────────────────────────────────────────────────────
print("=" * 60)
print("  Aegesis — Eligibility Classifier Training")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n[INFO] Loaded {len(df):,} rows")
print(f"[INFO] Eligible   : {df['is_eligible'].sum():,}")
print(f"[INFO] Ineligible : {(df['is_eligible'] == 0).sum():,}\n")

# ── 2. Feature Engineering ────────────────────────────────────────────────────
# APP_SUSPENSION_ORACLE bypasses the 2.5 km radius rule — make it explicit
df["is_app_suspension"] = (df["trigger_category"] == "APP_SUSPENSION_ORACLE").astype(int)

# Cyclic hour encoding to capture 23->0 wrap-around
df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)

# ── 3. Feature Sets ───────────────────────────────────────────────────────────
NUMERIC = [
    "distance_from_epicenter_km",
    "historical_hourly_wage",
    "disruption_duration_hours",
    "severity_multiplier",
    "coverage_pct",
    "hour_sin",
    "hour_cos",
    "is_app_suspension",
]
CATEGORICAL = ["trigger_category", "zone_category", "day_of_week", "city"]

X = df[NUMERIC + CATEGORICAL]
y = df["is_eligible"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)

# ── 4. Pipeline ───────────────────────────────────────────────────────────────
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", GradientBoostingClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        min_samples_leaf=20,
        random_state=RANDOM_SEED,
    )),
])

# ── 5. Train ──────────────────────────────────────────────────────────────────
print("[INFO] Training ...")
pipeline.fit(X_train, y_train)

# ── 6. Evaluate ───────────────────────────────────────────────────────────────
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

print(f"\nClassification Report (test set, n={len(y_test):,}):")
print(classification_report(y_test, y_pred, target_names=["Ineligible", "Eligible"]))
print(f"ROC-AUC : {roc_auc_score(y_test, y_prob):.4f}")

# ── 7. Save Artefacts ─────────────────────────────────────────────────────────
model_path = OUTPUT_DIR / "eligibility_classifier.joblib"
joblib.dump(pipeline, model_path)
print(f"\n[SAVED] {model_path}")

meta_path = OUTPUT_DIR / "feature_metadata.json"
with open(meta_path, "w") as f:
    json.dump({"numeric_features": NUMERIC, "categorical_features": CATEGORICAL}, f, indent=2)
print(f"[SAVED] {meta_path}")

# ── 8. Smoke Test ─────────────────────────────────────────────────────────────
print("\n[SMOKE TEST] Rider 1.1 km from RED zone SEVERE_RAIN epicenter -> expect ELIGIBLE")
smoke = pd.DataFrame([{
    "distance_from_epicenter_km": 1.1,
    "historical_hourly_wage":     120.0,
    "disruption_duration_hours":  3.0,
    "severity_multiplier":        1.0,
    "coverage_pct":               0.35,
    "hour_sin":                   np.sin(2 * np.pi * 20 / 24),
    "hour_cos":                   np.cos(2 * np.pi * 20 / 24),
    "is_app_suspension":          0,
    "trigger_category":           "SEVERE_RAIN",
    "zone_category":              "RED",
    "day_of_week":                "Mon",
    "city":                       "Mumbai",
}])
result = pipeline.predict(smoke[NUMERIC + CATEGORICAL])[0]
print(f"  -> {'ELIGIBLE' if result else 'INELIGIBLE'}")

print("\n[DONE] Artefacts in ./models/")
