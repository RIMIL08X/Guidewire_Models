"""
backend/ml_pipelines/fraud_detection.py
Production-grade Anomaly Detection — Isolation Forest Pipeline (no-claims variant)
Features: movement, temporal, identity signals only (claims_last_10min / claims_last_1hr removed)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
DATA_PATH  = Path("fraud_detection_dataset_csv.xlsx")
MODEL_PATH = Path("fraud_model.pkl")

FEATURE_COLS = [
    "distance_jump_km",
    "time_delta_sec",
    "speed_kmph",
    "ip_subnet_count",
    "device_uniqueness_score",
    "geo_fence_match",
    "distance_from_event_km",
    "time_of_day",
    "burst_activity_flag",
]
LABEL_COL = "is_anomaly"

DEFAULT_THRESHOLD: float = 0.60


# ===========================================================================
# 1. DATA HANDLING
# ===========================================================================

def load_data(path: str | Path = DATA_PATH) -> Tuple[pd.DataFrame, pd.Series]:
    path = Path(path)
    df = pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)
    print(f"[Data]  Loaded {len(df):,} rows × {df.shape[1]} columns from '{path}'")

    missing = df.isnull().sum()
    if missing.any():
        cols_with_na = missing[missing > 0]
        print(f"[Data]  Missing values — imputing with column medians:\n{cols_with_na}")
        df.fillna(df.median(numeric_only=True), inplace=True)
    else:
        print("[Data]  No missing values found.")

    for col in FEATURE_COLS:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in dataset.")
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col].fillna(df[col].median(), inplace=True)

    y = df[LABEL_COL].copy() if LABEL_COL in df.columns else None
    X = df[FEATURE_COLS].copy()

    label_dist = y.value_counts().to_dict() if y is not None else {}
    print(f"[Data]  Features used : {FEATURE_COLS}")
    print(f"[Data]  Label dist    : {label_dist}  "
          f"(contamination ≈ {label_dist.get(1, 0) / len(df):.2%})")
    return X, y


# ===========================================================================
# 2. SCALING + 3. MODEL
# ===========================================================================

def build_pipeline(
    n_estimators: int = 100,
    contamination: float = 0.1,
    random_state: int = 42,
) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("iforest", IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )),
    ])


# ===========================================================================
# 4. TRAINING
# ===========================================================================

def train_pipeline(pipeline: Pipeline, X: pd.DataFrame) -> Pipeline:
    print(f"[Train] Fitting IsolationForest on {len(X):,} samples, {len(FEATURE_COLS)} features …")
    pipeline.fit(X)
    scores = pipeline.decision_function(X)
    pipeline.score_min_ = float(scores.min())
    pipeline.score_max_ = float(scores.max())
    print(f"[Train] Done.  Score range → [{pipeline.score_min_:.5f}, {pipeline.score_max_:.5f}]")
    return pipeline


# ===========================================================================
# 5. EVALUATION
# ===========================================================================

def evaluate_pipeline(pipeline: Pipeline, X: pd.DataFrame, y_true: pd.Series) -> None:
    raw_preds = pipeline.predict(X)
    y_pred    = np.where(raw_preds == -1, 1, 0)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    f1        = f1_score(y_true, y_pred, zero_division=0)

    print("\n" + "=" * 55)
    print("  ANOMALY DETECTION EVALUATION")
    print("=" * 55)
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print("-" * 55)
    print(classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"]))
    print("=" * 55 + "\n")


# ===========================================================================
# 6. ANOMALY SCORE DISTRIBUTION
# ===========================================================================

def show_score_distribution(pipeline: Pipeline, X: pd.DataFrame) -> None:
    scores = pipeline.decision_function(X)
    print("Anomaly Score Distribution (raw decision_function):")
    print("-" * 42)
    stats = pd.Series(scores).describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    for stat, val in stats.items():
        print(f"  {stat:<8}: {val:+.5f}")
    norm = _normalise_score(scores, pipeline.score_min_, pipeline.score_max_)
    print(f"\n  Normalised [0–1] — mean: {norm.mean():.4f}  "
          f"std: {norm.std():.4f}  max: {norm.max():.4f}\n")


def _normalise_score(
    raw_scores: np.ndarray,
    score_min: float | None = None,
    score_max: float | None = None,
) -> np.ndarray:
    inverted = -raw_scores
    lo = -score_max if score_max is not None else inverted.min()
    hi = -score_min if score_min is not None else inverted.max()
    if hi == lo:
        return np.zeros_like(inverted, dtype=float)
    return np.clip((inverted - lo) / (hi - lo), 0.0, 1.0)


# ===========================================================================
# 7. MODEL SAVING / LOADING
# ===========================================================================

def save_pipeline(pipeline: Pipeline, path: str | Path = MODEL_PATH) -> None:
    joblib.dump(pipeline, path)
    size_kb = Path(path).stat().st_size / 1024
    print(f"[Save]  Pipeline saved → '{path}'  ({size_kb:.1f} KB)")


def load_pipeline(path: str | Path = MODEL_PATH) -> Pipeline:
    pipeline = joblib.load(path)
    print(f"[Load]  Pipeline loaded from '{path}'")
    return pipeline


# ===========================================================================
# 8 & 9. INFERENCE FUNCTION WITH CONFIGURABLE THRESHOLD
# ===========================================================================

def detect_anomaly(
    input_dict: Dict[str, float],
    pipeline: Pipeline | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, object]:
    """
    Predict whether a single insurance event is anomalous.

    Parameters
    ----------
    input_dict : dict
        Must contain all 9 keys in FEATURE_COLS.
        NOTE: claims_last_10min and claims_last_1hr are NOT used in this model.
    pipeline : fitted sklearn Pipeline, optional
        Auto-loaded from MODEL_PATH if None.
    threshold : float
        Normalised anomaly score cutoff [0, 1]. Default 0.60.
        Lower → higher recall (catch more fraud, more false positives).
        Higher → higher precision (fewer alerts, may miss edge cases).

    Returns
    -------
    dict:
        anomaly_score  : float  — normalised [0, 1]
        raw_score      : float  — raw IF decision_function value
        decision       : str    — "anomaly" | "normal"
        threshold_used : float
    """
    missing_keys = [c for c in FEATURE_COLS if c not in input_dict]
    if missing_keys:
        raise KeyError(f"Missing feature(s): {missing_keys}")

    if pipeline is None:
        pipeline = load_pipeline()

    row       = pd.DataFrame([[input_dict[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)
    raw_score = float(pipeline.decision_function(row)[0])

    s_min = getattr(pipeline, "score_min_", None)
    s_max = getattr(pipeline, "score_max_", None)
    norm_score = float(_normalise_score(np.array([raw_score]), s_min, s_max)[0])

    return {
        "anomaly_score" : round(norm_score, 6),
        "raw_score"     : round(raw_score, 6),
        "decision"      : "anomaly" if norm_score >= threshold else "normal",
        "threshold_used": threshold,
    }


# ===========================================================================
# MAIN PIPELINE
# ===========================================================================

def run_pipeline(data_path: str | Path = DATA_PATH) -> Pipeline:
    X, y      = load_data(data_path)
    pipeline  = build_pipeline(n_estimators=100, contamination=0.1, random_state=42)
    pipeline  = train_pipeline(pipeline, X)
    if y is not None:
        evaluate_pipeline(pipeline, X, y)
    show_score_distribution(pipeline, X)
    save_pipeline(pipeline)
    return pipeline


# ===========================================================================
# ENTRY POINT
# ===========================================================================

if __name__ == "__main__":
    trained_pipeline = run_pipeline(DATA_PATH)

    normal_input = {
        "distance_jump_km"       : 0.5,
        "time_delta_sec"         : 300.0,
        "speed_kmph"             : 6.0,
        "ip_subnet_count"        : 1,
        "device_uniqueness_score": 0.85,
        "geo_fence_match"        : 1,
        "distance_from_event_km" : 1.2,
        "time_of_day"            : 14,
        "burst_activity_flag"    : 0,
    }

    suspicious_input = {
        "distance_jump_km"       : 95.0,
        "time_delta_sec"         : 12.0,
        "speed_kmph"             : 285.0,
        "ip_subnet_count"        : 7,
        "device_uniqueness_score": 0.05,
        "geo_fence_match"        : 0,
        "distance_from_event_km" : 48.0,
        "time_of_day"            : 3,
        "burst_activity_flag"    : 1,
    }

    print("=" * 55)
    print("  INFERENCE SMOKE TESTS")
    print("=" * 55)
    for label, inp in [("Normal record", normal_input), ("Suspicious record", suspicious_input)]:
        result = detect_anomaly(inp, pipeline=trained_pipeline, threshold=DEFAULT_THRESHOLD)
        print(f"\n  [{label}]")
        print(f"    Anomaly score : {result['anomaly_score']:.4f}")
        print(f"    Raw IF score  : {result['raw_score']:.4f}")
        print(f"    Decision      : {result['decision'].upper()}")
        print(f"    Threshold     : {result['threshold_used']}")
    print()
