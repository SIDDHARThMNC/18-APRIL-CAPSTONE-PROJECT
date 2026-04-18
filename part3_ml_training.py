"""
Practical Assessment — Part 3: ML Model Training (Fraud Detection)
===================================================================
Description:
    Trains a Random Forest classifier on insurance claims dataset to
    detect fraudulent claims.

    Steps:
        1. Load CSV dataset (or generate synthetic 1000-sample data)
        2. Encode categorical features (Claim_Type, Location, Fraud)
        3. Train/test split 80/20 with stratification
        4. Train RandomForestClassifier (100 estimators)
        5. Evaluate: Accuracy, Precision, Recall, F1, Confusion Matrix
        6. 5-fold Cross-Validation
        7. Feature Importances with visual bar chart
        8. Save model artifacts to disk

Dataset Columns Required:
    Customer_ID, Claim_Amount, Claim_Type, Location, Previous_Claims, Fraud

Azure Service Used:
    - Azure ML Workspace (upload CSV + run notebook/designer)

Security:
    - No API keys required for local training
    - Model artifacts saved locally; never embed credentials in .pkl files

Usage:
    Run: python part3_ml_training.py

Author: Practical Assessment — Insurance AI System
"""

import os
import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=UserWarning)

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    classification_report, confusion_matrix
)
import joblib

# ── Environment & logging ────────────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── Model artifact paths ──────────────────────────────────────────────────────
MODEL_PATH:       str = "fraud_model.pkl"
LE_TYPE_PATH:     str = "le_claim_type.pkl"
LE_LOCATION_PATH: str = "le_location.pkl"
LE_FRAUD_PATH:    str = "le_fraud.pkl"

# ── Feature columns ───────────────────────────────────────────────────────────
FEATURE_COLS: list[str] = [
    "Claim_Amount", "Claim_Type_enc", "Location_enc", "Previous_Claims"
]


def load_or_generate_dataset(csv_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load insurance claims dataset from CSV, or generate synthetic data.

    Expected CSV columns:
        Customer_ID, Claim_Amount, Claim_Type, Location,
        Previous_Claims, Fraud (Yes/No)

    Args:
        csv_path: Path to CSV file. Pass None to use synthetic data.

    Returns:
        pandas DataFrame with claims dataset.
    """
    if csv_path and os.path.isfile(csv_path):
        df = pd.read_csv(csv_path)
        logger.info("Loaded dataset: '%s' (%d rows)", csv_path, len(df))
        return df

    logger.info("No CSV found — generating synthetic dataset (1000 samples).")
    np.random.seed(42)
    n = 1000

    claim_amounts   = np.random.randint(5000, 250000, n)
    previous_claims = np.random.randint(0, 7, n)
    claim_types     = np.random.choice(["Vehicle", "Health", "Property", "Life"], n)
    locations       = np.random.choice(["Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad"], n)

    # Fraud probability increases with amount and previous claims
    fraud_prob = np.clip(
        0.1 + (claim_amounts / 250000) * 0.4 + (previous_claims / 6) * 0.3,
        0.05, 0.85
    )
    fraud_labels = np.where(np.random.random(n) < fraud_prob, "Yes", "No")

    return pd.DataFrame({
        "Customer_ID":     [f"CUST_{i:04d}" for i in range(n)],
        "Claim_Amount":    claim_amounts,
        "Claim_Type":      claim_types,
        "Location":        locations,
        "Previous_Claims": previous_claims,
        "Fraud":           fraud_labels
    })


def train_fraud_model(csv_path: Optional[str] = None) -> dict:
    """
    Full training pipeline for fraud detection model.

    Args:
        csv_path: Optional path to insurance claims CSV.

    Returns:
        Dict with accuracy, precision, recall, f1, cv_mean, cv_std,
        feature_importances, classification_report, confusion_matrix.

    Raises:
        ValueError: If dataset is missing required columns.
    """
    print("\n" + "=" * 65)
    print("  Part 3: Training Fraud Detection Model")
    print("=" * 65)

    df = load_or_generate_dataset(csv_path)

    required = {"Claim_Amount", "Claim_Type", "Location", "Previous_Claims", "Fraud"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    print(f"\nDataset : {len(df)} rows | Fraud rate: {(df['Fraud']=='Yes').mean()*100:.1f}%")

    # Encode categorical features
    le_type     = LabelEncoder()
    le_location = LabelEncoder()
    le_fraud    = LabelEncoder()

    df["Claim_Type_enc"] = le_type.fit_transform(df["Claim_Type"])
    df["Location_enc"]   = le_location.fit_transform(df["Location"])
    df["Fraud_enc"]      = le_fraud.fit_transform(df["Fraud"])

    X = df[FEATURE_COLS]
    y = df["Fraud_enc"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train   : {len(X_train)} | Test: {len(X_test)}")

    logger.info("Training RandomForestClassifier (100 estimators)...")
    model = RandomForestClassifier(
        n_estimators=100, max_depth=10,
        min_samples_split=5, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred    = model.predict(X_test)
    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    cm        = confusion_matrix(y_test, y_pred).tolist()
    report    = classification_report(y_test, y_pred, target_names=le_fraud.classes_, zero_division=0)
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    importances = dict(zip(FEATURE_COLS, model.feature_importances_.round(4)))

    print(f"\n{'─'*65}")
    print("  Model Evaluation Results")
    print(f"{'─'*65}")
    print(f"  Accuracy  : {accuracy:.4f}  ({accuracy*100:.1f}%)")
    print(f"  Precision : {precision:.4f}  ({precision*100:.1f}%)")
    print(f"  Recall    : {recall:.4f}  ({recall*100:.1f}%)")
    print(f"  F1 Score  : {f1:.4f}  ({f1*100:.1f}%)")
    print(f"\n  Cross-Validation (5-fold):")
    print(f"  Mean: {cv_scores.mean():.4f} | Std: {cv_scores.std():.4f}")
    print(f"\n  Feature Importances:")
    for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
        bar = "█" * int(imp * 40)
        print(f"    {feat:<20} {imp:.4f}  {bar}")
    print(f"\n  Confusion Matrix (rows=actual, cols=predicted):\n    {cm}")
    print(f"\n  Classification Report:\n{report}")

    joblib.dump(model,       MODEL_PATH)
    joblib.dump(le_type,     LE_TYPE_PATH)
    joblib.dump(le_location, LE_LOCATION_PATH)
    joblib.dump(le_fraud,    LE_FRAUD_PATH)
    logger.info("Model artifacts saved: %s", MODEL_PATH)
    print(f"  Artifacts saved: {MODEL_PATH}")

    return {
        "accuracy":              round(accuracy, 4),
        "precision":             round(precision, 4),
        "recall":                round(recall, 4),
        "f1":                    round(f1, 4),
        "cv_mean":               round(float(cv_scores.mean()), 4),
        "cv_std":                round(float(cv_scores.std()), 4),
        "feature_importances":   importances,
        "classification_report": report,
        "confusion_matrix":      cm
    }


def main() -> None:
    """Entry point for Part 3: train fraud detection model."""
    CSV_PATH = "insurance_claims.csv"
    try:
        train_fraud_model(CSV_PATH if os.path.isfile(CSV_PATH) else None)
    except ValueError as e:
        print(f"[VALIDATION ERROR] {e}")


if __name__ == "__main__":
    main()
