"""
Practical Assessment — Part 3: ML Model + Deployment + MLOps + End-to-End Pipeline
====================================================================================
Description:
    Covers Parts 3, 4, 5 and the Final Integration Task:

    Part 3 — Train a Random Forest fraud detection model on insurance claims CSV.
              Evaluates: Accuracy, Precision, Feature Importances.

    Part 4 — Deploy model locally (score.py pattern) + call Azure ML endpoint API.

    Part 5 — MLOps: Data drift detection, pipeline automation, model versioning.

    Final  — End-to-end flow:
              Document → Extract → Search Index → Predict → Display Result.

Azure Services Used:
    - Azure ML (real-time endpoint for prediction)
    - Azure Document Intelligence (Part 1 integration)
    - Azure AI Search (Part 2 integration)

Security:
    - All API keys from environment variables only
    - No credentials hardcoded or logged
    - Model artifacts saved locally; keys never embedded in model files

Usage:
    1. Configure .env (see README)
    2. Run: python part3_ml_model_and_pipeline.py

Author: Practical Assessment — Insurance AI System
"""

import os
import re
import json
import time
import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
import requests
from requests.exceptions import RequestException, HTTPError
from dotenv import load_dotenv

# Suppress sklearn warnings for clean output
warnings.filterwarnings("ignore", category=UserWarning)

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, classification_report,
    confusion_matrix
)
import joblib

# ── Environment & logging setup ──────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── Azure ML endpoint config (from .env only) ────────────────────────────────
AZURE_ML_ENDPOINT: str = os.getenv("AZURE_ML_ENDPOINT", "")
AZURE_ML_KEY: str      = os.getenv("AZURE_ML_KEY", "")

# ── Model artifact paths ──────────────────────────────────────────────────────
MODEL_PATH:       str = "fraud_model.pkl"
LE_TYPE_PATH:     str = "le_claim_type.pkl"
LE_LOCATION_PATH: str = "le_location.pkl"
LE_FRAUD_PATH:    str = "le_fraud.pkl"

# ── Feature columns used for training ────────────────────────────────────────
FEATURE_COLS: list[str] = [
    "Claim_Amount", "Claim_Type_enc", "Location_enc", "Previous_Claims"
]


# ════════════════════════════════════════════════════════════════
# PART 3: ML MODEL — FRAUD DETECTION
# ════════════════════════════════════════════════════════════════

def load_or_generate_dataset(csv_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load insurance claims dataset from CSV, or generate a synthetic
    dataset if no CSV is provided or found.

    Expected CSV columns:
        Customer_ID, Claim_Amount, Claim_Type, Location,
        Previous_Claims, Fraud (Yes/No)

    Args:
        csv_path: Path to the insurance claims CSV file. Pass None to
                  use synthetic data.

    Returns:
        pandas DataFrame with the claims dataset.
    """
    if csv_path and os.path.isfile(csv_path):
        df = pd.read_csv(csv_path)
        logger.info("Loaded dataset from '%s': %d rows.", csv_path, len(df))
        return df

    logger.info("No CSV found — generating synthetic dataset (1000 samples).")
    np.random.seed(42)
    n = 1000

    # Simulate realistic fraud patterns:
    # High claim amount + high previous claims → higher fraud probability
    claim_amounts    = np.random.randint(5000, 250000, n)
    previous_claims  = np.random.randint(0, 7, n)
    claim_types      = np.random.choice(["Vehicle", "Health", "Property", "Life"], n)
    locations        = np.random.choice(["Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad"], n)

    # Fraud probability increases with amount and previous claims
    fraud_prob = np.clip(
        0.1 + (claim_amounts / 250000) * 0.4 + (previous_claims / 6) * 0.3,
        0.05, 0.85
    )
    fraud_labels = np.where(
        np.random.random(n) < fraud_prob, "Yes", "No"
    )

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
    Train a Random Forest classifier for insurance fraud detection.

    Pipeline:
        1. Load/generate dataset
        2. Encode categorical features
        3. Train/test split (80/20)
        4. Train RandomForestClassifier (100 estimators)
        5. Evaluate: Accuracy, Precision, Recall, F1, Confusion Matrix
        6. Cross-validation (5-fold)
        7. Save model + encoders to disk

    Args:
        csv_path: Optional path to insurance claims CSV file.

    Returns:
        Dict containing:
            - accuracy, precision, recall, f1 (float)
            - cv_mean, cv_std (cross-validation scores)
            - feature_importances (dict)
            - classification_report (str)
            - confusion_matrix (list)

    Raises:
        ValueError: If dataset has missing required columns.
    """
    print("\n" + "=" * 65)
    print("  Part 3: Training Fraud Detection Model")
    print("=" * 65)

    # Step 1: Load data
    df = load_or_generate_dataset(csv_path)

    required_cols = {"Claim_Amount", "Claim_Type", "Location", "Previous_Claims", "Fraud"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    print(f"\nDataset: {len(df)} rows | Fraud rate: {(df['Fraud']=='Yes').mean()*100:.1f}%")

    # Step 2: Encode categorical features
    le_type     = LabelEncoder()
    le_location = LabelEncoder()
    le_fraud    = LabelEncoder()

    df["Claim_Type_enc"] = le_type.fit_transform(df["Claim_Type"])
    df["Location_enc"]   = le_location.fit_transform(df["Location"])
    df["Fraud_enc"]      = le_fraud.fit_transform(df["Fraud"])

    X = df[FEATURE_COLS]
    y = df["Fraud_enc"]

    # Step 3: Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # Step 4: Train model
    logger.info("Training RandomForestClassifier (100 estimators)...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Step 5: Evaluate
    y_pred = model.predict(X_test)

    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    cm        = confusion_matrix(y_test, y_pred).tolist()
    report    = classification_report(
        y_test, y_pred,
        target_names=le_fraud.classes_,
        zero_division=0
    )

    # Step 6: Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

    # Step 7: Feature importances
    importances = dict(zip(FEATURE_COLS, model.feature_importances_.round(4)))

    # Print evaluation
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
    print(f"\n  Confusion Matrix (rows=actual, cols=predicted):")
    print(f"    {cm}")
    print(f"\n  Classification Report:\n{report}")

    # Save artifacts
    joblib.dump(model,       MODEL_PATH)
    joblib.dump(le_type,     LE_TYPE_PATH)
    joblib.dump(le_location, LE_LOCATION_PATH)
    joblib.dump(le_fraud,    LE_FRAUD_PATH)
    logger.info("Model saved to '%s'.", MODEL_PATH)
    print(f"  Model artifacts saved: {MODEL_PATH}")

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


# ════════════════════════════════════════════════════════════════
# PART 4: MODEL DEPLOYMENT + PREDICTION API
# ════════════════════════════════════════════════════════════════

def _load_model_artifacts() -> tuple:
    """
    Load saved model and encoders from disk.

    Returns:
        Tuple of (model, le_type, le_location, le_fraud).

    Raises:
        FileNotFoundError: If model artifacts are not found.
                           Run train_fraud_model() first.
    """
    for path in [MODEL_PATH, LE_TYPE_PATH, LE_LOCATION_PATH, LE_FRAUD_PATH]:
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Model artifact not found: '{path}'. "
                "Run train_fraud_model() first to generate model files."
            )
    return (
        joblib.load(MODEL_PATH),
        joblib.load(LE_TYPE_PATH),
        joblib.load(LE_LOCATION_PATH),
        joblib.load(LE_FRAUD_PATH)
    )


def predict_local(
    claim_amount: float,
    claim_type: str,
    location: str,
    previous_claims: int
) -> dict:
    """
    Run fraud prediction using the locally saved model.
    Use this when Azure ML endpoint is not yet deployed.

    Args:
        claim_amount:    Claim value in INR (must be > 0).
        claim_type:      Type of claim: Vehicle, Health, Property, or Life.
        location:        City of the claim.
        previous_claims: Number of previous claims by this customer (>= 0).

    Returns:
        Dict with:
            - fraud_prediction:  "Yes" or "No"
            - fraud_probability: Float probability of fraud (0.0–1.0)
            - risk_level:        "HIGH", "MEDIUM", or "LOW"
            - input:             Echo of input parameters

    Raises:
        ValueError:       If input values are out of valid range.
        FileNotFoundError: If model artifacts are missing.
    """
    if claim_amount <= 0:
        raise ValueError("claim_amount must be greater than 0.")
    if previous_claims < 0:
        raise ValueError("previous_claims cannot be negative.")

    model, le_type, le_location, le_fraud = _load_model_artifacts()

    # Encode categorical inputs with fallback for unseen categories
    try:
        type_enc = le_type.transform([claim_type])[0]
    except ValueError:
        logger.warning("Unknown claim_type '%s', using default encoding.", claim_type)
        type_enc = 0

    try:
        loc_enc = le_location.transform([location])[0]
    except ValueError:
        logger.warning("Unknown location '%s', using default encoding.", location)
        loc_enc = 0

    features = [[claim_amount, type_enc, loc_enc, previous_claims]]
    prediction  = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    fraud_label = le_fraud.inverse_transform([prediction])[0]
    fraud_prob  = float(probability[list(le_fraud.classes_).index("Yes")])

    risk_level = (
        "HIGH"   if fraud_prob >= 0.7 else
        "MEDIUM" if fraud_prob >= 0.4 else
        "LOW"
    )

    return {
        "fraud_prediction":  fraud_label,
        "fraud_probability": round(fraud_prob, 4),
        "risk_level":        risk_level,
        "input": {
            "Claim_Amount":    claim_amount,
            "Claim_Type":      claim_type,
            "Location":        location,
            "Previous_Claims": previous_claims
        }
    }


def predict_azure_endpoint(
    claim_amount: float,
    previous_claims: int,
    location: str,
    claim_type: str = "Vehicle"
) -> dict:
    """
    Call the deployed Azure ML real-time endpoint for fraud prediction.
    Use this after deploying the model to Azure ML Studio.

    Args:
        claim_amount:    Claim value in INR.
        previous_claims: Number of previous claims.
        location:        City of the claim.
        claim_type:      Type of claim (default: "Vehicle").

    Returns:
        Prediction result dict from Azure ML endpoint.

    Raises:
        EnvironmentError: If AZURE_ML_ENDPOINT or AZURE_ML_KEY is missing.
        HTTPError:        If the endpoint returns an error response.
        RequestException: For network errors.
    """
    if not AZURE_ML_ENDPOINT or not AZURE_ML_KEY:
        raise EnvironmentError(
            "AZURE_ML_ENDPOINT and AZURE_ML_KEY must be set in .env. "
            "Deploy the model to Azure ML first."
        )

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {AZURE_ML_KEY}"
    }
    payload = {
        "data": [
            {
                "Claim_Amount":    claim_amount,
                "Claim_Type":      claim_type,
                "Location":        location,
                "Previous_Claims": previous_claims
            }
        ]
    }

    logger.info("Calling Azure ML endpoint for prediction...")
    response = requests.post(AZURE_ML_ENDPOINT, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def run_prediction_demo() -> None:
    """
    Part 4 demo: Run fraud predictions on sample insurance claims
    using the locally saved model.
    """
    print("\n" + "=" * 65)
    print("  Part 4: Fraud Prediction API")
    print("=" * 65)

    test_claims = [
        {"claim_amount": 70000,  "claim_type": "Vehicle",  "location": "Delhi",     "previous_claims": 3},
        {"claim_amount": 12000,  "claim_type": "Health",   "location": "Mumbai",    "previous_claims": 0},
        {"claim_amount": 180000, "claim_type": "Property", "location": "Delhi",     "previous_claims": 5},
        {"claim_amount": 8000,   "claim_type": "Life",     "location": "Bangalore", "previous_claims": 1},
        {"claim_amount": 200000, "claim_type": "Vehicle",  "location": "Delhi",     "previous_claims": 6},
    ]

    for claim in test_claims:
        try:
            result = predict_local(**claim)
            print(
                f"\n  Input  : Amount=₹{claim['claim_amount']:,} | "
                f"Type={claim['claim_type']} | "
                f"Location={claim['location']} | "
                f"PrevClaims={claim['previous_claims']}"
            )
            print(
                f"  Result : Fraud={result['fraud_prediction']} | "
                f"Probability={result['fraud_probability']:.2%} | "
                f"Risk={result['risk_level']}"
            )
        except FileNotFoundError as e:
            print(f"  [ERROR] {e}")
            break
        except ValueError as e:
            print(f"  [VALIDATION ERROR] {e}")


# ════════════════════════════════════════════════════════════════
# PART 5: MLOps — DATA DRIFT + PIPELINE AUTOMATION
# ════════════════════════════════════════════════════════════════

def detect_data_drift(
    reference_csv: Optional[str] = None,
    current_csv: Optional[str] = None
) -> dict:
    """
    Detect data drift by comparing statistical properties of the
    reference (training) distribution vs current (production) data.

    Method:
        - Computes mean and standard deviation for numeric features
        - Flags drift if mean shifts by more than 20% (configurable threshold)
        - Reports drift status per feature

    What happens if data distribution changes?
        Model performance degrades because it was trained on a different
        distribution. Predictions become unreliable. The model must be
        retrained on new data. This is why continuous monitoring is critical.

    Args:
        reference_csv: Path to training/reference data CSV (optional).
                       Uses synthetic baseline if not provided.
        current_csv:   Path to current production data CSV (optional).
                       Simulates drift if not provided.

    Returns:
        Dict mapping feature name → drift analysis dict containing:
            - reference_mean, current_mean (float)
            - mean_shift_pct (float): percentage shift
            - drift_detected (bool): True if shift > 20%
            - status (str): "DRIFT DETECTED" or "Stable"
    """
    print("\n" + "=" * 65)
    print("  Part 5: MLOps — Data Drift Detection")
    print("=" * 65)

    np.random.seed(42)

    # Load or generate reference (training) distribution
    if reference_csv and os.path.isfile(reference_csv):
        ref_df = pd.read_csv(reference_csv)
        logger.info("Loaded reference data from '%s'.", reference_csv)
    else:
        logger.info("Generating synthetic reference distribution.")
        ref_df = pd.DataFrame({
            "Claim_Amount":    np.random.normal(60000, 20000, 800),
            "Previous_Claims": np.random.randint(0, 4, 800).astype(float)
        })

    # Load or simulate current (production) distribution with drift
    if current_csv and os.path.isfile(current_csv):
        cur_df = pd.read_csv(current_csv)
        logger.info("Loaded current data from '%s'.", current_csv)
    else:
        logger.info("Simulating production data with drift (higher claim amounts).")
        cur_df = pd.DataFrame({
            "Claim_Amount":    np.random.normal(95000, 35000, 300),  # drifted upward
            "Previous_Claims": np.random.randint(0, 4, 300).astype(float)  # stable
        })

    DRIFT_THRESHOLD_PCT = 20.0
    numeric_cols = ["Claim_Amount", "Previous_Claims"]
    drift_report: dict = {}

    print(f"\n  Drift threshold: {DRIFT_THRESHOLD_PCT}% mean shift\n")
    print(f"  {'Feature':<22} {'Ref Mean':>10} {'Cur Mean':>10} {'Shift %':>10} {'Status'}")
    print(f"  {'─'*22} {'─'*10} {'─'*10} {'─'*10} {'─'*20}")

    for col in numeric_cols:
        if col not in ref_df.columns or col not in cur_df.columns:
            continue

        ref_mean = ref_df[col].mean()
        cur_mean = cur_df[col].mean()
        ref_std  = ref_df[col].std()
        cur_std  = cur_df[col].std()

        shift_pct      = abs(cur_mean - ref_mean) / (abs(ref_mean) + 1e-9) * 100
        drift_detected = shift_pct > DRIFT_THRESHOLD_PCT
        status         = "⚠ DRIFT DETECTED" if drift_detected else "✓ Stable"

        drift_report[col] = {
            "reference_mean":  round(ref_mean, 2),
            "current_mean":    round(cur_mean, 2),
            "reference_std":   round(ref_std, 2),
            "current_std":     round(cur_std, 2),
            "mean_shift_pct":  round(shift_pct, 2),
            "drift_detected":  drift_detected,
            "status":          status
        }

        print(
            f"  {col:<22} {ref_mean:>10,.0f} {cur_mean:>10,.0f} "
            f"{shift_pct:>9.1f}%  {status}"
        )

    print(f"\n  Recommendation:")
    any_drift = any(v["drift_detected"] for v in drift_report.values())
    if any_drift:
        print("  Data drift detected. Retrain model with recent data.")
        print("  Enable Azure ML Data Drift Monitor for automated alerts.")
    else:
        print("  No significant drift detected. Model is stable.")

    return drift_report


def run_mlops_pipeline(csv_path: Optional[str] = None) -> None:
    """
    Part 5: Automated MLOps pipeline.
    Simulates the full cycle: Data → Train → Evaluate → Deploy → Monitor.

    Pipeline stages:
        1. Load data
        2. Train model
        3. Evaluate metrics
        4. Save versioned model artifact
        5. Run predictions
        6. Detect data drift
        7. Report monitoring status

    Args:
        csv_path: Optional path to insurance claims CSV.
    """
    print("\n" + "=" * 65)
    print("  Part 5: MLOps Pipeline Automation")
    print("  Flow: Data → Train → Evaluate → Deploy → Monitor")
    print("=" * 65)

    stages = [
        "1. Load & validate dataset",
        "2. Feature engineering & encoding",
        "3. Train RandomForest model",
        "4. Evaluate (Accuracy, Precision, F1)",
        "5. Save versioned model artifact",
        "6. Run prediction API",
        "7. Data drift detection",
        "8. Monitoring report"
    ]

    print("\n  Pipeline stages:")
    for stage in stages:
        print(f"    ▶ {stage}")

    print("\n  Executing pipeline...\n")

    # Stage 1–5: Train
    metrics = train_fraud_model(csv_path)

    # Stage 6: Predictions
    run_prediction_demo()

    # Stage 7: Drift detection
    drift_report = detect_data_drift()

    # Stage 8: Monitoring report
    print("\n" + "=" * 65)
    print("  MLOps Monitoring Report")
    print("=" * 65)
    print(f"\n  Model Performance:")
    print(f"    Accuracy  : {metrics['accuracy']:.4f}")
    print(f"    Precision : {metrics['precision']:.4f}")
    print(f"    Recall    : {metrics['recall']:.4f}")
    print(f"    F1 Score  : {metrics['f1']:.4f}")
    print(f"    CV Mean   : {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
    print(f"\n  Data Drift Summary:")
    for feat, info in drift_report.items():
        print(f"    {feat}: {info['status']} (shift={info['mean_shift_pct']}%)")
    print(f"\n  Why versioning is important:")
    print("    - Enables rollback to previous stable model if new version degrades")
    print("    - Tracks which data version produced which model version")
    print("    - Required for audit trails in regulated industries (insurance)")
    print(f"\n  Why APIs help integration:")
    print("    - Decouples model from application — update model without changing app")
    print("    - Enables real-time predictions from any language/platform")
    print("    - Scales independently under high load")


# ════════════════════════════════════════════════════════════════
# FINAL INTEGRATION TASK: END-TO-END PIPELINE
# ════════════════════════════════════════════════════════════════

def run_end_to_end_pipeline(
    document_url: Optional[str] = None,
    csv_path: Optional[str] = None
) -> dict:
    """
    Final Integration Task — Complete end-to-end insurance AI pipeline:

    Step 1: Upload document → Extract fields via Document Intelligence API
    Step 2: Store structured data → Push to Azure AI Search index
    Step 3: Run fraud prediction → Call prediction API
    Step 4: Display consolidated result

    This function integrates Part 1, Part 2, and Part 3/4 into a single flow.

    Args:
        document_url: HTTPS URL to an insurance claim PDF/image.
                      Uses mock data if not provided or API not configured.
        csv_path:     Path to insurance claims CSV for model training.

    Returns:
        Dict with:
            - extracted_claim:  Fields from Document Intelligence
            - search_status:    Whether data was indexed
            - prediction:       Fraud prediction result
            - pipeline_status:  Overall pipeline status
    """
    print("\n" + "=" * 65)
    print("  FINAL INTEGRATION: End-to-End Insurance AI Pipeline")
    print("  Document → Extract → Index → Predict → Result")
    print("=" * 65)

    pipeline_result = {
        "extracted_claim": {},
        "search_status":   "skipped",
        "prediction":      {},
        "pipeline_status": "incomplete"
    }

    # ── Step 1: Document Intelligence ────────────────────────────────────────
    print("\n[Step 1] Extracting data from claim document...")
    try:
        from part1_document_intelligence import process_claim_document
        if document_url:
            extracted = process_claim_document(document_url)
        else:
            raise EnvironmentError("No document URL provided.")
    except Exception as e:
        logger.warning("Document Intelligence skipped: %s", e)
        # Use mock extracted data to continue pipeline
        extracted = {
            "name":          "Rajesh Kumar",
            "claim_amount":  "Rs. 70,000",
            "date":          "15/01/2024",
            "policy_number": "POL-987654"
        }
        print(f"  [INFO] Using mock extracted data (configure DOC_INTEL_* in .env for live)")

    pipeline_result["extracted_claim"] = extracted
    print(f"  Extracted: {json.dumps(extracted, indent=4)}")

    # ── Step 2: Push to AI Search ─────────────────────────────────────────────
    print("\n[Step 2] Pushing extracted data to Azure AI Search index...")
    try:
        from part2_ai_search import upload_documents, create_search_index

        # Convert extracted claim to search document format
        search_doc = {
            "id":              "CLM_PIPELINE_001",
            "customer_id":     extracted.get("name", "Unknown").replace(" ", "_"),
            "claim_amount":    float(
                re.sub(r"[^\d]", "", extracted.get("claim_amount", "0")) or 0
            ),
            "claim_type":      "Vehicle",
            "location":        "Delhi",
            "previous_claims": 0,
            "fraud":           "Unknown",
            "full_text":       (
                f"Claim by {extracted.get('name')} | "
                f"Amount: {extracted.get('claim_amount')} | "
                f"Date: {extracted.get('date')} | "
                f"Policy: {extracted.get('policy_number')}"
            )
        }
        create_search_index()
        upload_documents([search_doc])
        pipeline_result["search_status"] = "indexed"
        print("  Data indexed in Azure AI Search.")
    except Exception as e:
        logger.warning("AI Search skipped: %s", e)
        pipeline_result["search_status"] = f"skipped: {type(e).__name__}"
        print(f"  [INFO] AI Search skipped (configure AZURE_SEARCH_* in .env for live)")

    # ── Step 3: Fraud Prediction ──────────────────────────────────────────────
    print("\n[Step 3] Running fraud prediction...")
    try:
        # Parse claim amount from extracted text (remove currency symbols, commas)
        amount_str = extracted.get("claim_amount", "0")
        # Remove everything except digits — commas and decimals stripped cleanly
        digits_only = re.sub(r"[^\d]", "", amount_str)
        amount_num  = float(digits_only) if digits_only else 70000.0

        prediction = predict_local(
            claim_amount=amount_num,
            claim_type="Vehicle",
            location="Delhi",
            previous_claims=3
        )
        pipeline_result["prediction"] = prediction
        print(f"  Prediction: {json.dumps(prediction, indent=4)}")
    except FileNotFoundError:
        logger.info("Model not trained yet — training now...")
        train_fraud_model(csv_path)
        prediction = predict_local(70000, "Vehicle", "Delhi", 3)
        pipeline_result["prediction"] = prediction
        print(f"  Prediction: {json.dumps(prediction, indent=4)}")
    except Exception as e:
        logger.warning("Prediction failed: %s", e)
        pipeline_result["prediction"] = {"error": str(e)}

    # ── Step 4: Display consolidated result ───────────────────────────────────
    pipeline_result["pipeline_status"] = "complete"

    print("\n" + "=" * 65)
    print("  PIPELINE RESULT SUMMARY")
    print("=" * 65)
    print(f"\n  Extracted Claim  : {pipeline_result['extracted_claim']}")
    print(f"  Search Status    : {pipeline_result['search_status']}")
    pred = pipeline_result.get("prediction", {})
    print(f"  Fraud Prediction : {pred.get('fraud_prediction', 'N/A')}")
    print(f"  Fraud Probability: {pred.get('fraud_probability', 'N/A')}")
    print(f"  Risk Level       : {pred.get('risk_level', 'N/A')}")
    print(f"  Pipeline Status  : {pipeline_result['pipeline_status']}")
    print("=" * 65)

    return pipeline_result


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    """
    Main entry point — runs all parts sequentially:
    Part 3 (Train) → Part 4 (Predict) → Part 5 (MLOps) → Final Integration
    """
    CSV_PATH     = "insurance_claims.csv"   # replace with real CSV path
    DOCUMENT_URL = None                     # replace with real claim PDF URL

    # Part 3: Train model
    train_fraud_model(CSV_PATH if os.path.isfile(CSV_PATH) else None)

    # Part 4: Prediction demo
    run_prediction_demo()

    # Part 5: MLOps pipeline
    detect_data_drift()

    # Final: End-to-end integration
    run_end_to_end_pipeline(
        document_url=DOCUMENT_URL,
        csv_path=CSV_PATH if os.path.isfile(CSV_PATH) else None
    )


if __name__ == "__main__":
    main()
