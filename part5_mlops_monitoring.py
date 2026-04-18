"""
Practical Assessment — Part 5: MLOps + Model Monitoring
=========================================================
Description:
    Implements MLOps practices for the insurance fraud detection model:

    Task 5 — Model Monitoring:
        - Data drift detection (statistical comparison of training vs production)
        - Flags features with >20% mean shift
        - Answers: What happens if data distribution changes?

    Task 6 — Pipeline Automation:
        - Automated pipeline: Data → Train → Evaluate → Deploy
        - Monitoring report with performance metrics and drift summary

Azure Service Used:
    - Azure ML Data Drift Monitor (enable in Azure ML Studio)
    - Azure ML Pipelines (automate training + deployment)

Security:
    - No API keys required for local drift detection
    - All Azure credentials loaded from environment only

Usage:
    Run: python part5_mlops_monitoring.py

Author: Practical Assessment — Insurance AI System
"""

import os
import logging
from typing import Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv

# ── Environment & logging ────────────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── Drift detection threshold ─────────────────────────────────────────────────
DRIFT_THRESHOLD_PCT: float = 20.0


def detect_data_drift(
    reference_csv: Optional[str] = None,
    current_csv: Optional[str] = None
) -> dict:
    """
    Detect data drift by comparing statistical properties of reference
    (training) data vs current (production) data.

    Method:
        Computes mean shift percentage per numeric feature.
        Flags drift if shift exceeds DRIFT_THRESHOLD_PCT (default 20%).

    What happens if data distribution changes?
        The model was trained on a specific distribution. When production
        data shifts significantly, predictions become unreliable because
        the model has never seen this pattern. This is called data drift.
        The model must be retrained on updated data to restore accuracy.

    Args:
        reference_csv: Path to training/reference CSV (optional).
                       Uses synthetic baseline if not provided.
        current_csv:   Path to current production CSV (optional).
                       Simulates drift if not provided.

    Returns:
        Dict mapping feature → {reference_mean, current_mean,
        mean_shift_pct, drift_detected, status}.

    """
    print("\n" + "=" * 65)
    print("  Part 5 — Task 5: Data Drift Detection")
    print("=" * 65)

    np.random.seed(42)

    if reference_csv and os.path.isfile(reference_csv):
        ref_df = pd.read_csv(reference_csv)
        logger.info("Loaded reference data: '%s'", reference_csv)
    else:
        logger.info("Generating synthetic reference (training) distribution.")
        ref_df = pd.DataFrame({
            "Claim_Amount":    np.random.normal(60000, 20000, 800),
            "Previous_Claims": np.random.randint(0, 4, 800).astype(float)
        })

    if current_csv and os.path.isfile(current_csv):
        cur_df = pd.read_csv(current_csv)
        logger.info("Loaded current production data: '%s'", current_csv)
    else:
        logger.info("Simulating production data with drift (higher claim amounts).")
        cur_df = pd.DataFrame({
            "Claim_Amount":    np.random.normal(95000, 35000, 300),  # drifted
            "Previous_Claims": np.random.randint(0, 4, 300).astype(float)  # stable
        })

    numeric_cols = ["Claim_Amount", "Previous_Claims"]
    drift_report: dict = {}

    print(f"\n  Drift threshold : {DRIFT_THRESHOLD_PCT}% mean shift")
    print(f"\n  {'Feature':<22} {'Ref Mean':>10} {'Cur Mean':>10} {'Shift %':>10}  Status")
    print(f"  {'─'*22} {'─'*10} {'─'*10} {'─'*10}  {'─'*20}")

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
            "reference_mean": round(ref_mean, 2),
            "current_mean":   round(cur_mean, 2),
            "reference_std":  round(ref_std, 2),
            "current_std":    round(cur_std, 2),
            "mean_shift_pct": round(shift_pct, 2),
            "drift_detected": drift_detected,
            "status":         status
        }

        print(
            f"  {col:<22} {ref_mean:>10,.0f} {cur_mean:>10,.0f} "
            f"{shift_pct:>9.1f}%  {status}"
        )

    any_drift = any(v["drift_detected"] for v in drift_report.values())
    print(f"\n  Recommendation:")
    if any_drift:
        print("  ⚠ Data drift detected. Actions required:")
        print("    1. Retrain model with recent production data")
        print("    2. Enable Azure ML Data Drift Monitor for automated alerts")
        print("    3. Set up retraining pipeline trigger on drift threshold breach")
    else:
        print("  ✓ No significant drift. Model distribution is stable.")

    return drift_report


def run_mlops_pipeline(csv_path: Optional[str] = None) -> None:
    """
    Task 6 — Automated MLOps Pipeline.
    Simulates the full cycle: Data → Train → Evaluate → Deploy → Monitor.

    Pipeline stages:
        1. Load & validate dataset
        2. Feature engineering & encoding
        3. Train RandomForest model
        4. Evaluate (Accuracy, Precision, F1)
        5. Save versioned model artifact
        6. Run prediction API
        7. Data drift detection
        8. Monitoring report

    Args:
        csv_path: Optional path to insurance claims CSV.
    """
    from part3_ml_training import train_fraud_model
    from part4_model_deployment import predict_local

    print("\n" + "=" * 65)
    print("  Part 5 — Task 6: MLOps Pipeline Automation")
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
    for s in stages:
        print(f"    ▶ {s}")
    print("\n  Executing...\n")

    # Stages 1–5: Train
    metrics = train_fraud_model(csv_path)

    # Stage 6: Sample predictions
    print("\n" + "─" * 65)
    print("  Stage 6: Sample Predictions")
    print("─" * 65)
    sample = {"claim_amount": 70000, "claim_type": "Vehicle", "location": "Delhi", "previous_claims": 3}
    try:
        pred = predict_local(**sample)
        print(f"  Sample → Fraud={pred['fraud_prediction']} | Risk={pred['risk_level']}")
    except FileNotFoundError as e:
        print(f"  [ERROR] {e}")

    # Stage 7: Drift detection
    drift_report = detect_data_drift()

    # Stage 8: Monitoring report
    print("\n" + "=" * 65)
    print("  Stage 8: MLOps Monitoring Report")
    print("=" * 65)
    print(f"\n  Model Performance:")
    print(f"    Accuracy  : {metrics['accuracy']:.4f}")
    print(f"    Precision : {metrics['precision']:.4f}")
    print(f"    Recall    : {metrics['recall']:.4f}")
    print(f"    F1 Score  : {metrics['f1']:.4f}")
    print(f"    CV Mean   : {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
    print(f"\n  Drift Summary:")
    for feat, info in drift_report.items():
        print(f"    {feat}: {info['status']} (shift={info['mean_shift_pct']}%)")
    print(f"\n  Why versioning is important:")
    print("    - Rollback to stable model if new version degrades")
    print("    - Tracks data version → model version lineage")
    print("    - Audit trail required in regulated industries (insurance)")
    print(f"\n  Why APIs help integration:")
    print("    - Decouples model from application")
    print("    - Any language/platform can call the prediction API")
    print("    - Scales independently under high load")
    print("=" * 65)


def main() -> None:
    """Entry point for Part 5: drift detection + MLOps pipeline."""
    CSV_PATH = "insurance_claims.csv"

    # Task 5: Drift detection only
    detect_data_drift()

    # Task 6: Full pipeline
    run_mlops_pipeline(CSV_PATH if os.path.isfile(CSV_PATH) else None)


if __name__ == "__main__":
    main()
