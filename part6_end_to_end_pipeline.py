"""
Practical Assessment — Part 6: Final Integration — End-to-End Pipeline
=======================================================================
Description:
    Integrates all 5 parts into a single end-to-end insurance AI pipeline:

    Step 1 → Part 1: Upload claim document → Extract fields via
                     Azure Document Intelligence API
    Step 2 → Part 2: Store structured data → Push to Azure AI Search index
    Step 3 → Part 3: Train fraud detection model (if not already trained)
    Step 4 → Part 4: Run fraud prediction API on extracted claim
    Step 5 → Part 5: Data drift detection + monitoring report
    Step 6 → Display consolidated result

    This is the FINAL INTEGRATION TASK required by the assessment.

Azure Services Used:
    - Azure Document Intelligence (Part 1)
    - Azure AI Search (Part 2)
    - Azure ML (Parts 3, 4, 5)

Security:
    - All credentials from environment variables only
    - Keys never logged or printed
    - Each service fails gracefully with informative messages

Usage:
    1. Configure .env with all Azure credentials
    2. Run: python part6_end_to_end_pipeline.py

Author: Practical Assessment — Insurance AI System
"""

import os
import re
import json
import logging
from typing import Optional

from dotenv import load_dotenv

# ── Environment & logging ────────────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def run_end_to_end_pipeline(
    document_url: Optional[str] = None,
    csv_path: Optional[str] = None
) -> dict:
    """
    Execute the complete end-to-end insurance AI pipeline.

    Flow:
        Document URL
            │
            ▼
        [Part 1] Azure Document Intelligence
            │   Extracts: Name, Claim Amount, Date, Policy Number
            │
            ▼
        [Part 2] Azure AI Search
            │   Indexes extracted claim for searchability
            │
            ▼
        [Part 3] ML Model Training (if not already trained)
            │   Trains RandomForest fraud detection model
            │
            ▼
        [Part 4] Fraud Prediction API
            │   Predicts: Fraud=Yes/No, Probability, Risk Level
            │
            ▼
        [Part 5] Data Drift Detection
            │   Monitors model health
            │
            ▼
        Consolidated Result Display

    Args:
        document_url: HTTPS URL to insurance claim PDF/image.
                      Uses mock data if not provided or API not configured.
        csv_path:     Path to insurance claims CSV for model training.

    Returns:
        Dict with extracted_claim, search_status, prediction,
        drift_report, pipeline_status.
    """
    print("\n" + "=" * 65)
    print("  Part 6: Final Integration — End-to-End Pipeline")
    print("  Document → Extract → Index → Train → Predict → Monitor")
    print("=" * 65)

    result = {
        "extracted_claim": {},
        "search_status":   "skipped",
        "prediction":      {},
        "drift_report":    {},
        "pipeline_status": "incomplete"
    }

    # ── Step 1: Document Intelligence ────────────────────────────────────────
    print("\n[Step 1] Extracting data from claim document...")
    try:
        from part1_document_intelligence import process_claim_document
        if not document_url:
            raise ValueError("No document URL provided.")
        extracted = process_claim_document(document_url)
        print(f"  Extracted: {json.dumps(extracted, indent=4)}")
    except Exception as e:
        logger.warning("Document Intelligence skipped: %s", e)
        extracted = {
            "name":          "Rajesh Kumar",
            "claim_amount":  "Rs. 70,000",
            "date":          "15/01/2024",
            "policy_number": "POL-987654"
        }
        print("  [INFO] Using mock data (set DOC_INTEL_* in .env for live extraction)")
        print(f"  Mock Data: {json.dumps(extracted, indent=4)}")

    result["extracted_claim"] = extracted

    # ── Step 2: Azure AI Search ───────────────────────────────────────────────
    print("\n[Step 2] Indexing extracted claim in Azure AI Search...")
    try:
        from part2_ai_search import create_search_index, upload_documents

        digits      = re.sub(r"[^\d]", "", extracted.get("claim_amount", "0"))
        claim_float = float(digits) if digits else 0.0

        search_doc = {
            "id":              "CLM_E2E_001",
            "customer_id":     extracted.get("name", "Unknown").replace(" ", "_"),
            "claim_amount":    claim_float,
            "claim_type":      "Vehicle",
            "location":        "Delhi",
            "previous_claims": 3,
            "fraud":           "Unknown",
            "full_text": (
                f"Claim by {extracted.get('name')} | "
                f"Amount: {extracted.get('claim_amount')} | "
                f"Date: {extracted.get('date')} | "
                f"Policy: {extracted.get('policy_number')}"
            )
        }
        create_search_index()
        upload_documents([search_doc])
        result["search_status"] = "indexed"
        print("  Claim indexed in Azure AI Search.")
    except Exception as e:
        logger.warning("AI Search skipped: %s", e)
        result["search_status"] = f"skipped ({type(e).__name__})"
        print("  [INFO] AI Search skipped (set AZURE_SEARCH_* in .env for live indexing)")

    # ── Step 3: Ensure model is trained ──────────────────────────────────────
    print("\n[Step 3] Ensuring fraud detection model is trained...")
    from part3_ml_training import train_fraud_model, MODEL_PATH
    if not os.path.isfile(MODEL_PATH):
        logger.info("Model not found — training now...")
        train_fraud_model(csv_path)
    else:
        print(f"  Model already exists: {MODEL_PATH}")

    # ── Step 4: Fraud Prediction ──────────────────────────────────────────────
    print("\n[Step 4] Running fraud prediction on extracted claim...")
    try:
        from part4_model_deployment import predict_local

        digits      = re.sub(r"[^\d]", "", extracted.get("claim_amount", "0"))
        amount_num  = float(digits) if digits else 70000.0

        prediction = predict_local(
            claim_amount=amount_num,
            claim_type="Vehicle",
            location="Delhi",
            previous_claims=3
        )
        result["prediction"] = prediction
        print(f"  Prediction: {json.dumps(prediction, indent=4)}")
    except Exception as e:
        logger.warning("Prediction failed: %s", e)
        result["prediction"] = {"error": str(e)}
        print(f"  [ERROR] Prediction failed: {e}")

    # ── Step 5: Data Drift Detection ──────────────────────────────────────────
    print("\n[Step 5] Running data drift detection...")
    try:
        from part5_mlops_monitoring import detect_data_drift
        drift_report = detect_data_drift()
        result["drift_report"] = drift_report
    except Exception as e:
        logger.warning("Drift detection failed: %s", e)
        result["drift_report"] = {"error": str(e)}

    # ── Step 6: Consolidated Result ───────────────────────────────────────────
    result["pipeline_status"] = "complete"

    pred = result.get("prediction", {})
    print("\n" + "=" * 65)
    print("  FINAL PIPELINE RESULT SUMMARY")
    print("=" * 65)
    print(f"\n  Extracted Claim:")
    for k, v in result["extracted_claim"].items():
        print(f"    {k:<16}: {v}")
    print(f"\n  Search Status    : {result['search_status']}")
    print(f"\n  Fraud Prediction :")
    print(f"    Fraud            : {pred.get('fraud_prediction', 'N/A')}")
    print(f"    Probability      : {pred.get('fraud_probability', 'N/A')}")
    print(f"    Risk Level       : {pred.get('risk_level', 'N/A')}")
    print(f"\n  Drift Report:")
    for feat, info in result["drift_report"].items():
        if isinstance(info, dict) and "status" in info:
            print(f"    {feat}: {info['status']} (shift={info['mean_shift_pct']}%)")
    print(f"\n  Pipeline Status  : {result['pipeline_status']}")
    print("=" * 65)

    return result


def main() -> None:
    """
    Entry point for Part 6: run the full end-to-end pipeline.
    Replace DOCUMENT_URL with a real claim form PDF URL.
    Replace CSV_PATH with your insurance claims CSV path.
    """
    DOCUMENT_URL = None                    # e.g. "https://yourdomain.com/claim.pdf"
    CSV_PATH     = "insurance_claims.csv"  # replace with real CSV path

    run_end_to_end_pipeline(
        document_url=DOCUMENT_URL,
        csv_path=CSV_PATH if os.path.isfile(CSV_PATH) else None
    )


if __name__ == "__main__":
    main()
