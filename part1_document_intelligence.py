"""
Practical Assessment — Part 1: Intelligent Document Processing
===============================================================
Description:
    Extracts structured data from insurance claim forms (PDF/Images)
    using Azure Document Intelligence (Form Recognizer) REST API.

    Extracts:
        - Customer Name
        - Claim Amount
        - Date
        - Policy Number

Azure Service Used:
    - Azure Document Intelligence (prebuilt-document model)
    - API Version: 2023-07-31

Security:
    - API keys loaded exclusively from environment variables
    - No credentials hardcoded anywhere in source
    - Document URLs validated (HTTPS only) before submission
    - Keys never written to logs or output

Usage:
    1. Configure .env with DOC_INTEL_ENDPOINT and DOC_INTEL_KEY
    2. Run: python part1_document_intelligence.py

Author: Practical Assessment — Insurance AI System
"""

import os
import re
import json
import time
import logging
from typing import Optional
from urllib.parse import urlparse

import requests
from requests.exceptions import RequestException, Timeout, HTTPError
from dotenv import load_dotenv

# ── Environment & logging setup ──────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── Azure Document Intelligence config (from .env only) ──────────────────────
DOC_INTEL_ENDPOINT: str = os.getenv("DOC_INTEL_ENDPOINT", "")
DOC_INTEL_KEY: str      = os.getenv("DOC_INTEL_KEY", "")
API_VERSION: str        = "2023-07-31"

# ── Polling config ────────────────────────────────────────────────────────────
POLL_INTERVAL: int = 5    # seconds between polls
MAX_POLL_WAIT: int = 120  # maximum seconds to wait


# ── Validation helpers ────────────────────────────────────────────────────────

def _validate_config() -> None:
    """
    Ensure required Azure credentials are present in environment.

    Raises:
        EnvironmentError: If DOC_INTEL_ENDPOINT or DOC_INTEL_KEY is missing.
    """
    if not DOC_INTEL_ENDPOINT or not DOC_INTEL_KEY:
        raise EnvironmentError(
            "Missing Azure credentials. Set DOC_INTEL_ENDPOINT and "
            "DOC_INTEL_KEY in your .env file."
        )


def validate_document_url(url: str) -> bool:
    """
    Validate that a document URL is a well-formed HTTPS URL.

    Args:
        url: The document URL to validate.

    Returns:
        True if valid HTTPS URL, False otherwise.

    Example:
        >>> validate_document_url("https://example.com/claim.pdf")
        True
        >>> validate_document_url("http://insecure.com/file.pdf")
        False
    """
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme == "https" and bool(parsed.netloc) and bool(parsed.path)
    except Exception:
        return False


# ── Azure Document Intelligence API ──────────────────────────────────────────

def submit_document(document_url: str) -> str:
    """
    Submit an insurance claim document URL to Azure Document Intelligence
    for asynchronous analysis using the prebuilt-document model.

    Args:
        document_url: Publicly accessible HTTPS URL to a PDF or image file.

    Returns:
        Operation-Location URL string to poll for the analysis result.

    Raises:
        EnvironmentError:  If Azure credentials are not configured.
        ValueError:        If the document URL fails validation.
        HTTPError:         If the Azure API returns a non-2xx response.
        RequestException:  For network-level errors.
    """
    _validate_config()

    if not validate_document_url(document_url):
        raise ValueError(
            f"Invalid document URL: '{document_url}'. "
            "Must be a valid HTTPS URL pointing to a PDF or image."
        )

    api_url = (
        f"{DOC_INTEL_ENDPOINT.rstrip('/')}"
        f"/formrecognizer/documentModels/prebuilt-document:analyze"
        f"?api-version={API_VERSION}"
    )
    headers = {
        "Content-Type": "application/json",
        "Ocp-Apim-Subscription-Key": DOC_INTEL_KEY
    }

    logger.info("Submitting document for analysis: %s", document_url[:60])

    response = requests.post(
        api_url,
        headers=headers,
        json={"urlSource": document_url},
        timeout=30
    )
    response.raise_for_status()

    operation_url = response.headers.get("Operation-Location", "")
    if not operation_url:
        raise ValueError(
            "Azure did not return an Operation-Location header. "
            "Check your endpoint and API version."
        )

    logger.info("Document submitted successfully. Polling for results...")
    return operation_url


def poll_analysis_result(operation_url: str) -> dict:
    """
    Poll the Azure Document Intelligence operation URL until the
    analysis succeeds, fails, or times out.

    Args:
        operation_url: The URL returned by submit_document().

    Returns:
        Full analysis result dictionary from Azure.

    Raises:
        RuntimeError:  If Azure reports the analysis as failed.
        TimeoutError:  If analysis does not complete within MAX_POLL_WAIT seconds.
        HTTPError:     If polling request returns a non-2xx response.
    """
    headers = {"Ocp-Apim-Subscription-Key": DOC_INTEL_KEY}
    elapsed = 0

    while elapsed < MAX_POLL_WAIT:
        response = requests.get(operation_url, headers=headers, timeout=30)
        response.raise_for_status()
        result = response.json()

        status = result.get("status", "unknown")
        logger.info("Analysis status: %s (%ds elapsed)", status, elapsed)

        if status == "succeeded":
            logger.info("Analysis completed successfully.")
            return result

        if status == "failed":
            error = result.get("error", {})
            raise RuntimeError(
                f"Document analysis failed. Code: {error.get('code', 'N/A')} "
                f"— Message: {error.get('message', 'Unknown error')}"
            )

        time.sleep(POLL_INTERVAL)
        elapsed += POLL_INTERVAL

    raise TimeoutError(
        f"Document analysis did not complete within {MAX_POLL_WAIT} seconds. "
        "Try increasing MAX_POLL_WAIT or check Azure portal for status."
    )


# ── Field extraction ──────────────────────────────────────────────────────────

def _extract_from_kv_pairs(kv_pairs: list, field_aliases: dict[str, list[str]]) -> dict[str, str]:
    """
    Extract field values from Azure key-value pairs using alias matching.

    Args:
        kv_pairs:      List of key-value pair dicts from analyzeResult.
        field_aliases: Mapping of field name → list of label aliases to match.

    Returns:
        Dict of field_name → extracted value string.
    """
    extracted: dict[str, str] = {field: "Not found" for field in field_aliases}

    for kv in kv_pairs:
        key_text  = kv.get("key",   {}).get("content", "").lower().strip()
        val_obj   = kv.get("value", {})
        val_text  = val_obj.get("content", "").strip() if val_obj else ""

        if not val_text:
            continue

        for field, aliases in field_aliases.items():
            if extracted[field] == "Not found":
                if any(alias in key_text for alias in aliases):
                    extracted[field] = val_text

    return extracted


def extract_claim_fields(analysis_result: dict) -> dict[str, str]:
    """
    Parse the Azure Document Intelligence analysis result to extract
    insurance claim fields: Name, Claim Amount, Date, Policy Number.

    Uses key-value pair extraction as primary method, with regex
    fallback on full document text for robustness.

    Args:
        analysis_result: Full result dict returned by poll_analysis_result().

    Returns:
        Dict with keys: name, claim_amount, date, policy_number.
        Values are extracted strings or "Not found".
    """
    analyze = analysis_result.get("analyzeResult", {})
    kv_pairs  = analyze.get("keyValuePairs", [])
    full_text = analyze.get("content", "")

    # Define label aliases for each target field
    field_aliases: dict[str, list[str]] = {
        "name":          ["name", "claimant", "insured name", "customer name", "policyholder"],
        "claim_amount":  ["claim amount", "amount claimed", "total amount", "claim value", "amount"],
        "date":          ["date", "claim date", "incident date", "submission date", "date of loss"],
        "policy_number": ["policy number", "policy no", "policy id", "policy #", "policy num"]
    }

    extracted = _extract_from_kv_pairs(kv_pairs, field_aliases)

    # ── Regex fallbacks on full text ──────────────────────────────────────────
    if extracted["policy_number"] == "Not found":
        match = re.search(r"\bPOL[-\s]?\d{5,12}\b", full_text, re.IGNORECASE)
        if match:
            extracted["policy_number"] = match.group(0)

    if extracted["claim_amount"] == "Not found":
        match = re.search(
            r"(?:Rs\.?|INR|₹)\s?[\d,]+(?:\.\d{2})?",
            full_text
        )
        if match:
            extracted["claim_amount"] = match.group(0)

    if extracted["date"] == "Not found":
        match = re.search(
            r"\b\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}\b",
            full_text
        )
        if match:
            extracted["date"] = match.group(0)

    logger.info("Extracted fields: %s", extracted)
    return extracted


# ── Main pipeline ─────────────────────────────────────────────────────────────

def process_claim_document(document_url: str) -> dict[str, str]:
    """
    Full document processing pipeline:
    Validate → Submit → Poll → Extract → Return structured JSON.

    Args:
        document_url: Publicly accessible HTTPS URL to the claim form PDF/image.

    Returns:
        Structured dict with extracted claim fields.

    Raises:
        ValueError:       If document URL is invalid.
        EnvironmentError: If Azure credentials are missing.
        RuntimeError:     If document analysis fails on Azure.
        TimeoutError:     If polling exceeds MAX_POLL_WAIT.
        HTTPError:        If any API call returns an error response.
    """
    logger.info("=== Starting claim document processing ===")

    # Step 1: Submit document
    operation_url = submit_document(document_url)

    # Step 2: Poll for result
    result = poll_analysis_result(operation_url)

    # Step 3: Extract fields
    fields = extract_claim_fields(result)

    logger.info("=== Document processing complete ===")
    return fields


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    """
    Demonstrate Part 1: Extract fields from a sample insurance claim form.

    Replace SAMPLE_CLAIM_URL with a real publicly accessible claim PDF URL.
    Expected output includes: name, claim_amount, date, policy_number.
    """
    # Replace with a real insurance claim form PDF URL
    SAMPLE_CLAIM_URL = (
        "https://www.w3.org/WAI/WCAG21/Techniques/pdf/sample.pdf"
        # ↑ Replace with actual claim form URL
    )

    print("=" * 65)
    print("  Part 1: Insurance Claim Document Intelligence")
    print("=" * 65)
    print(f"Document URL: {SAMPLE_CLAIM_URL}\n")

    try:
        result = process_claim_document(SAMPLE_CLAIM_URL)
        print("Extracted Claim Fields:")
        print(json.dumps(result, indent=2))

    except ValueError as e:
        print(f"[VALIDATION ERROR] {e}")
    except EnvironmentError as e:
        print(f"[CONFIG ERROR] {e}")
        print("\nExpected output format (when configured):")
        print(json.dumps({
            "name":          "Rajesh Kumar",
            "claim_amount":  "Rs. 75,000",
            "date":          "15/01/2024",
            "policy_number": "POL-987654"
        }, indent=2))
    except RuntimeError as e:
        print(f"[ANALYSIS ERROR] {e}")
    except TimeoutError as e:
        print(f"[TIMEOUT ERROR] {e}")
    except HTTPError as e:
        print(f"[HTTP ERROR] {e}")
    except RequestException as e:
        print(f"[NETWORK ERROR] {e}")

    print("=" * 65)


if __name__ == "__main__":
    main()
