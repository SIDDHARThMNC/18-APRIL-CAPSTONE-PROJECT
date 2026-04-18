"""
Practical Assessment — Part 2: Azure AI Search
===============================================
Description:
    Creates a searchable index of insurance claims using Azure AI Search.
    Supports both keyword and semantic search queries.

    Covers:
        - Index creation with proper schema
        - Uploading extracted claim data / CSV records
        - Semantic search queries:
            * "Claims above 50,000"
            * "Fraud cases in Delhi"
        - Filter-based queries for structured data retrieval

Azure Service Used:
    - Azure AI Search (formerly Cognitive Search)
    - API Version: 2021-04-30-Preview (semantic search support)

Security:
    - API keys loaded exclusively from environment variables
    - Admin key never logged or printed
    - All inputs validated before API calls

Usage:
    1. Configure .env with AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_ADMIN_KEY
    2. Run: python part2_ai_search.py

Author: Practical Assessment — Insurance AI System
"""

import os
import json
import logging
import time
from typing import Optional

import requests
from requests.exceptions import RequestException, HTTPError
from dotenv import load_dotenv

# ── Environment & logging setup ──────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── Azure AI Search config (from .env only) ───────────────────────────────────
SEARCH_ENDPOINT:    str = os.getenv("AZURE_SEARCH_ENDPOINT", "")
SEARCH_ADMIN_KEY:   str = os.getenv("AZURE_SEARCH_ADMIN_KEY", "")
SEARCH_INDEX_NAME:  str = os.getenv("AZURE_SEARCH_INDEX_NAME", "insurance-claims-index")
SEARCH_API_VERSION: str = "2021-04-30-Preview"

# ── Sample insurance claims dataset ──────────────────────────────────────────
# Mirrors the CSV columns: Customer_ID, Claim_Amount, Claim_Type,
#                          Location, Previous_Claims, Fraud
SAMPLE_CLAIMS: list[dict] = [
    {
        "id": "CLM001", "customer_id": "CUST_001",
        "claim_amount": 75000.0,  "claim_type": "Vehicle",
        "location": "Delhi",      "previous_claims": 3,
        "fraud": "Yes",
        "full_text": "Vehicle accident claim Delhi high amount multiple previous claims fraud suspected"
    },
    {
        "id": "CLM002", "customer_id": "CUST_002",
        "claim_amount": 12000.0,  "claim_type": "Health",
        "location": "Mumbai",     "previous_claims": 0,
        "fraud": "No",
        "full_text": "Health insurance claim Mumbai routine hospitalization genuine"
    },
    {
        "id": "CLM003", "customer_id": "CUST_003",
        "claim_amount": 150000.0, "claim_type": "Property",
        "location": "Delhi",      "previous_claims": 5,
        "fraud": "Yes",
        "full_text": "Property damage claim Delhi very high amount five previous claims fraud confirmed"
    },
    {
        "id": "CLM004", "customer_id": "CUST_004",
        "claim_amount": 55000.0,  "claim_type": "Vehicle",
        "location": "Bangalore",  "previous_claims": 1,
        "fraud": "No",
        "full_text": "Vehicle claim Bangalore minor accident genuine claim"
    },
    {
        "id": "CLM005", "customer_id": "CUST_005",
        "claim_amount": 90000.0,  "claim_type": "Life",
        "location": "Chennai",    "previous_claims": 2,
        "fraud": "No",
        "full_text": "Life insurance claim Chennai standard policy payout"
    },
    {
        "id": "CLM006", "customer_id": "CUST_006",
        "claim_amount": 200000.0, "claim_type": "Property",
        "location": "Delhi",      "previous_claims": 4,
        "fraud": "Yes",
        "full_text": "Property fire claim Delhi suspicious circumstances fraud investigation ongoing"
    },
    {
        "id": "CLM007", "customer_id": "CUST_007",
        "claim_amount": 8000.0,   "claim_type": "Health",
        "location": "Hyderabad",  "previous_claims": 0,
        "fraud": "No",
        "full_text": "Health claim Hyderabad minor surgery genuine low amount"
    },
]


# ── Validation helpers ────────────────────────────────────────────────────────

def _validate_config() -> None:
    """
    Ensure required Azure Search credentials are present.

    Raises:
        EnvironmentError: If AZURE_SEARCH_ENDPOINT or AZURE_SEARCH_ADMIN_KEY is missing.
    """
    if not SEARCH_ENDPOINT or not SEARCH_ADMIN_KEY:
        raise EnvironmentError(
            "Missing Azure Search credentials. Set AZURE_SEARCH_ENDPOINT "
            "and AZURE_SEARCH_ADMIN_KEY in your .env file."
        )


def _get_headers() -> dict[str, str]:
    """
    Build standard request headers for Azure AI Search API calls.
    Admin key is injected here and never logged.

    Returns:
        Dict of HTTP headers.
    """
    return {
        "Content-Type": "application/json",
        "api-key": SEARCH_ADMIN_KEY
    }


# ── Index management ──────────────────────────────────────────────────────────

def create_search_index() -> None:
    """
    Create (or update) the Azure AI Search index for insurance claims.

    Index schema includes:
        - id:              Unique document key
        - customer_id:     Filterable customer identifier
        - claim_amount:    Sortable/filterable numeric field
        - claim_type:      Searchable and filterable category
        - location:        Searchable and filterable city
        - previous_claims: Filterable integer count
        - fraud:           Filterable Yes/No label
        - full_text:       Primary searchable content field

    Semantic configuration uses full_text as content field and
    claim_type + location as keyword fields.

    Raises:
        EnvironmentError: If credentials are missing.
        HTTPError:        If the API returns an error response.
        RequestException: For network errors.
    """
    _validate_config()

    url = (
        f"{SEARCH_ENDPOINT.rstrip('/')}/indexes/{SEARCH_INDEX_NAME}"
        f"?api-version={SEARCH_API_VERSION}"
    )

    index_schema = {
        "name": SEARCH_INDEX_NAME,
        "fields": [
            {
                "name": "id", "type": "Edm.String",
                "key": True, "searchable": False,
                "filterable": True, "sortable": False
            },
            {
                "name": "customer_id", "type": "Edm.String",
                "searchable": True, "filterable": True,
                "sortable": False, "facetable": True
            },
            {
                "name": "claim_amount", "type": "Edm.Double",
                "searchable": False, "filterable": True,
                "sortable": True, "facetable": False
            },
            {
                "name": "claim_type", "type": "Edm.String",
                "searchable": True, "filterable": True,
                "sortable": False, "facetable": True
            },
            {
                "name": "location", "type": "Edm.String",
                "searchable": True, "filterable": True,
                "sortable": False, "facetable": True
            },
            {
                "name": "previous_claims", "type": "Edm.Int32",
                "searchable": False, "filterable": True,
                "sortable": True, "facetable": False
            },
            {
                "name": "fraud", "type": "Edm.String",
                "searchable": True, "filterable": True,
                "sortable": False, "facetable": True
            },
            {
                "name": "full_text", "type": "Edm.String",
                "searchable": True, "filterable": False,
                "sortable": False, "facetable": False,
                "analyzer": "en.microsoft"
            }
        ],
        "semantic": {
            "configurations": [
                {
                    "name": "insurance-semantic-config",
                    "prioritizedFields": {
                        "contentFields":  [{"fieldName": "full_text"}],
                        "keywordsFields": [
                            {"fieldName": "claim_type"},
                            {"fieldName": "location"},
                            {"fieldName": "fraud"}
                        ]
                    }
                }
            ]
        }
    }

    logger.info("Creating/updating search index: %s", SEARCH_INDEX_NAME)
    response = requests.put(url, headers=_get_headers(), json=index_schema, timeout=30)
    response.raise_for_status()

    if response.status_code in (200, 201):
        logger.info("Search index '%s' created/updated successfully.", SEARCH_INDEX_NAME)
        print(f"[Index] '{SEARCH_INDEX_NAME}' ready.")
    else:
        logger.warning("Unexpected status %d when creating index.", response.status_code)


def upload_documents(claims: list[dict]) -> None:
    """
    Upload a batch of insurance claim documents to the Azure AI Search index.

    Args:
        claims: List of claim dicts. Each must contain all index fields.

    Raises:
        EnvironmentError: If credentials are missing.
        ValueError:       If claims list is empty.
        HTTPError:        If the upload API returns an error.
        RequestException: For network errors.
    """
    _validate_config()

    if not claims:
        raise ValueError("Claims list is empty. Nothing to upload.")

    url = (
        f"{SEARCH_ENDPOINT.rstrip('/')}/indexes/{SEARCH_INDEX_NAME}"
        f"/docs/index?api-version={SEARCH_API_VERSION}"
    )

    # Wrap each document with the upload action
    batch = {
        "value": [
            {"@search.action": "upload", **claim}
            for claim in claims
        ]
    }

    logger.info("Uploading %d documents to index '%s'...", len(claims), SEARCH_INDEX_NAME)
    response = requests.post(url, headers=_get_headers(), json=batch, timeout=30)
    response.raise_for_status()

    logger.info("Upload complete.")
    print(f"[Upload] {len(claims)} documents uploaded to '{SEARCH_INDEX_NAME}'.")


# ── Search queries ────────────────────────────────────────────────────────────

def search_claims(
    query: str,
    use_semantic: bool = True,
    filter_expr: Optional[str] = None,
    top: int = 5
) -> list[dict]:
    """
    Execute a search query against the insurance claims index.

    Supports both semantic search (natural language) and keyword search,
    with optional OData filter expressions for structured filtering.

    Args:
        query:       Natural language or keyword search string.
        use_semantic: Use semantic search ranking if True (recommended).
        filter_expr: Optional OData filter expression, e.g.
                     "claim_amount gt 50000" or "location eq 'Delhi'".
        top:         Maximum number of results to return (default 5).

    Returns:
        List of matching claim document dicts.

    Raises:
        EnvironmentError: If credentials are missing.
        ValueError:       If query string is empty.
        HTTPError:        If the search API returns an error.
        RequestException: For network errors.

    Examples:
        >>> search_claims("fraud claim")
        >>> search_claims("Claims above 50000", filter_expr="claim_amount gt 50000")
        >>> search_claims("Fraud cases in Delhi",
        ...               filter_expr="location eq 'Delhi' and fraud eq 'Yes'")
    """
    _validate_config()

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    url = (
        f"{SEARCH_ENDPOINT.rstrip('/')}/indexes/{SEARCH_INDEX_NAME}"
        f"/docs/search?api-version={SEARCH_API_VERSION}"
    )

    body: dict = {
        "search":    query.strip(),
        "queryType": "semantic" if use_semantic else "simple",
        "top":       top,
        "select":    "id,customer_id,claim_amount,claim_type,location,previous_claims,fraud"
    }

    if use_semantic:
        body["semanticConfiguration"] = "insurance-semantic-config"
        body["queryLanguage"]         = "en-us"

    if filter_expr:
        body["filter"] = filter_expr

    logger.info(
        "Executing %s search: '%s' | filter: %s",
        "semantic" if use_semantic else "keyword",
        query,
        filter_expr or "none"
    )

    response = requests.post(url, headers=_get_headers(), json=body, timeout=30)
    response.raise_for_status()

    results = response.json().get("value", [])
    logger.info("Search returned %d results.", len(results))
    return results


def print_search_results(query: str, results: list[dict]) -> None:
    """
    Pretty-print search results to console.

    Args:
        query:   The search query string (for display).
        results: List of result dicts from search_claims().
    """
    print(f"\n{'─' * 65}")
    print(f"Query: \"{query}\"")
    print(f"Results: {len(results)} found")
    print(f"{'─' * 65}")

    if not results:
        print("  No matching documents found.")
        return

    for i, doc in enumerate(results, 1):
        print(
            f"  {i}. [{doc.get('id')}] {doc.get('customer_id')} | "
            f"Amount: ₹{doc.get('claim_amount'):,.0f} | "
            f"Type: {doc.get('claim_type')} | "
            f"Location: {doc.get('location')} | "
            f"Fraud: {doc.get('fraud')}"
        )


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_search_pipeline() -> None:
    """
    Full Part 2 pipeline:
    1. Create search index
    2. Upload sample claims data
    3. Run assessment-required search queries
    4. Display results

    Raises:
        EnvironmentError: If Azure credentials are missing.
    """
    print("=" * 65)
    print("  Part 2: Azure AI Search — Insurance Claims")
    print("=" * 65)

    # Step 1: Create index
    create_search_index()

    # Step 2: Upload documents
    upload_documents(SAMPLE_CLAIMS)

    # Allow indexing to propagate
    logger.info("Waiting 5s for indexing to complete...")
    time.sleep(5)

    # Step 3: Run required search queries
    queries = [
        {
            "label":  "Semantic: fraud claim",
            "query":  "fraud claim",
            "filter": None
        },
        {
            "label":  "Claims above 50,000",
            "query":  "high value insurance claim",
            "filter": "claim_amount gt 50000"
        },
        {
            "label":  "Fraud cases in Delhi",
            "query":  "fraud cases Delhi",
            "filter": "location eq 'Delhi' and fraud eq 'Yes'"
        },
        {
            "label":  "All vehicle claims",
            "query":  "vehicle accident",
            "filter": "claim_type eq 'Vehicle'"
        }
    ]

    for q in queries:
        try:
            results = search_claims(
                query=q["query"],
                use_semantic=True,
                filter_expr=q["filter"]
            )
            print_search_results(q["label"], results)
        except HTTPError as e:
            print(f"[HTTP ERROR] Query '{q['label']}': {e}")
        except RequestException as e:
            print(f"[NETWORK ERROR] Query '{q['label']}': {e}")

    print("\n" + "=" * 65)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    """
    Entry point for Part 2: Azure AI Search pipeline.
    """
    try:
        run_search_pipeline()
    except EnvironmentError as e:
        print(f"[CONFIG ERROR] {e}")
        print("\nExpected search result format:")
        print(json.dumps({
            "id": "CLM001",
            "customer_id": "CUST_001",
            "claim_amount": 75000.0,
            "claim_type": "Vehicle",
            "location": "Delhi",
            "fraud": "Yes"
        }, indent=2))
    except ValueError as e:
        print(f"[VALIDATION ERROR] {e}")


if __name__ == "__main__":
    main()
