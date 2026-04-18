# Practical Assessment: Intelligent Document Processing + MLOps + AI Search
## Insurance Company AI System

End-to-end AI pipeline for insurance claim processing using Azure services.

---

## File Structure

```
part1_document_intelligence.py   → Part 1: Extract data from insurance claim forms
part2_ai_search.py               → Part 2: Azure AI Search index + semantic queries
part3_ml_training.py             → Part 3: Train fraud detection ML model
part4_model_deployment.py        → Part 4: Model deployment + prediction API
part5_mlops_monitoring.py        → Part 5: MLOps, data drift detection, pipeline automation
part6_end_to_end_pipeline.py     → Part 6: Final integration — full end-to-end flow
requirements.txt                 → Python dependencies
README.md                        → This file
.env                             → API keys and endpoints (create this — never commit)
insurance_claims.csv             → Your dataset (optional — synthetic data used if absent)
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Create `.env` in the project root

```env
# Part 1 — Azure Document Intelligence
DOC_INTEL_ENDPOINT=https://<your-resource>.cognitiveservices.azure.com/
DOC_INTEL_KEY=<your-key>

# Part 2 — Azure AI Search
AZURE_SEARCH_ENDPOINT=https://<your-search>.search.windows.net
AZURE_SEARCH_ADMIN_KEY=<your-admin-key>
AZURE_SEARCH_INDEX_NAME=insurance-claims-index

# Part 3/4 — Azure ML Endpoint (after deployment)
AZURE_ML_ENDPOINT=https://<your-endpoint>.inference.ml.azure.com/score
AZURE_ML_KEY=<your-endpoint-key>
```

> Never hardcode keys. Never commit `.env` to version control.

---

## Part 1 — Document Intelligence

**Azure Service:** Azure Document Intelligence (prebuilt-document model, API v2023-07-31)

**What it does:**
- Submits insurance claim PDF/image URL to Azure Document Intelligence
- Polls async operation until analysis completes
- Extracts: Name, Claim Amount, Date, Policy Number
- Uses key-value pair extraction + regex fallback for robustness

**Run:**
```bash
python part1_document_intelligence.py
```

**API used:**
```
POST {endpoint}/formrecognizer/documentModels/prebuilt-document:analyze?api-version=2023-07-31
Header: Ocp-Apim-Subscription-Key: {key}
Body:   { "urlSource": "DOCUMENT_URL" }
```

**Expected output:**
```json
{
  "name": "Rajesh Kumar",
  "claim_amount": "Rs. 75,000",
  "date": "15/01/2024",
  "policy_number": "POL-987654"
}
```

---

## Part 2 — Azure AI Search

**Azure Service:** Azure AI Search (API v2021-04-30-Preview with semantic search)

**What it does:**
- Creates a search index with proper schema (filterable, sortable, semantic fields)
- Uploads insurance claims data (from CSV or built-in sample data)
- Runs semantic search queries:
  - "Claims above 50,000"
  - "Fraud cases in Delhi"
  - "Vehicle accident claims"
- Supports OData filter expressions for structured queries

**Run:**
```bash
python part2_ai_search.py
```

**API used:**
```
POST {endpoint}/indexes/{index}/docs/search?api-version=2021-04-30-Preview
Header: api-key: {admin-key}
Body:   { "search": "fraud claim", "queryType": "semantic" }
```

**Sample search result:**
```json
{
  "id": "CLM001",
  "customer_id": "CUST_001",
  "claim_amount": 75000.0,
  "claim_type": "Vehicle",
  "location": "Delhi",
  "fraud": "Yes"
}
```

**What is semantic search?**
Semantic search understands the meaning and intent behind a query, not just keyword matching. Azure AI Search uses transformer models to rank results by relevance to the natural language query.

**Difference between indexing and querying?**
- Indexing: Writing documents into the search index (one-time or batch operation)
- Querying: Reading/searching documents from the index in real-time

---

## Part 3 — ML Model (Fraud Detection)

**What it does:**
- Loads insurance claims CSV (or generates 1000-sample synthetic dataset)
- Encodes categorical features (Claim_Type, Location, Fraud)
- Trains RandomForestClassifier (100 estimators, max_depth=10)
- Evaluates: Accuracy, Precision, Recall, F1, Confusion Matrix
- 5-fold cross-validation for robust evaluation
- Prints feature importances with visual bar chart
- Saves model artifacts: `fraud_model.pkl`, encoder `.pkl` files

**Run:**
```bash
python part3_ml_model_and_pipeline.py
```

**Dataset columns required:**
```
Customer_ID, Claim_Amount, Claim_Type, Location, Previous_Claims, Fraud (Yes/No)
```

**Sample evaluation output:**
```
Accuracy  : 0.8450  (84.5%)
Precision : 0.7923  (79.2%)
Recall    : 0.8100  (81.0%)
F1 Score  : 0.8010  (80.1%)
CV Mean   : 0.8380 ± 0.0120
```

---

## Part 4 — Model Deployment + Prediction API

**What it does:**
- `predict_local()`: Uses saved `fraud_model.pkl` for instant local predictions
- `predict_azure_endpoint()`: Calls deployed Azure ML real-time endpoint
- Returns: fraud prediction (Yes/No), probability, risk level (HIGH/MEDIUM/LOW)

**Local prediction API:**
```python
result = predict_local(
    claim_amount=70000,
    claim_type="Vehicle",
    location="Delhi",
    previous_claims=3
)
# Output: {"fraud_prediction": "Yes", "fraud_probability": 0.73, "risk_level": "HIGH"}
```

**Azure ML endpoint API:**
```python
POST {AZURE_ML_ENDPOINT}
Authorization: Bearer {key}
Body: { "data": [{ "Claim_Amount": 70000, "Previous_Claims": 3, "Location": "Delhi" }] }
```

**score.py for Azure ML deployment:**
```python
import joblib, json

def init():
    global model, le_type, le_location, le_fraud
    model       = joblib.load("fraud_model.pkl")
    le_type     = joblib.load("le_claim_type.pkl")
    le_location = joblib.load("le_location.pkl")
    le_fraud    = joblib.load("le_fraud.pkl")

def run(raw_data):
    data = json.loads(raw_data)["data"][0]
    features = [[
        data["Claim_Amount"],
        le_type.transform([data.get("Claim_Type", "Vehicle")])[0],
        le_location.transform([data["Location"]])[0],
        data["Previous_Claims"]
    ]]
    pred = model.predict(features)[0]
    return {"fraud": le_fraud.inverse_transform([pred])[0]}
```

---

## Part 5 — MLOps + Monitoring

**What it does:**
- Data drift detection: compares training vs production distribution
- Flags drift if mean shifts > 20% on any numeric feature
- Automated pipeline: Data → Train → Evaluate → Deploy → Monitor
- Answers key MLOps questions

**What happens if data distribution changes?**
Model performance degrades because it was trained on a different distribution. Predictions become unreliable. The model must be retrained on updated data. Azure ML Data Drift Monitor sends automated alerts when drift is detected.

**What is model drift?**
Model drift occurs when the statistical properties of the input data change over time, causing the model's predictions to become less accurate. Two types:
- Data drift: input feature distribution changes
- Concept drift: relationship between features and target changes

**Why versioning is important?**
- Enables rollback to previous stable model if new version degrades
- Tracks which data version produced which model version
- Required for audit trails in regulated industries like insurance
- Supports A/B testing between model versions

---

## Final Integration — End-to-End Flow

```
Claim PDF URL
     │
     ▼
[Part 1] Azure Document Intelligence
     │   → Extracts: Name, Amount, Date, Policy Number
     │
     ▼
[Part 2] Azure AI Search
     │   → Indexes extracted claim data
     │   → Enables semantic search queries
     │
     ▼
[Part 3/4] Fraud Prediction Model
     │   → Predicts: Fraud=Yes/No, Probability, Risk Level
     │
     ▼
Consolidated Result Display
```

**Run full pipeline:**
```bash
python part3_ml_model_and_pipeline.py
```

---

## Evaluation Criteria Coverage

| Criteria | Implementation | Marks |
|---|---|---|
| Document Extraction | Part 1: prebuilt-document model, async polling, field extraction | 20 |
| AI Search | Part 2: index creation, semantic search, filter queries | 20 |
| ML Model | Part 3: RandomForest, accuracy/precision/F1, cross-validation | 20 |
| API Integration | Part 1+2+4: REST API calls with proper headers and error handling | 20 |
| End-to-End Flow | Final integration in part3: document→extract→index→predict→display | 20 |

---

## Security Practices

| Practice | Implementation |
|---|---|
| No hardcoded secrets | All keys via `os.getenv()` from `.env` |
| Input validation | URL format check, empty query check, value range checks |
| Key masking | API keys never written to logs or printed |
| Error isolation | Each Azure service has independent exception handling |
| Type hints | All functions fully typed with Python type hints |
| Docstrings | Every function has Args, Returns, Raises documentation |

---

## Viva Questions — Answers

**What is semantic search?**
Semantic search understands the meaning and context of a query using NLP models, not just exact keyword matching. Azure AI Search uses transformer-based models to rank results by semantic relevance.

**Difference between indexing and querying?**
Indexing is writing/storing documents into the search index. Querying is reading/searching those documents. Indexing happens once (or in batches); querying happens in real-time per user request.

**What is model drift?**
When input data distribution changes over time, the model's accuracy degrades because it was trained on different data. Requires retraining or fine-tuning.

**Why versioning is important?**
Enables rollback, audit trails, A/B testing, and reproducibility. Critical in regulated industries.

**How APIs help integration?**
APIs decouple services — each component (extraction, search, prediction) can be updated independently. Any language or platform can call the API. Enables horizontal scaling.
