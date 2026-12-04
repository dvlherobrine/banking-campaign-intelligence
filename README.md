# Banking Campaign Intelligence Engine

An end-to-end Machine Learning and Decision Intelligence application designed to predict term deposit subscription propensity and prioritize retail banking telemarketing outreach under operational capacity constraints.

---

## Project Overview

In direct marketing telemarketing campaigns, customer conversion rates are typically low (historically ~11.3% in retail banking datasets). Calling every customer indiscriminately burns telemarketing hours and drives high customer churn. 

This repository provides:
- **Trained Gradient Boosting Machine Learning Pipeline**: Calibrated on the Portuguese Bank Marketing dataset (41,188 contacts).
- **Target-Leakage-Free Feature Transformation**: Strictly excludes post-contact features like call duration and current-campaign attempts.
- **Threshold-Optimized Decision Cutoff (`0.19946`)**: Calibrated using Precision-Recall curve analysis to boost lead recall by **+154%** over standard 0.50 probability cutoffs.
- **FastAPI REST API Backend**: Provides single-customer inference, bulk campaign CSV scoring, capacity-constrained lead prioritization, and health endpoints.
- **Responsive Interactive Web UI**: Modern dark-themed dashboard allowing marketing analysts to test individual customer profiles, try scenario presets, inspect probability vs. cutoff gauges, and upload campaign CSVs for instant prioritization.
- **Top-K Lead Ranking**: Achieves a **58.8% conversion rate in the top 500 leads** (**5.2x lift** over random calling).

---

## Architecture

```
Banking Campaign/
├── backend/
│   ├── main.py                     # FastAPI application endpoints (CORS, inference, bulk, prioritize)
│   └── requirements.txt            # Production backend dependencies
├── frontend/
│   ├── index.html                  # Responsive marketing intelligence dashboard
│   ├── style.css                   # Custom CSS (glassmorphism, gauges, responsive grid)
│   ├── app.js                      # UI logic, presets, API communication & download management
│   └── sample_bulk_test.csv        # 50-record sample test dataset for quick frontend evaluation
├── dataset/
│   ├── bank-additional-full.csv    # Source raw dataset (41,188 rows, 21 columns)
│   ├── bank-additional.csv         # 10% sample dataset (4,119 rows)
│   ├── clean_preprocessed_bank_data.csv # Preprocessed dataset ready for modeling (41,176 rows)
│   └── sample_bulk_test.csv        # 50-record test CSV with target & leakage removed
├── models/
│   ├── banking_campaign_model.pkl  # Trained Pipeline (ColumnTransformer + GradientBoostingClassifier)
│   └── optimal_threshold.pkl       # Calibrated decision threshold float (0.19946)
├── notebooks/
│   ├── basics.ipynb                # Initial data exploration & distributions
│   ├── 2.preprocessing.ipynb       # Duplicate removal & leakage prevention
│   ├── 3.eda.ipynb                 # In-depth exploratory data analysis & correlations
│   └── 4.feature_engg.ipynb        # Model exploration, tuning, PR-curve threshold calibration
├── reports/
│   └── model_evaluation_report.md  # Comprehensive model evaluation & business ROI report
├── requirements.txt                # Unified project dependencies
├── .gitignore                      # Git exclusion rules (.venv, cache, checkpoints)
└── README.md                       # Project documentation
```

---

## Environment Setup

### 1. Prerequisites
- Python 3.10, 3.11, 3.12, or 3.14
- Virtual environment tool (`venv` or `uv`)

### 2. Virtual Environment Configuration

Create and activate a virtual environment:

**Windows (PowerShell):**
```powershell
# Create virtual environment (if not already existing)
python -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

Install the required packages using pip:

```bash
# Install backend requirements
pip install -r backend/requirements.txt

# Or install all dependencies including notebook analysis tools (matplotlib, seaborn, jupyter)
pip install -r requirements.txt
```

---

## Running the Application

### 1. Start the FastAPI Backend

Run the Uvicorn server from the project root:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

The terminal will confirm that the server is listening:
```
INFO:     Started server process [PID]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Interactive documentation is immediately available:
- **Swagger OpenAPI Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc UI**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
- **API Health Check**: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

---

### 2. Access the Frontend UI

You have two easy ways to access the frontend:

#### Method A: Direct FastAPI Mount (Recommended)
The backend mounts the `frontend/` directory automatically. Simply open in your browser:
- 👉 **[http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui)**

#### Method B: Standalone / Live Server
Because CORS is fully enabled on the backend, you can open `frontend/index.html` directly in your browser or serve it via any static server (e.g. VS Code Live Server or `python -m http.server 3000` from the `frontend/` folder). The frontend automatically routes API calls to `http://127.0.0.1:8000`.

---

## API Endpoints & Request/Response Payloads

### 1. Health Status
`GET /health`

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_type": "GradientBoostingClassifier",
  "threshold": 0.19946,
  "expected_features_count": 19
}
```

---

### 2. Single Customer Prediction
`POST /predict`

Scores a single customer's propensity to subscribe to a term deposit.

**Sample Request Body (`application/json`):**
```json
{
  "age": 62,
  "job": "retired",
  "marital": "married",
  "education": "university.degree",
  "default": "no",
  "housing": "yes",
  "loan": "no",
  "contact": "cellular",
  "month": "mar",
  "day_of_week": "thu",
  "pdays": 3,
  "previous": 2,
  "poutcome": "success",
  "emp.var.rate": -1.8,
  "cons.price.idx": 92.893,
  "cons.conf.idx": -46.2,
  "euribor3m": 1.299,
  "nr.employed": 5099.1
}
```

*Note: `previously_contacted` is automatically derived if omitted (`1` if `pdays != 999` else `0`), and `pdays=999` is automatically normalized to `0` to match training transformations.*

**Sample Response (`200 OK`):**
```json
{
  "subscription_probability": 0.5882,
  "prediction": "Yes",
  "prioritize_customer": true,
  "threshold": 0.19946
}
```

---

### 3. Bulk Campaign Scoring
`POST /predict/bulk`

Uploads a campaign CSV file (semicolon or comma delimited), removes any post-contact columns (`duration`, `campaign`, `y`), generates probability scores for all records, ranks customers, and streams back a downloadable CSV.

**Request:**
- `file`: Multipart file upload (`.csv`)

**cURL Example:**
```bash
curl -X POST "http://127.0.0.1:8000/predict/bulk" \
     -H "accept: text/csv" \
     -F "file=@dataset/sample_bulk_test.csv" \
     --output campaign_predictions.csv
```

**Output CSV Columns Added:**
- `subscription_probability`: Floating-point propensity (0.0000 - 1.0000)
- `prediction`: `"Yes"` or `"No"`
- `prioritize_customer`: `true` or `false`
- `priority_rank`: Customer rank sorted by probability descending (1 = highest priority)

---

### 4. Telemarketing Capacity Prioritization
`POST /prioritize`

Allocates telemarketing resources to the top $K$ highest-converting customers.

**Request:**
- `file`: Multipart file upload (`.csv`)
- `top_k`: Integer form parameter (default: `500`)

**cURL Example:**
```bash
curl -X POST "http://127.0.0.1:8000/prioritize" \
     -H "accept: text/csv" \
     -F "file=@dataset/sample_bulk_test.csv" \
     -F "top_k=25" \
     --output prioritized_customers.csv -v
```

**Custom Telemetry Headers Returned:**
- `X-Total-Customers`: Total rows processed
- `X-Selected-Customers`: Top $K$ rows extracted
- `X-Predicted-Subscribers`: Expected conversions among selected cohort
- `X-Average-Probability`: Mean conversion probability of selected leads

---

## Feature Schema Reference

| Feature Name | Data Type | Permitted Values / Description |
| :--- | :---: | :--- |
| `age` | Integer | 18 to 100 years old |
| `job` | String | `admin.`, `blue-collar`, `entrepreneur`, `housemaid`, `management`, `retired`, `self-employed`, `services`, `student`, `technician`, `unemployed`, `unknown` |
| `marital` | String | `married`, `single`, `divorced`, `unknown` |
| `education` | String | `university.degree`, `high.school`, `basic.9y`, `basic.6y`, `basic.4y`, `professional.course`, `illiterate`, `unknown` |
| `default` | String | `no`, `yes`, `unknown` (Has credit in default?) |
| `housing` | String | `no`, `yes`, `unknown` (Has housing loan?) |
| `loan` | String | `no`, `yes`, `unknown` (Has personal loan?) |
| `contact` | String | `cellular`, `telephone` |
| `month` | String | `mar`, `apr`, `may`, `jun`, `jul`, `aug`, `sep`, `oct`, `nov`, `dec` |
| `day_of_week` | String | `mon`, `tue`, `wed`, `thu`, `fri` |
| `pdays` | Integer | Days since client was last contacted (999 if not previously contacted) |
| `previous` | Integer | Number of contacts performed before this campaign ($\ge 0$) |
| `poutcome` | String | `nonexistent`, `failure`, `success` |
| `emp.var.rate` | Float | Employment variation rate - quarterly indicator |
| `cons.price.idx`| Float | Consumer price index - monthly indicator |
| `cons.conf.idx` | Float | Consumer confidence index - monthly indicator |
| `euribor3m` | Float | Euribor 3-month rate - daily indicator |
| `nr.employed` | Float | Number of employees - quarterly indicator |
| `previously_contacted` | Integer | Binary flag: `1` if previously contacted, `0` otherwise (optional) |

---

## Machine Learning & Evaluation Summary

- **Production Model**: Gradient Boosting Classifier (`learning_rate=0.08996`, `max_depth=2`, `min_samples_leaf=5`, `n_estimators=140`, `subsample=0.7889`).
- **Optimal Decision Threshold**: **`0.19946`** (19.95%).
- **Lead Recall Gain**: **+154%** over default 0.50 threshold (59.2% recall vs. 23.3%).
- **Top 500 Lead Precision**: **58.8%** hit rate (**5.25x lift** over random baseline of 11.27%).
- Full performance evaluation, confusion matrices, and business ROI curves can be found in [reports/model_evaluation_report.md](file:///c:/Users/SIDDHARTHA/Downloads/Banking%20Campaign/Banking%20Campaign/reports/model_evaluation_report.md).
