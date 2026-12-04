from contextlib import asynccontextmanager
from io import BytesIO
import logging
import math
import os
import sys
from typing import Optional
from fastapi import Depends, FastAPI, UploadFile, File, Form, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import joblib
import pandas as pd
from pydantic import BaseModel, Field, ConfigDict
from sqlalchemy import func
from sqlalchemy.orm import Session

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.database import get_db, init_db  # noqa: E402
from backend.models_db import Customer, Prediction  # noqa: E402

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Banking Campaign Intelligence API",
    description="ML-powered term deposit subscription prediction and customer prioritization.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for frontend integration
# Content-Disposition kept for /prioritize (CSV stream); removed from bulk (now JSON)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "Content-Disposition",
        "X-Total-Customers",
        "X-Selected-Customers",
        "X-Predicted-Subscribers",
        "X-Average-Probability"
    ],
)


# Prevent browser caching on all /ui responses
@app.middleware("http")
async def disable_cache_for_ui(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/ui"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

# Model and threshold paths relative to project root
MODEL_PATH = os.path.join(BASE_DIR, "models", "banking_campaign_model.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "optimal_threshold.pkl")

# Load trained ML pipeline and optimal threshold
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")

if not os.path.exists(THRESHOLD_PATH):
    raise FileNotFoundError(f"Threshold file not found at {THRESHOLD_PATH}")

model = joblib.load(MODEL_PATH)
threshold = float(joblib.load(THRESHOLD_PATH))

# Mount frontend directory for browser access
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/ui", StaticFiles(directory=FRONTEND_DIR, html=True), name="ui")


@app.get("/")
def home():
    return RedirectResponse(url="/ui/")


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_type": str(type(model.named_steps["model"]).__name__),
        "threshold": round(threshold, 5),
        "expected_features_count": len(model.feature_names_in_)
    }


class CustomerData(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    # Numerical features
    age: int = Field(..., ge=18, le=100, description="Customer age (18-100)")
    pdays: int = Field(..., description="Days since previous campaign contact (999 if not contacted)")
    previous: int = Field(..., ge=0, description="Number of contacts before this campaign")
    emp_var_rate: float = Field(alias="emp.var.rate", description="Employment variation rate - quarterly indicator")
    cons_price_idx: float = Field(alias="cons.price.idx", description="Consumer price index - monthly indicator")
    cons_conf_idx: float = Field(alias="cons.conf.idx", description="Consumer confidence index - monthly indicator")
    euribor3m: float = Field(description="Euribor 3 month rate - daily indicator")
    nr_employed: float = Field(alias="nr.employed", description="Number of employees - quarterly indicator")
    previously_contacted: Optional[int] = Field(
        default=None,
        ge=0,
        le=1,
        description="Binary indicator: 1 if contacted in previous campaign, 0 otherwise. Auto-derived if omitted."
    )

    # Categorical features
    job: str = Field(..., description="Job type (e.g. admin., technician, blue-collar, management)")
    marital: str = Field(..., description="Marital status (married, single, divorced, unknown)")
    education: str = Field(..., description="Education level (e.g. university.degree, high.school)")
    default: str = Field(..., description="Has credit in default? (no, yes, unknown)")
    housing: str = Field(..., description="Has housing loan? (no, yes, unknown)")
    loan: str = Field(..., description="Has personal loan? (no, yes, unknown)")
    contact: str = Field(..., description="Contact communication type (cellular, telephone)")
    month: str = Field(..., description="Last contact month of year (e.g. may, jul, aug, nov)")
    day_of_week: str = Field(..., description="Last contact day of the week (mon, tue, wed, thu, fri)")
    poutcome: str = Field(..., description="Outcome of previous marketing campaign (nonexistent, failure, success)")



# Categorical fields that the OHE was trained on (all lowercase)
_CATEGORICAL_FIELDS = [
    "job", "marital", "education", "default", "housing",
    "loan", "contact", "month", "day_of_week", "poutcome"
]


def _normalize_categoricals(d: dict) -> dict:
    """Lowercase-strip all categorical string fields to match OHE training data."""
    for field in _CATEGORICAL_FIELDS:
        if field in d and isinstance(d[field], str):
            d[field] = d[field].lower().strip()
    return d


@app.get("/feature-importance")
def feature_importance():
    """Return the model's feature importances so the UI can annotate low-impact fields."""
    preprocessor = model.named_steps["preprocessor"]
    clf = model.named_steps["model"]

    # Build human-readable feature names aligned with the GBM's input order
    num_features = list(preprocessor.named_transformers_["num"].feature_names_in_) \
        if hasattr(preprocessor.named_transformers_["num"], "feature_names_in_") \
        else ["age", "pdays", "previous", "emp.var.rate", "cons.price.idx",
              "cons.conf.idx", "euribor3m", "nr.employed", "previously_contacted"]

    ohe = preprocessor.named_transformers_["cat"]
    cat_feature_cols = ["job", "marital", "education", "default", "housing",
                        "loan", "contact", "month", "day_of_week", "poutcome"]
    ohe_names = [f"{feat}_{cat}" for feat, cats in zip(cat_feature_cols, ohe.categories_)
                 for cat in cats]

    all_names = num_features + ohe_names
    importances = clf.feature_importances_.tolist()

    # Aggregate importance per original feature (sum OHE columns back to parent)
    agg: dict = {}
    for name, imp in zip(all_names, importances):
        parent = name.split("_")[0] if name not in num_features else name
        # For OHE names like "marital_divorced" the parent is the part before first "_"
        # but some features have dots (emp.var.rate), handle cleanly
        if name in num_features:
            parent = name
        else:
            # e.g. "marital_divorced" → "marital"
            parent = name.split("_")[0]
            # edge-case: "day_of_week_mon" should be "day_of_week"
            if parent == "day":
                parent = "day_of_week"
        agg[parent] = agg.get(parent, 0.0) + imp

    return {
        "feature_importances": {k: round(v, 6) for k, v in sorted(agg.items(), key=lambda x: -x[1])},
        "note": "Features with < 0.5% importance have negligible effect on predictions."
    }


@app.post("/predict")
def predict_customer(customer: CustomerData, db: Session = Depends(get_db)):
    # Convert request into dictionary with aliases
    customer_dict = customer.model_dump(by_alias=True)

    # Normalize categorical strings to lowercase (matches OHE training data)
    customer_dict = _normalize_categoricals(customer_dict)

    # Preserve raw pdays for DB persistence before training transform
    raw_pdays = int(customer_dict["pdays"])

    # Auto-derive previously_contacted if omitted
    if customer_dict.get("previously_contacted") is None:
        customer_dict["previously_contacted"] = 1 if raw_pdays != 999 else 0

    # Match preprocessing used during training (pdays=999 converted to 0)
    if customer_dict["pdays"] == 999:
        customer_dict["pdays"] = 0

    # Build DataFrame matching exact model feature order
    input_df = pd.DataFrame([customer_dict])
    required_features = list(model.feature_names_in_)
    input_df = input_df[required_features]

    # Predict subscription probability
    probability = float(model.predict_proba(input_df)[0][1])

    # Classify using optimal threshold
    prediction = int(probability >= threshold)
    prediction_label = "Yes" if prediction == 1 else "No"
    prioritize_flag = bool(prediction)
    rounded_prob = round(probability, 4)
    rounded_threshold = round(threshold, 5)

    customer_id = None
    if db is not None:
        try:
            db_customer = Customer(
                age=int(customer_dict["age"]),
                job=str(customer_dict["job"]),
                marital=str(customer_dict["marital"]),
                education=str(customer_dict["education"]),
                default_status=str(customer_dict["default"]),
                housing=str(customer_dict["housing"]),
                loan=str(customer_dict["loan"]),
                contact=str(customer_dict["contact"]),
                month=str(customer_dict["month"]),
                day_of_week=str(customer_dict["day_of_week"]),
                pdays=raw_pdays,
                previous=int(customer_dict["previous"]),
                poutcome=str(customer_dict["poutcome"]),
                emp_var_rate=float(customer_dict["emp.var.rate"]),
                cons_price_idx=float(customer_dict["cons.price.idx"]),
                cons_conf_idx=float(customer_dict["cons.conf.idx"]),
                euribor3m=float(customer_dict["euribor3m"]),
                nr_employed=float(customer_dict["nr.employed"]),
                actual_subscribed=None,
                source="single_ui",
            )
            db.add(db_customer)
            db.flush()

            db_prediction = Prediction(
                customer_id=db_customer.id,
                subscription_probability=rounded_prob,
                prediction=prediction_label,
                prioritize_customer=prioritize_flag,
                threshold=rounded_threshold,
            )
            db.add(db_prediction)
            db.commit()
            customer_id = db_customer.id
        except Exception as exc:
            logger.warning("Failed to persist /predict record to MySQL: %s", exc)
            db.rollback()

    return {
        "customer_id": customer_id,
        "subscription_probability": rounded_prob,
        "prediction": prediction_label,
        "prioritize_customer": prioritize_flag,
        "threshold": rounded_threshold,
    }


def _read_csv_flexible(contents: bytes) -> pd.DataFrame:
    """Helper to read CSV supporting semicolon and comma delimiters."""
    try:
        df = pd.read_csv(BytesIO(contents), sep=";")
        if len(df.columns) > 1:
            return df
    except Exception:
        pass

    try:
        df = pd.read_csv(BytesIO(contents), sep=",")
        if len(df.columns) > 1:
            return df
    except Exception:
        pass

    raise HTTPException(
        status_code=400,
        detail="Could not parse CSV columns. Please check that delimiter is ';' or ','."
    )


def _safe_int(val):
    try:
        f = float(val)
        return int(f) if not pd.isna(f) else None
    except (ValueError, TypeError):
        return None


def _safe_str(val):
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    return s if s.lower() not in ("nan", "none", "") else ""


@app.post("/predict/bulk")
async def predict_bulk(file: UploadFile = File(...), db: Session = Depends(get_db)):
    # 1. Validate uploaded file
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # 2. Parse CSV supporting both ',' and ';' delimiters; strip column whitespace
        try:
            df = pd.read_csv(BytesIO(contents), sep=None, engine="python", encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(BytesIO(contents), sep=None, engine="python", encoding="latin-1")

        df.columns = df.columns.astype(str).str.strip()

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="CSV contains no customer records."
            )

        # 3. Normalize string columns to lowercase + strip whitespace (matching OHE pipeline)
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.lower().str.strip())

        # 4. Preserve target label 'y' if present for DB storage, then drop for inference
        if "y" in df.columns:
            df["_actual_y"] = df["y"].apply(lambda v: _safe_str(v) or None)
        else:
            df["_actual_y"] = None
        df = df.drop(columns=["y"], errors="ignore")

        # 5. Preserve 1-based insertion_order (original CSV row index) before sorting
        df["insertion_order"] = range(1, len(df) + 1)

        # 6. Derive previously_contacted from raw pdays if pdays is present
        if "pdays" in df.columns:
            pdays_numeric = pd.to_numeric(df["pdays"], errors="coerce")
            if pdays_numeric.isna().any():
                raise HTTPException(
                    status_code=400,
                    detail="Invalid or missing numeric values in required column 'pdays'."
                )
            df["_raw_pdays"] = pdays_numeric.astype(int)
            if "previously_contacted" not in df.columns:
                df["previously_contacted"] = (pdays_numeric != 999).astype(int)
            df["pdays"] = pdays_numeric.replace(999.0, 0.0)

        # 7. Required model features validation
        required_features = list(model.feature_names_in_)
        missing_columns = [col for col in required_features if col not in df.columns]
        if "pdays" not in df.columns and "previously_contacted" in missing_columns:
            missing_columns.remove("previously_contacted")

        if missing_columns:
            return JSONResponse(
                status_code=400,
                content={
                    "detail": {
                        "message": "Missing required features.",
                        "missing_columns": missing_columns
                    }
                }
            )

        # 8. Extract features in exact training order and normalize categoricals
        X = df[required_features].copy()
        for col in _CATEGORICAL_FIELDS:
            if col in X.columns:
                if X[col].isna().any():
                    raise HTTPException(
                        status_code=400,
                        detail=f"Missing values found in required categorical column '{col}'."
                    )
                X[col] = X[col].astype(str).str.lower().str.strip()

        numeric_cols = [c for c in required_features if c not in _CATEGORICAL_FIELDS]
        for col in numeric_cols:
            X[col] = pd.to_numeric(X[col], errors="coerce")
            if X[col].isna().any():
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid or missing numeric values in required column '{col}'."
                )

        # 9. Generate probabilities and threshold verdicts
        probabilities = model.predict_proba(X)[:, 1]
        df["_prob_raw"] = probabilities
        df["priority_rank"] = (
            df["_prob_raw"]
            .rank(method="first", ascending=False)
            .astype(int)
        )

        # 9b. Persist uploaded customers + predictions to MySQL in one transaction (graceful fallback)
        db_saved = False
        if db is not None:
            try:
                rounded_threshold = round(threshold, 5)
                customer_objs = []
                row_probs = []
                for idx in range(len(df)):
                    raw_row = df.iloc[idx]
                    x_row = X.iloc[idx]
                    prob_val = float(probabilities[idx])
                    row_probs.append(prob_val)
                    customer_objs.append(
                        Customer(
                            age=int(x_row["age"]),
                            job=str(x_row["job"]),
                            marital=str(x_row["marital"]),
                            education=str(x_row["education"]),
                            default_status=str(x_row["default"]),
                            housing=str(x_row["housing"]),
                            loan=str(x_row["loan"]),
                            contact=str(x_row["contact"]),
                            month=str(x_row["month"]),
                            day_of_week=str(x_row["day_of_week"]),
                            pdays=int(raw_row["_raw_pdays"]),
                            previous=int(x_row["previous"]),
                            poutcome=str(x_row["poutcome"]),
                            emp_var_rate=float(x_row["emp.var.rate"]),
                            cons_price_idx=float(x_row["cons.price.idx"]),
                            cons_conf_idx=float(x_row["cons.conf.idx"]),
                            euribor3m=float(x_row["euribor3m"]),
                            nr_employed=float(x_row["nr.employed"]),
                            actual_subscribed=raw_row["_actual_y"],
                            source="bulk_upload",
                        )
                    )

                db.add_all(customer_objs)
                db.flush()

                pred_objs = []
                for cust, prob_val in zip(customer_objs, row_probs):
                    is_high = bool(prob_val >= threshold)
                    pred_objs.append(
                        Prediction(
                            customer_id=cust.id,
                            subscription_probability=round(prob_val, 4),
                            prediction="Yes" if is_high else "No",
                            prioritize_customer=is_high,
                            threshold=rounded_threshold,
                        )
                    )
                db.add_all(pred_objs)
                db.commit()
                db_saved = True
            except Exception as exc:
                logger.warning("Failed to persist /predict/bulk records to MySQL: %s", exc)
                db.rollback()

        # 10. Sort by probability descending (priority order)
        df = df.sort_values(by="_prob_raw", ascending=False)

        # 11. Compute summary statistics
        total_scored = len(df)
        high_propensity_count = int((probabilities >= threshold).sum())
        low_propensity_count = total_scored - high_propensity_count
        avg_propensity_pct = round(float((probabilities * 100).mean()), 2)

        # 12. Build structured results list
        results = []
        for _, row in df.iterrows():
            prob_val = float(row["_prob_raw"])
            prob_pct_val = round(prob_val * 100, 2)
            is_high = prob_val >= threshold

            results.append({
                "insertion_order": int(row["insertion_order"]),
                "priority_rank": int(row["priority_rank"]),
                "age": _safe_int(row.get("age")),
                "job": _safe_str(row.get("job")),
                "marital": _safe_str(row.get("marital")),
                "education": _safe_str(row.get("education")),
                "housing": _safe_str(row.get("housing")),
                "loan": _safe_str(row.get("loan")),
                "duration": _safe_int(row.get("duration")),
                "campaign": _safe_int(row.get("campaign")),
                "poutcome": _safe_str(row.get("poutcome")),
                "probability": prob_pct_val,
                "predicted_subscription": "Yes" if is_high else "No",
                "verdict": "Prioritize Call" if is_high else "Standard Follow-Up",
            })

        return JSONResponse(
            content={
                "summary": {
                    "total_scored": total_scored,
                    "high_propensity_count": high_propensity_count,
                    "low_propensity_count": low_propensity_count,
                    "avg_propensity_pct": avg_propensity_pct,
                    "saved_to_db": db_saved,
                },
                "results": results,
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(e)}"
        )


@app.get("/db/stats")
def get_db_stats(db: Session = Depends(get_db)):
    if db is None:
        return {
            "db_connected": False,
            "error": "Database session unavailable.",
            "total_customers": 0,
            "total_predictions": 0,
            "high_propensity_count": 0,
            "by_source": {"csv_seed": 0, "single_ui": 0, "bulk_upload": 0},
        }
    try:
        total_customers = int(db.query(func.count(Customer.id)).scalar() or 0)
        total_predictions = int(db.query(func.count(Prediction.id)).scalar() or 0)
        high_propensity_count = int(
            db.query(func.count(Prediction.id))
            .filter(Prediction.prioritize_customer.is_(True))
            .scalar()
            or 0
        )

        source_rows = (
            db.query(Customer.source, func.count(Customer.id))
            .group_by(Customer.source)
            .all()
        )
        by_source = {"csv_seed": 0, "single_ui": 0, "bulk_upload": 0}
        for src, cnt in source_rows:
            by_source[src] = int(cnt)

        return {
            "db_connected": True,
            "total_customers": total_customers,
            "total_predictions": total_predictions,
            "high_propensity_count": high_propensity_count,
            "by_source": by_source,
        }
    except Exception as exc:
        logger.warning("Failed to query /db/stats from MySQL: %s", exc)
        return {
            "db_connected": False,
            "error": str(exc),
            "total_customers": 0,
            "total_predictions": 0,
            "high_propensity_count": 0,
            "by_source": {"csv_seed": 0, "single_ui": 0, "bulk_upload": 0},
        }


@app.get("/customers")
def list_customers(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    source: Optional[str] = Query(None),
    prioritize_customer: Optional[bool] = Query(None),
    db: Session = Depends(get_db),
):
    if db is None:
        return {
            "db_connected": False,
            "error": "Database session unavailable.",
            "total": 0,
            "page": page,
            "page_size": page_size,
            "total_pages": 0,
            "items": [],
        }
    try:
        latest_pred_subq = (
            db.query(
                Prediction.customer_id.label("customer_id"),
                func.max(Prediction.id).label("latest_pred_id"),
            )
            .group_by(Prediction.customer_id)
            .subquery()
        )

        query = (
            db.query(Customer, Prediction)
            .outerjoin(latest_pred_subq, Customer.id == latest_pred_subq.c.customer_id)
            .outerjoin(Prediction, Prediction.id == latest_pred_subq.c.latest_pred_id)
        )

        if source:
            query = query.filter(Customer.source == source.strip())
        if prioritize_customer is not None:
            query = query.filter(Prediction.prioritize_customer.is_(prioritize_customer))

        total = int(query.count())
        total_pages = math.ceil(total / page_size) if total > 0 else 0
        offset = (page - 1) * page_size

        rows = (
            query.order_by(Customer.id.desc())
            .offset(offset)
            .limit(page_size)
            .all()
        )

        items = []
        for cust, pred in rows:
            items.append({
                "id": cust.id,
                "age": cust.age,
                "job": cust.job,
                "marital": cust.marital,
                "education": cust.education,
                "default": cust.default_status,
                "housing": cust.housing,
                "loan": cust.loan,
                "contact": cust.contact,
                "month": cust.month,
                "day_of_week": cust.day_of_week,
                "pdays": cust.pdays,
                "previous": cust.previous,
                "poutcome": cust.poutcome,
                "emp_var_rate": cust.emp_var_rate,
                "cons_price_idx": cust.cons_price_idx,
                "cons_conf_idx": cust.cons_conf_idx,
                "euribor3m": cust.euribor3m,
                "nr_employed": cust.nr_employed,
                "actual_subscribed": cust.actual_subscribed,
                "source": cust.source,
                "created_at": cust.created_at.isoformat() if cust.created_at else None,
                "subscription_probability": pred.subscription_probability if pred else None,
                "prediction": pred.prediction if pred else None,
                "prioritize_customer": pred.prioritize_customer if pred else None,
                "threshold": pred.threshold if pred else None,
                "predicted_at": pred.predicted_at.isoformat() if pred and pred.predicted_at else None,
            })

        return {
            "db_connected": True,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "items": items,
        }
    except Exception as exc:
        logger.warning("Failed to query /customers from MySQL: %s", exc)
        return {
            "db_connected": False,
            "error": str(exc),
            "total": 0,
            "page": page,
            "page_size": page_size,
            "total_pages": 0,
            "items": [],
        }


@app.post("/prioritize")
async def prioritize_customers(
    file: UploadFile = File(...),
    top_k: int = Form(500)
):
    # 1. Validate inputs
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    if top_k < 1:
        raise HTTPException(
            status_code=400,
            detail="top_k must be at least 1."
        )

    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        df = _read_csv_flexible(contents)

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="CSV contains no customer records."
            )

        # 2. Remove unavailable or target columns
        df = df.drop(
            columns=["duration", "campaign", "y"],
            errors="ignore"
        )

        # 3. Recreate previously_contacted
        if "pdays" not in df.columns:
            raise HTTPException(
                status_code=400,
                detail="Required column 'pdays' is missing."
            )

        if "previously_contacted" not in df.columns:
            df["previously_contacted"] = (df["pdays"] != 999).astype(int)

        df["pdays"] = df["pdays"].replace(999, 0)

        # 4. Validate model features
        required_features = list(model.feature_names_in_)
        missing_columns = [col for col in required_features if col not in df.columns]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Missing required features.",
                    "missing_columns": missing_columns
                }
            )

        # 5. Generate predictions
        X = df[required_features].copy()
        for col in _CATEGORICAL_FIELDS:
            if col in X.columns:
                X[col] = X[col].astype(str).str.lower().str.strip()
        probabilities = model.predict_proba(X)[:, 1]

        df["subscription_probability"] = probabilities.round(4)
        df["prediction"] = ["Yes" if p >= threshold else "No" for p in probabilities]
        df["prioritize_customer"] = probabilities >= threshold

        # 6. Rank all customers
        df["priority_rank"] = (
            df["subscription_probability"]
            .rank(method="first", ascending=False)
            .astype(int)
        )

        df = df.sort_values(by="subscription_probability", ascending=False)

        # 7. Validate calling capacity
        total_customers = len(df)
        if top_k > total_customers:
            raise HTTPException(
                status_code=400,
                detail=f"Requested top_k ({top_k}) exceeds available customers ({total_customers})."
            )

        # 8. Select top K customers
        selected = df.head(top_k).copy()

        # 9. Calculate campaign statistics
        average_probability = float(selected["subscription_probability"].mean())
        predicted_subscribers = int((selected["prediction"] == "Yes").sum())

        # 10. Generate downloadable CSV
        output = BytesIO()
        selected.to_csv(output, index=False, encoding="utf-8")
        output.seek(0)

        return StreamingResponse(
            output,
            media_type="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="prioritized_customers.csv"',
                "X-Total-Customers": str(total_customers),
                "X-Selected-Customers": str(len(selected)),
                "X-Predicted-Subscribers": str(predicted_subscribers),
                "X-Average-Probability": str(round(average_probability, 4))
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prioritization failed: {str(e)}"
        )
