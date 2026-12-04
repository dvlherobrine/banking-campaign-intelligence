"""
Idempotent MySQL seeder for historical Banking Campaign CSV records.
Loads CSV rows, normalizes features, batch-inserts customers (source='csv_seed'),
and scores them with the current SMOTE pipeline + optimal threshold.
"""

import argparse
import os
import sys

import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.database import SessionLocal, init_db  # noqa: E402
from backend.models_db import Customer, Prediction  # noqa: E402

FULL_DATASET_PATH = os.path.join(BASE_DIR, "dataset", "bank-additional-full.csv")
SAMPLE_DATASET_PATH = os.path.join(BASE_DIR, "dataset", "sample_bulk_test.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "banking_campaign_model.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "optimal_threshold.pkl")

CATEGORICAL_FIELDS = [
    "job", "marital", "education", "default", "housing",
    "loan", "contact", "month", "day_of_week", "poutcome",
]


def seed_database(use_sample: bool = False, reset: bool = False, batch_size: int = 1000) -> int:
    if not init_db():
        print("[ERROR] Could not connect to MySQL. Check .env credentials and MySQL service.")
        return 1

    dataset_path = SAMPLE_DATASET_PATH if use_sample else FULL_DATASET_PATH
    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset file not found: {dataset_path}")
        return 1

    db = SessionLocal()
    try:
        existing_count = db.query(Customer).filter(Customer.source == "csv_seed").count()
        if existing_count > 0 and not reset:
            print(
                f"[SKIP] Found {existing_count} existing 'csv_seed' rows in MySQL. "
                "Use --reset to replace them."
            )
            return 0

        if existing_count > 0 and reset:
            deleted = db.query(Customer).filter(Customer.source == "csv_seed").delete(synchronize_session=False)
            db.commit()
            print(f"[RESET] Deleted {deleted} existing 'csv_seed' customers (and cascaded predictions).")

        df = pd.read_csv(dataset_path, sep=None, engine="python", encoding="utf-8-sig")
        df.columns = df.columns.astype(str).str.strip()
        if not use_sample:
            df = df.drop_duplicates().reset_index(drop=True)

        for col in CATEGORICAL_FIELDS + (["y"] if "y" in df.columns else []):
            if col in df.columns:
                df[col] = df[col].astype(str).str.lower().str.strip()

        model = joblib.load(MODEL_PATH)
        threshold = float(joblib.load(THRESHOLD_PATH))

        # Prepare inference DataFrame matching backend/main.py preprocessing
        X_infer = df.drop(columns=["duration", "campaign", "y"], errors="ignore").copy()
        if "previously_contacted" not in X_infer.columns:
            X_infer["previously_contacted"] = (X_infer["pdays"].astype(float) != 999).astype(int)
        X_infer["pdays"] = X_infer["pdays"].astype(float).replace(999.0, 0.0)
        X_infer = X_infer[list(model.feature_names_in_)]

        probabilities = model.predict_proba(X_infer)[:, 1]
        total_rows = len(df)
        print(f"[INFO] Loaded {total_rows} rows from {os.path.basename(dataset_path)}; inserting in batches of {batch_size}...")

        inserted = 0
        for start in range(0, total_rows, batch_size):
            end = min(start + batch_size, total_rows)
            chunk = df.iloc[start:end]
            chunk_probs = probabilities[start:end]

            customer_objs = []
            for _, row in chunk.iterrows():
                actual_label = str(row["y"]).strip() if "y" in df.columns and pd.notna(row.get("y")) else None
                customer_objs.append(
                    Customer(
                        age=int(row["age"]),
                        job=str(row["job"]),
                        marital=str(row["marital"]),
                        education=str(row["education"]),
                        default_status=str(row["default"]),
                        housing=str(row["housing"]),
                        loan=str(row["loan"]),
                        contact=str(row["contact"]),
                        month=str(row["month"]),
                        day_of_week=str(row["day_of_week"]),
                        pdays=int(row["pdays"]),
                        previous=int(row["previous"]),
                        poutcome=str(row["poutcome"]),
                        emp_var_rate=float(row["emp.var.rate"]),
                        cons_price_idx=float(row["cons.price.idx"]),
                        cons_conf_idx=float(row["cons.conf.idx"]),
                        euribor3m=float(row["euribor3m"]),
                        nr_employed=float(row["nr.employed"]),
                        actual_subscribed=actual_label,
                        source="csv_seed",
                    )
                )

            db.add_all(customer_objs)
            db.flush()

            pred_objs = []
            for cust, prob in zip(customer_objs, chunk_probs):
                prob_f = round(float(prob), 4)
                is_high = bool(float(prob) >= threshold)
                pred_objs.append(
                    Prediction(
                        customer_id=cust.id,
                        subscription_probability=prob_f,
                        prediction="Yes" if is_high else "No",
                        prioritize_customer=is_high,
                        threshold=round(threshold, 5),
                    )
                )

            db.add_all(pred_objs)
            db.commit()
            inserted += len(customer_objs)
            print(f"[INFO] Committed {inserted}/{total_rows} records...")

        print(f"[SUCCESS] Seeded {inserted} customers and predictions into MySQL (threshold={round(threshold, 5)}).")
        return 0
    except Exception as exc:
        db.rollback()
        print(f"[ERROR] Seeding failed: {exc}")
        return 1
    finally:
        db.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed historical Banking Campaign data into MySQL.")
    parser.add_argument("--sample", action="store_true", help="Seed dataset/sample_bulk_test.csv (50 rows) instead of full dataset.")
    parser.add_argument("--reset", action="store_true", help="Delete existing 'csv_seed' rows before seeding.")
    args = parser.parse_args()
    return seed_database(use_sample=args.sample, reset=args.reset)


if __name__ == "__main__":
    raise SystemExit(main())
