"""
Retrain the Banking Campaign ML pipeline using SMOTE (imblearn) to address class imbalance,
re-calibrate the F1-optimal probability threshold on an unmodified validation split,
and compare against the existing baseline model on the untouched holdout test split.
"""

import argparse
import os
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "bank-additional-full.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "banking_campaign_model.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "optimal_threshold.pkl")

NUMERIC_FEATURES = [
    "age",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "previously_contacted",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]


def load_and_preprocess(dataset_path: str):
    """Load CSV and apply exact inference-time preprocessing."""
    df = pd.read_csv(dataset_path, sep=";")
    df.columns = df.columns.astype(str).str.strip()
    df = df.drop_duplicates().reset_index(drop=True)

    for col in CATEGORICAL_FEATURES + ["y"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.strip()

    y = (df["y"] == "yes").astype(int)

    # Drop target and post-contact / leakage columns
    df = df.drop(columns=["duration", "campaign", "y"], errors="ignore")

    # Feature engineering matching backend/main.py
    df["previously_contacted"] = (df["pdays"] != 999).astype(int)
    df["pdays"] = df["pdays"].replace(999, 0)

    return df, y


def build_smote_pipeline() -> ImbPipeline:
    """Build imblearn Pipeline: ColumnTransformer -> SMOTE (fit-only) -> GradientBoostingClassifier."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return ImbPipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", GradientBoostingClassifier(random_state=42)),
        ]
    )


def find_optimal_f1_threshold(y_true, y_probs) -> tuple[float, float]:
    """Find the probability threshold maximizing F1-score on an unmodified validation split."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    # precision_recall_curve returns N+1 precisions/recalls and N thresholds
    f1_scores = np.where(
        (precisions[:-1] + recalls[:-1]) > 0,
        2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1]),
        0.0,
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def evaluate_predictions(name: str, y_true, y_probs, threshold: float) -> dict:
    """Compute classification and ranking metrics at the given threshold."""
    y_pred = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    return {
        "name": name,
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_probs)),
        "pr_auc": float(average_precision_score(y_true, y_probs)),
        "accuracy": float((y_pred == y_true).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def print_metrics(m: dict) -> None:
    print(f"\n--- {m['name']} (threshold={m['threshold']:.5f}) ---")
    print(f"  ROC-AUC  : {m['roc_auc']:.4f}")
    print(f"  PR-AUC   : {m['pr_auc']:.4f}")
    print(f"  Accuracy : {m['accuracy']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall   : {m['recall']:.4f}")
    print(f"  F1-Score : {m['f1']:.4f}")
    print(f"  Confusion Matrix: TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate SMOTE banking campaign pipeline.")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate without overwriting model artifacts.")
    args = parser.parse_args()

    X, y = load_and_preprocess(DATASET_PATH)
    print(f"Loaded dataset: {X.shape[0]} unique rows, {X.shape[1]} features")
    print(f"Class balance : no={(y == 0).sum()} ({(y == 0).mean() * 100:.2f}%), yes={(y == 1).sum()} ({(y == 1).mean() * 100:.2f}%)")

    # 1. Stratified 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Inner stratified split for leakage-free threshold calibration on unmodified validation data
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    val_pipeline = build_smote_pipeline()
    val_pipeline.fit(X_fit, y_fit)
    val_probs = val_pipeline.predict_proba(X_val)[:, 1]
    optimal_threshold, val_f1 = find_optimal_f1_threshold(y_val, val_probs)
    print(f"\nValidation-calibrated optimal threshold: {optimal_threshold:.5f} (val F1={val_f1:.4f})")

    # 3. Fit final SMOTE pipeline on full 80% training split (SMOTE applied only inside .fit())
    final_pipeline = build_smote_pipeline()
    final_pipeline.fit(X_train, y_train)

    smote_test_probs = final_pipeline.predict_proba(X_test)[:, 1]
    smote_default_metrics = evaluate_predictions("SMOTE GBM @ 0.50", y_test, smote_test_probs, 0.50)
    smote_opt_metrics = evaluate_predictions("SMOTE GBM @ Calibrated Threshold", y_test, smote_test_probs, optimal_threshold)

    # 4. Evaluate existing baseline model on the exact same untouched test split
    baseline_metrics = None
    if os.path.exists(MODEL_PATH) and os.path.exists(THRESHOLD_PATH):
        baseline_model = joblib.load(MODEL_PATH)
        baseline_threshold = float(joblib.load(THRESHOLD_PATH))
        X_test_baseline = X_test[list(baseline_model.feature_names_in_)]
        baseline_probs = baseline_model.predict_proba(X_test_baseline)[:, 1]
        baseline_metrics = evaluate_predictions("Existing Baseline GBM", y_test, baseline_probs, baseline_threshold)
        print_metrics(baseline_metrics)

    print_metrics(smote_default_metrics)
    print_metrics(smote_opt_metrics)

    # 5. Check generalization & feature compatibility before saving
    expected_features = list(X.columns)
    actual_features = list(final_pipeline.feature_names_in_)
    assert actual_features == expected_features, f"Feature mismatch: {actual_features} != {expected_features}"

    # Verify solid generalization (healthy ROC-AUC and competitive F1 vs baseline)
    generalizes_well = smote_opt_metrics["roc_auc"] >= 0.78 and smote_opt_metrics["f1"] >= 0.48
    if baseline_metrics is not None:
        generalizes_well = generalizes_well and (smote_opt_metrics["roc_auc"] >= baseline_metrics["roc_auc"] - 0.02)

    if args.dry_run:
        print("\n[DRY RUN] Skipping artifact export.")
        return 0

    if not generalizes_well:
        print("\n[ABORTED] SMOTE model did not meet generalization criteria; existing artifacts preserved.")
        return 1

    joblib.dump(final_pipeline, MODEL_PATH)
    joblib.dump(round(optimal_threshold, 5), THRESHOLD_PATH)
    print(f"\nSaved SMOTE pipeline -> {MODEL_PATH}")
    print(f"Saved calibrated threshold ({round(optimal_threshold, 5)}) -> {THRESHOLD_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
