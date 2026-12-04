"""
Export the SMOTE-trained scikit-learn/imblearn pipeline to ONNX format
for cross-runtime inference in Node.js (onnxruntime-node), saving:
  - models/banking_campaign_model.onnx
  - models/model_metadata.json
and verifying probability parity (< 1e-5 max abs diff) on dataset/sample_bulk_test.csv.
"""

import json
import os
import sys

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from sklearn.pipeline import Pipeline as SklearnPipeline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

MODEL_PATH = os.path.join(BASE_DIR, "models", "banking_campaign_model.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "models", "optimal_threshold.pkl")
ONNX_PATH = os.path.join(BASE_DIR, "models", "banking_campaign_model.onnx")
META_PATH = os.path.join(BASE_DIR, "models", "model_metadata.json")
SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "dataset", "sample_bulk_test.csv")

CATEGORICAL_FIELDS = [
    "job", "marital", "education", "default", "housing",
    "loan", "contact", "month", "day_of_week", "poutcome",
]


def export_and_verify() -> int:
    model = joblib.load(MODEL_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))
    feature_names = list(model.feature_names_in_)
    numeric_features = [f for f in feature_names if f not in CATEGORICAL_FIELDS]
    categorical_features = [f for f in feature_names if f in CATEGORICAL_FIELDS]

    # Build inference-only sklearn Pipeline (SMOTE is training-only and skipped at inference)
    infer_pipeline = SklearnPipeline(
        steps=[
            ("preprocessor", model.named_steps["preprocessor"]),
            ("model", model.named_steps["model"]),
        ]
    )

    initial_types = []
    input_types = {}
    for feat in feature_names:
        if feat in CATEGORICAL_FIELDS:
            initial_types.append((feat, StringTensorType([None, 1])))
            input_types[feat] = "string"
        else:
            initial_types.append((feat, FloatTensorType([None, 1])))
            input_types[feat] = "float32"

    onnx_model = convert_sklearn(
        infer_pipeline,
        initial_types=initial_types,
        options={id(infer_pipeline): {"zipmap": False}},
        target_opset=17,
    )

    with open(ONNX_PATH, "wb") as f:
        f.write(onnx_model.SerializeToString())

    # Inspect actual ONNX input/output names (skl2onnx replaces '.' with '_' in tensor names)
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    onnx_input_names = [inp.name for inp in sess.get_inputs()]
    onnx_output_names = [out.name for out in sess.get_outputs()]
    onnx_input_map = dict(zip(feature_names, onnx_input_names))

    metadata = {
        "model_type": str(type(model.named_steps["model"]).__name__),
        "threshold": round(threshold, 5),
        "expected_features_count": len(feature_names),
        "feature_names": feature_names,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "input_types": input_types,
        "onnx_input_names": onnx_input_names,
        "onnx_input_map": onnx_input_map,
        "onnx_output_names": onnx_output_names,
        "onnx_file": os.path.basename(ONNX_PATH),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Exported ONNX model -> {ONNX_PATH} ({os.path.getsize(ONNX_PATH)} bytes)")
    print(f"Exported metadata   -> {META_PATH}")

    # Verify numerical parity on dataset/sample_bulk_test.csv
    df = pd.read_csv(SAMPLE_CSV_PATH, sep=";")
    df.columns = df.columns.astype(str).str.strip()
    for col in CATEGORICAL_FIELDS:
        df[col] = df[col].astype(str).str.lower().str.strip()
    df = df.drop(columns=["duration", "campaign", "y"], errors="ignore")
    df["previously_contacted"] = (df["pdays"] != 999).astype(int)
    df["pdays"] = df["pdays"].replace(999, 0)
    X = df[feature_names].copy()

    sk_probs = model.predict_proba(X)[:, 1]

    ort_inputs = {}
    for feat in feature_names:
        tensor_name = onnx_input_map[feat]
        if feat in CATEGORICAL_FIELDS:
            ort_inputs[tensor_name] = X[feat].astype(str).to_numpy().reshape(-1, 1)
        else:
            ort_inputs[tensor_name] = X[feat].astype(np.float32).to_numpy().reshape(-1, 1)

    ort_outputs = sess.run(None, ort_inputs)
    # Output 1 is [N, 2] probabilities tensor when zipmap=False
    ort_probs = np.asarray(ort_outputs[1])[:, 1]

    max_diff = float(np.max(np.abs(sk_probs - ort_probs)))
    mean_diff = float(np.mean(np.abs(sk_probs - ort_probs)))
    print(f"Sample rows verified : {len(X)}")
    print(f"Max abs prob diff    : {max_diff:.8e}")
    print(f"Mean abs prob diff   : {mean_diff:.8e}")

    assert max_diff < 1e-5, f"Probability mismatch exceeds 1e-5: {max_diff}"
    print("ONNX PARITY CHECK PASSED (< 1e-5)")
    return 0


if __name__ == "__main__":
    raise SystemExit(export_and_verify())
