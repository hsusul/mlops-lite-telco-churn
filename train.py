from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ----------------------------
# Paths
# ----------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

MODEL_PATH = ARTIFACT_DIR / "model.joblib"
META_PATH = ARTIFACT_DIR / "metadata.json"

# Try common Telco churn filenames
CANDIDATES = [
    DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    DATA_DIR / "telco_churn.csv",
    DATA_DIR / "telco.csv",
]

RANDOM_STATE = 42
THRESHOLD = 0.50


def find_data_path() -> Path:
    for p in CANDIDATES:
        if p.exists():
            return p
    # fallback: first CSV in data/
    csvs = sorted(DATA_DIR.glob("*.csv"))
    if csvs:
        return csvs[0]
    raise FileNotFoundError(
        f"No CSV found in {DATA_DIR}. Put your Telco churn CSV in ./data/ "
        f"(e.g. WA_Fn-UseC_-Telco-Customer-Churn.csv)."
    )


def coerce_telco_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Common cleanup for this dataset: TotalCharges sometimes has blanks -> make numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def encode_target(y: pd.Series) -> pd.Series:
    # Handles typical "Yes"/"No" or already 0/1
    if y.dtype == object:
        y2 = y.map({"Yes": 1, "No": 0})
        if y2.isna().any():
            # fallback if different labels
            y2 = y.astype(str).str.lower().map({"yes": 1, "no": 0})
        return y2.astype("int64")
    return y.astype("int64")


def main() -> None:
    data_path = find_data_path()
    df = pd.read_csv(data_path)

    df = coerce_telco_columns(df)

    if "Churn" not in df.columns:
        raise ValueError(
            "Expected target column named 'Churn' (typical Telco dataset). "
            f"Found columns: {list(df.columns)[:20]}..."
        )

    # Drop ID-like columns if present
    for col in ["customerID", "CustomerID", "id", "ID"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    y = encode_target(df["Churn"])
    X = df.drop(columns=["Churn"])

    # Separate numeric vs categorical
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    # Preprocess pipelines
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(max_iter=5000)

    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", clf),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model.fit(X_train, y_train)

    # Metrics
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "confusion_matrix": [list(map(int, row)) for row in confusion_matrix(y_test, pred)],
    }

    # Save artifacts
    joblib.dump(model, MODEL_PATH)
    now = datetime.now(timezone.utc)

    metadata = {
        "model_version": now.strftime("%Y%m%d-%H%M%S"),
        "trained_at_utc": now.isoformat(),
        "data_path": str(data_path),
        "n_rows": int(df.shape[0]),
        "n_features_raw": int(X.shape[1]),
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "threshold": THRESHOLD,
        "metrics": metrics,
        "model_type": "sklearn.Pipeline(ColumnTransformer + LogisticRegression)",
    }
    META_PATH.write_text(json.dumps(metadata, indent=2))

    print("✅ Training complete")
    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved metadata -> {META_PATH}")
    print("Metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
