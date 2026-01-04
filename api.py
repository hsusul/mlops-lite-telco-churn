from pathlib import Path
from typing import Any, Dict
import json
from contextlib import asynccontextmanager

import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
META_PATH = ARTIFACT_DIR / "metadata.json"

model = None
metadata: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, metadata

    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run: python train.py")
    model = joblib.load(MODEL_PATH)

    if META_PATH.exists():
        metadata = json.loads(META_PATH.read_text())
    else:
        metadata = {}

    yield  # app runs here

    # optional cleanup
    # model = None


app = FastAPI(title="Telco Churn API", version="0.1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    features: Dict[str, Any]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/model-info")
def model_info():
    return metadata


@app.get("/features")
def features():
    if metadata.get("numeric_features") is not None and metadata.get("categorical_features") is not None:
        return {
            "numeric_features": metadata.get("numeric_features", []),
            "categorical_features": metadata.get("categorical_features", []),
            "threshold": metadata.get("threshold"),
        }

    required = getattr(model, "feature_names_in_", None)
    return {"required_features": required.tolist() if required is not None else None}


@app.post("/predict")
def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    X = pd.DataFrame([req.features])

    expected_cols = []
    if metadata.get("numeric_features") is not None and metadata.get("categorical_features") is not None:
        expected_cols = metadata["numeric_features"] + metadata["categorical_features"]

    if expected_cols:
        missing = [c for c in expected_cols if c not in X.columns]
        extra = [c for c in X.columns if c not in expected_cols]

        if missing:
            raise HTTPException(
                status_code=422,
                detail={"message": "Missing required features", "missing": missing, "extra": extra},
            )

        X = X[expected_cols]

    proba = float(model.predict_proba(X)[0][1])
    pred = int(proba >= float(metadata.get("threshold", 0.5)))

    return {
        "churn_probability": proba,
        "churn_pred": pred,
        "model_version": metadata.get("model_version"),
    }
