# MLOps-lite: Telco Churn API

Train a churn prediction model and serve predictions with a FastAPI endpoint (Swagger UI included). Artifacts are versioned and saved locally for simple “MLOps-lite” reproducibility.

---

## Project Structure

mlops-lite-churn/
  api.py
  train.py
  requirements.txt
  data/
    (put telco churn CSV here)
  artifacts/
    model.joblib
    metadata.json

---

## Setup

### 1) Create + activate a virtual environment

macOS/Linux:
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

Windows (PowerShell):
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

---

## Train the Model

1) Put the Telco churn CSV into ./data/
2) Run:
python train.py

This will create:
- artifacts/model.joblib (sklearn Pipeline: preprocessing + model)
- artifacts/metadata.json (metrics, feature lists, version)

---

## Run the API

uvicorn api:app --reload

Open Swagger docs:
http://127.0.0.1:8000/docs

---

## Endpoints

- GET /health -> API status + model loaded check
- GET /features -> expected raw feature names (numeric + categorical)
- GET /model-info -> training metadata + metrics
- POST /predict -> churn probability + predicted label

---

## Example Requests

Health:
curl http://127.0.0.1:8000/health

Features (what fields you must send):
curl http://127.0.0.1:8000/features

Predict:
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{
  "features": {
    "SeniorCitizen": 0,
    "tenure": 12,
    "MonthlyCharges": 70.35,
    "TotalCharges": 844.2,
    "gender": "Male",
    "Partner": "Yes",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check"
  }
}'

Example response:
{
  "churn_probability": 0.78,
  "churn_pred": 1,
  "model_version": "YYYYMMDD-HHMMSS"
}

---

## Notes

- The model is saved as a single sklearn Pipeline, so the API can accept raw feature values and still apply preprocessing consistently.
- If /predict returns a 422 error, you’re missing one or more required features—check GET /features and include them all.
