from fastapi.testclient import TestClient
from api import app

def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200

def test_features():
    with TestClient(app) as client:
        r = client.get("/features")
        assert r.status_code == 200

def test_predict_returns_keys():
    with TestClient(app) as client:
        body = {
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
        }
        r = client.post("/predict", json=body)
        assert r.status_code == 200
        data = r.json()
        assert "churn_probability" in data
        assert "churn_pred" in data
