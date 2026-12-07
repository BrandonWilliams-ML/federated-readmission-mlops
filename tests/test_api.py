from fastapi.testclient import TestClient
import numpy as np
import api
from src.config import FEATURES

class DummyPreprocessor:
    def transform(self, frame):
        return np.zeros((len(frame), 2))

class DummyModel:
    def predict_proba(self, X):
        return np.array([[0.7, 0.3] for _ in range(len(X))])


def test_health_without_model(monkeypatch):
    monkeypatch.setattr(api, "app", api.app)
    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 200


def test_prediction_and_schema(monkeypatch, tmp_path):
    from src import api as api_module
    model_file = tmp_path / "model.joblib"
    model_file.touch()
    monkeypatch.setattr(api_module, "MODEL_PATH", model_file)
    monkeypatch.setattr(api_module.joblib, "load", lambda _: {
        "preprocessor": DummyPreprocessor(), "model": DummyModel(), "threshold": 0.25
    })
    payload = {"features": {name: ("Unknown" if name in {
        "race", "gender", "age", "A1Cresult", "max_glu_serum", "change", "diabetesMed",
        "insulin", "diag_1", "diag_2", "diag_3"} else 0) for name in FEATURES}}
    with TestClient(api_module.app) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert response.json()["prediction"] == 1
        payload["features"].pop(FEATURES[0])
        assert client.post("/predict", json=payload).status_code == 422
