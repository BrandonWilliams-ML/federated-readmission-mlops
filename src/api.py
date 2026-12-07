"""FastAPI serving endpoint for the centralized baseline."""
from contextlib import asynccontextmanager
from pathlib import Path
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
from .config import ARTIFACT_DIR, FEATURES

MODEL_PATH = Path(os.getenv("MODEL_PATH", ARTIFACT_DIR / "centralized_model.joblib"))

class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict

class PredictResponse(BaseModel):
    prediction: int
    probability_readmitted_within_30_days: float
    threshold: float
    interpretation: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.artifact = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    yield

app = FastAPI(title="30-Day Readmission Risk API", version="1.0.0",
              description="Research demonstration; not for clinical decision-making.", lifespan=lifespan)

@app.get("/health")
def health():
    loaded = getattr(app.state, "artifact", None) is not None
    return {"status": "ok" if loaded else "model_not_loaded", "model_loaded": loaded}

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    artifact = getattr(app.state, "artifact", None)
    if artifact is None:
        raise HTTPException(status_code=503, detail="Train the centralized model first")
    missing = sorted(set(FEATURES) - set(request.features))
    extra = sorted(set(request.features) - set(FEATURES))
    if missing or extra:
        raise HTTPException(status_code=422, detail={"missing_features": missing, "unknown_features": extra})
    try:
        frame = pd.DataFrame([{key: request.features[key] for key in FEATURES}], columns=FEATURES)
        transformed = artifact["preprocessor"].transform(frame)
        probability = float(artifact["model"].predict_proba(transformed)[0, 1])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid feature values: {exc}") from exc
    threshold = float(artifact["threshold"])
    prediction = int(probability >= threshold)
    return PredictResponse(prediction=prediction,
        probability_readmitted_within_30_days=probability, threshold=threshold,
        interpretation="higher predicted risk" if prediction else "lower predicted risk")
