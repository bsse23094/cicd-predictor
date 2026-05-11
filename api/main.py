import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

sys.path.insert(0, str(Path(__file__).parent.parent))

from api.schema import BuildCommit, PredictionResult
from src.preprocess import preprocess_data

BASE_DIR = Path(__file__).parent.parent
app_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    models_dir = BASE_DIR / "models"
    model_path = models_dir / "best_model.pkl"
    scaler_path = models_dir / "scaler.pkl"
    feature_names_path = models_dir / "feature_names.pkl"
    meta_path = models_dir / "model_meta.json"

    if not model_path.exists() or not scaler_path.exists() or not feature_names_path.exists():
        raise RuntimeError("Models not found. Run: python src/train.py")

    app_state["model"] = joblib.load(model_path)
    app_state["scaler"] = joblib.load(scaler_path)
    app_state["feature_names"] = joblib.load(feature_names_path)
    app_state["model_meta"] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    app_state["explainer"] = shap.TreeExplainer(app_state["model"])
    yield
    app_state.clear()


app = FastAPI(title="CI/CD Build Failure Predictor", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in app_state}


@app.get("/model-info")
def model_info():
    return app_state.get("model_meta", {})


@app.post("/predict", response_model=PredictionResult)
def predict(commit: BuildCommit):
    df = pd.DataFrame([commit.model_dump()])
    X_input, _, _ = preprocess_data(df, fit_scaler=False, scaler=app_state["scaler"])
    X_input = X_input.reindex(columns=app_state["feature_names"], fill_value=0)

    model = app_state["model"]
    prediction_value = int(model.predict(X_input)[0])
    probabilities = model.predict_proba(X_input)[0]
    prediction = "FAIL" if prediction_value == 1 else "PASS"
    confidence = float(probabilities[prediction_value])

    if prediction == "FAIL":
        if confidence < 0.4:
            risk_level = "low"
        elif confidence < 0.7:
            risk_level = "medium"
        else:
            risk_level = "high"
    else:
        risk_level = "low"

    shap_values = app_state["explainer"].shap_values(X_input)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_row = np.asarray(shap_values)[0]
    top_indices = np.argsort(np.abs(shap_row))[::-1][:3]
    top_risk_factors = [
        {"feature": app_state["feature_names"][idx], "impact": round(float(shap_row[idx]), 4)}
        for idx in top_indices
    ]

    return PredictionResult(
        prediction=prediction,
        confidence=round(confidence, 4),
        risk_level=risk_level,
        top_risk_factors=top_risk_factors,
    )


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")
