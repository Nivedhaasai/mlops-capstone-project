from fastapi import FastAPI
from pydantic import BaseModel

from src.predict import get_feature_names, predict

app = FastAPI(
    title="Breast Cancer Prediction API",
    description="Predict breast cancer diagnosis using a trained ML model",
    version="1.0",
)


class TumorFeatures(BaseModel):
    features: list[float]


@app.get("/")
def home():
    return {
        "message": "Welcome to the Breast Cancer Prediction API!",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_endpoint(data: TumorFeatures):
    return predict(data.features)


@app.get("/features")
def features():
    return {"features_expected": get_feature_names()}
