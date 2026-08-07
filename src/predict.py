"""
Loads the trained model and runs predictions.
Kept separate from app.py so the prediction logic can be tested on its own.
"""
import json

import joblib

from src.utils import CLASS_NAMES, FEATURES_PATH, MODEL_PATH

_model = None
_feature_names = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def get_feature_names():
    global _feature_names
    if _feature_names is None:
        with open(FEATURES_PATH) as f:
            _feature_names = json.load(f)
    return _feature_names


def predict(features: list[float]) -> dict:
    model = get_model()

    prediction = model.predict([features])[0]
    probabilities = model.predict_proba([features])[0]

    return {
        "predicted_class": CLASS_NAMES[prediction],
        "confidence": round(float(max(probabilities)), 4),
        "probabilities": {
            CLASS_NAMES[i]: round(float(probabilities[i]), 4)
            for i in range(len(CLASS_NAMES))
        },
    }
