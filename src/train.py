"""
Training script.

Loads the dvc tracked dataset, trains three different models, logs every
run to mlflow, picks the best one by weighted f1 score, registers it in
the mlflow model registry, and also saves it as a plain joblib file so
the fastapi app can load it without needing mlflow running.
"""
import json

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.utils import DATA_PATH, FEATURES_PATH, MODEL_DIR, MODEL_PATH

EXPERIMENT_NAME = "Breast Cancer Classification Capstone"
REGISTERED_MODEL_NAME = "BreastCancerBestModel"


def load_train_test():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["target"])
    y = df["target"]
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def get_models():
    return [
        (
            "Logistic Regression",
            LogisticRegression(C=1, solver="liblinear", random_state=42),
        ),
        (
            "Random Forest",
            RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
        ),
        (
            "XGBoost",
            XGBClassifier(eval_metric="logloss", random_state=42),
        ),
    ]


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1_weighted": f1_score(y_test, preds, average="weighted"),
        "roc_auc": roc_auc_score(y_test, proba),
    }


def main():
    X_train, X_test, y_train, y_test = load_train_test()

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment(EXPERIMENT_NAME)

    models = get_models()
    results = []

    for name, model in models:
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        results.append((name, model, metrics))

        with mlflow.start_run(run_name=name):
            mlflow.log_param("model", name)
            mlflow.log_params(model.get_params())
            for k, v in metrics.items():
                mlflow.log_metric(k, v)

            if name == "XGBoost":
                mlflow.xgboost.log_model(model, name="model")
            else:
                mlflow.sklearn.log_model(model, name="model")

        print(name, metrics)

    best_name, best_model, best_metrics = max(
        results, key=lambda r: r[2]["f1_weighted"]
    )
    print("Best model:", best_name, best_metrics)

    with mlflow.start_run(run_name=f"Champion_{best_name}") as run:
        mlflow.log_param("model", best_name)
        mlflow.log_param("selection_metric", "f1_weighted")
        for k, v in best_metrics.items():
            mlflow.log_metric(k, v)
        mlflow.set_tag("stage", "candidate")

        if best_name == "XGBoost":
            model_info = mlflow.xgboost.log_model(
                best_model, name="model", registered_model_name=REGISTERED_MODEL_NAME
            )
        else:
            model_info = mlflow.sklearn.log_model(
                best_model, name="model", registered_model_name=REGISTERED_MODEL_NAME
            )
        run_id = run.info.run_id

    print("Run ID:", run_id)
    print("Model URI:", model_info.model_uri)

    # also save as a plain joblib file, this is what the api loads
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    with open(FEATURES_PATH, "w") as f:
        json.dump(list(X_train.columns), f)

    print(f"Saved best model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
