# MLOps Capstone Project

Final capstone project. Takes a dataset all the way from raw data to a
working prediction api running in docker, with everything tracked and
automated along the way.

Dataset: breast cancer (from scikit-learn, malignant vs benign).

## Project workflow

```
dataset
  -> dvc versioning
  -> training script (3 models)
  -> mlflow tracking
  -> best model picked automatically
  -> registered in mlflow model registry
  -> fastapi prediction api
  -> docker container
  -> github repo
  -> github actions (test + docker build)
```

## What is in here

```
mlops-capstone-project/
|-- data/              (dvc tracked, dataset.csv lives here after prepare step)
|-- models/            (the best model, saved here after training)
|-- src/
|   |-- utils.py       loads the dataset, also the dvc prepare step
|   |-- train.py       trains 3 models, logs to mlflow, registers the best one
|   |-- predict.py     loads the saved model and runs predictions
|   |-- app.py         the fastapi app
|-- tests/             basic tests for the pipeline and the api
|-- .github/workflows/ci.yml   runs tests and builds the docker image
|-- Dockerfile
|-- requirements.txt
|-- dvc.yaml
|-- .gitignore
```

## How to run this myself

### 1. install everything
```bash
pip install -r requirements.txt
```

### 2. get the data with dvc
```bash
dvc init
dvc repro
```
This runs `src/utils.py` and saves `data/dataset.csv`. Since dvc.yaml is
already set up, this is what actually versions the dataset (see
`dvc.lock`, it has the hash of the exact data used).

### 3. start mlflow locally
```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```
Leave this running, then open `http://127.0.0.1:5000` in a browser to see
the mlflow ui.

### 4. train the models
```bash
python -m src.train
```
This trains three models (logistic regression, random forest, xgboost),
logs every run to mlflow with its parameters and metrics, picks the best
one by weighted f1 score, registers it in the mlflow model registry, and
also saves it to `models/model.joblib` so the api can load it directly.

### 5. run the tests
```bash
pytest tests/ -v
```

### 6. run the api
```bash
uvicorn src.app:app --reload
```
Then go to `http://127.0.0.1:8000/docs` to try it out.

### 7. build and run with docker
```bash
docker build -t mlops-capstone-project:latest .
docker run -p 8000:8000 mlops-capstone-project:latest
```
The api is now running inside a container at `http://localhost:8000`.

## API endpoints

**GET /** - just a welcome message

**GET /health** - returns `{"status": "ok"}`

**GET /features** - lists the feature names the model expects, in order

**POST /predict** - runs a prediction

Request body:
```json
{
    "features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]
}
```

Response:
```json
{
    "predicted_class": "malignant",
    "confidence": 0.9999,
    "probabilities": {
        "malignant": 0.9999,
        "benign": 0.0001
    }
}
```

## GitHub Actions

`.github/workflows/ci.yml` runs on every push and pull request to main.
It checks out the code, sets up python, installs dependencies, runs the
tests, and builds the docker image. If all of that passes, it shows green
in the Actions tab.


## Results

Trained on the breast cancer dataset, 80 percent train, 20 percent test,
compared on weighted f1 score:

| Model               | Accuracy | Precision | Recall | F1 (weighted) | ROC AUC |
|----------------------|----------|-----------|--------|----------------|---------|
| Logistic Regression   | 0.9561   | 0.9589    | 0.9722 | 0.9560         | 0.9957  |
| Random Forest          | 0.9474   | 0.9583    | 0.9583 | 0.9474         | 0.9940  |
| XGBoost                 | 0.9561   | 0.9467    | 0.9861 | 0.9558         | 0.9901  |

Logistic Regression came out on top and is the model registered and
shipped in this repo.

## Screenshots

**All three models plus the champion run, tracked in mlflow.**
![mlflow training runs](screenshots/mlflow-training-runs.png)

**The champion model registered in mlflow, version 1.**
![mlflow registered model](screenshots/mlflow-registered-model.png)

**dvc status showing everything up to date, next to the git commit history.**
![dvc status and git log](screenshots/dvc-status.png)

**The docker container running, health and predict calls both returning 200 ok.**
![docker container running](screenshots/docker-running.png)

**The four api endpoints, shown by fastapi's automatic docs page.**
![fastapi docs page](screenshots/api-docs.png)

**The predict endpoint actually returning malignant with full confidence.**
![predict endpoint response](screenshots/api-predict-response.png)
