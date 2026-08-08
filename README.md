# MLOps Capstone Project

This is my final capstone project for the MLOps course. The idea was to take
a machine learning model all the way from raw data to something that
actually runs as a live service, and to automate as much of that journey as
possible instead of just training a model in a notebook and calling it done.

So this project covers the whole chain: getting the data and versioning it
properly, training a few different models and tracking every experiment,
picking the best model and registering it, wrapping it in an api, packing
that api into a docker image, and setting up github actions so the whole
thing tests and builds itself automatically whenever i push a change.

## The problem

The dataset is the breast cancer wisconsin dataset (comes built into
scikit-learn, no download needed). Each row is measurements taken from a
digitized image of a breast mass, things like the mean radius, texture,
smoothness and so on of the cell nuclei present. There are 30 numeric
features and 569 rows total. The target is whether the tumor is malignant
or benign. So this is a binary classification problem, and a fairly
well known one, which made it a good fit for a project that is more about
the pipeline around the model than about the model itself.

I did not do heavy feature engineering here on purpose. The dataset is
already clean and numeric, so the interesting part of this project is the
mlops side of things, not fighting with messy data.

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
|-- screenshots/        (proof everything actually runs, see bottom of this file)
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

## Dataset and dvc

`src/utils.py` loads the dataset from scikit-learn and saves it as
`data/dataset.csv`. This is also set up as a dvc pipeline stage in
`dvc.yaml`, so running `dvc repro` is what actually produces that file
and dvc keeps track of it through `dvc.lock`, which stores a hash of the
exact data used. The actual csv file itself is not committed to git,
only the hash is, which is the whole point of using dvc instead of just
committing a csv straight into the repo. If the dataset changes, the hash
changes, and dvc knows to redo that step.

## Training and comparing models

`src/train.py` is where the actual machine learning happens. It splits
the data 80/20 into train and test, then trains three different models
on the same split so they can be compared fairly:

- Logistic Regression, a simple linear model, good baseline
- Random Forest, an ensemble of decision trees
- XGBoost, gradient boosted trees, usually a strong performer

For each one it logs the parameters, the accuracy, precision, recall,
weighted f1 score, and roc auc to mlflow, along with the model itself as
an artifact. Once all three are done, it picks whichever one scored
highest on weighted f1 (accuracy alone can be misleading if the classes
are not perfectly balanced, so f1 felt like the fairer pick here), logs
that one again as a "champion" run, and registers it in the mlflow model
registry under the name `BreastCancerBestModel`. It also saves that same
model as a plain `models/model.joblib` file, because the fastapi app
loads it directly from disk rather than needing mlflow running at
inference time.

In my run, Logistic Regression actually came out on top, slightly ahead
of XGBoost. See the results table further down for the real numbers.

## MLflow tracking

I ran mlflow locally for this project rather than a hosted option, since
the assignment just needed the mlflow ui to be usable and this keeps
things simple with no extra accounts involved. Starting the server with
a sqlite backend (see the run instructions below) gives you the full
experiment tracking view plus the model registry, both reachable at
`127.0.0.1:5000` once its running.

## The prediction api

`src/app.py` is a small fastapi app with four endpoints, listed below.
`src/predict.py` is kept separate from the app itself so the prediction
logic can be unit tested without needing a running server.

## Docker

The Dockerfile installs the requirements, copies in the src folder and
the models folder (so the trained model actually ships inside the
image), and starts the api with uvicorn on port 8000. I built this image
and ran it as an actual container to make sure it works before pushing,
not just written and assumed to work, see the screenshots section.

## GitHub Actions

`.github/workflows/ci.yml` runs on every push and pull request to main.
It checks out the code, sets up python, installs dependencies, runs the
tests, and builds the docker image. If all of that passes, it shows green
in the Actions tab.

One honest note here, my github account currently has a billing issue
that support is looking into, which blocks every actions run on my
account regardless of which repo it is, so right now the workflow fails
instantly before it even gets to check out the code. This is not a
problem with the workflow file or the code, everything in this repo has
been tested for real on my own machine (tests passing, docker build
working, container running, api responding correctly), and the workflow
will pass on github too as soon as that gets sorted out.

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

The features have to be in the exact order the model was trained on,
call GET /features if you need a reminder of that order.

## Results

Trained on the breast cancer dataset, 80 percent train, 20 percent test,
compared on weighted f1 score:

| Model               | Accuracy | Precision | Recall | F1 (weighted) | ROC AUC |
|----------------------|----------|-----------|--------|----------------|---------|
| Logistic Regression   | 0.9561   | 0.9589    | 0.9722 | 0.9560         | 0.9957  |
| Random Forest          | 0.9474   | 0.9583    | 0.9583 | 0.9474         | 0.9940  |
| XGBoost                 | 0.9561   | 0.9467    | 0.9861 | 0.9558         | 0.9901  |

Logistic Regression came out on top and is the model registered and
shipped in this repo. Honestly all three did well here, this dataset is
a fairly easy one for these kinds of models, the gap between best and
worst is under one percent on every metric.

## Problems i ran into

Writing these down since they were real issues i hit while building this,
not just theoretical:

- On windows, `dvc` was not recognized directly in powershell after
  installing it, because the scripts folder pip installs to was not on
  path. Running it as `python -m dvc` instead of just `dvc` fixed this
  without needing to touch the path.

- The first version of the docker image threw an sklearn warning on
  startup, `InconsistentVersionWarning`, because my requirements.txt used
  loose version ranges like `scikit-learn>=1.4`, so docker installed a
  newer scikit-learn than the one that actually trained the model. Fixed
  by pinning exact versions in requirements.txt to match what i trained
  with, rebuilt the image, warning gone.

- There was also a smaller warning about the model being fitted with
  feature names but predictions being sent as a plain list. Fixed by
  building a one row dataframe with the correct column names inside
  `predict.py` before calling `model.predict()`.

- The github actions billing issue mentioned above, still waiting on
  github support for that one.

## What i would improve with more time

- Add a proper remote for dvc (like s3 or google drive) instead of
  relying on local storage, so the dataset is actually pullable by
  anyone who clones this repo.
- Add more thorough input validation on the predict endpoint, right now
  it trusts that exactly 30 numbers get sent in the right order.
- Try a couple more models and maybe some hyperparameter tuning instead
  of using fairly standard default-ish settings for each one.
- Once github actions is unblocked, extend the workflow to also push the
  docker image somewhere like docker hub automatically on a successful
  build.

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
