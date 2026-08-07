from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)

# a real sample from the breast cancer dataset (first row, known malignant case)
SAMPLE_FEATURES = [
    17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419,
    0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373,
    0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622,
    0.6656, 0.7119, 0.2654, 0.4601, 0.1189,
]


def test_home():
    r = client.get("/")
    assert r.status_code == 200
    assert "message" in r.json()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_endpoint():
    r = client.post("/predict", json={"features": SAMPLE_FEATURES})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] in ["malignant", "benign"]
