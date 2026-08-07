from src.predict import get_feature_names, predict

# a real sample from the breast cancer dataset (first row, known malignant case)
SAMPLE_FEATURES = [
    17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419,
    0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373,
    0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622,
    0.6656, 0.7119, 0.2654, 0.4601, 0.1189,
]


def test_predict_returns_expected_shape():
    result = predict(SAMPLE_FEATURES)

    assert result["predicted_class"] in ["malignant", "benign"]
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"].keys()) == {"malignant", "benign"}


def test_feature_names_length():
    # breast cancer dataset has 30 features
    assert len(get_feature_names()) == 30
