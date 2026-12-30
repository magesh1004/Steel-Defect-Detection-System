
import numpy as np
from backend.model import load_model, predict_defect, CLASSES


def test_model_loads():
    model = load_model()
    assert model is not None


def test_model_prediction():
    dummy_image = np.zeros((1, 224, 224, 3), dtype=np.float32)

    result = predict_defect(dummy_image)

    assert result["predicted_class"] in CLASSES
    assert 0 <= result["confidence"] <= 1
    assert len(result["probabilities"]) == 6


def test_prediction_probabilities():
    dummy_image = np.zeros((1, 224, 224, 3), dtype=np.float32)

    result = predict_defect(dummy_image)

    probabilities = result["probabilities"]

    assert all(0 <= value <= 1 for value in probabilities.values())
    assert abs(sum(probabilities.values()) - 1.0) < 0.001
