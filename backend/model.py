import os
import numpy as np
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "resnet50_defect_model.keras"
)

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

model = None


def load_model():

    global model

    if model is None:

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        model = keras.models.load_model(MODEL_PATH)

    return model


def predict_defect(image_array):

    loaded_model = load_model()

    predictions = loaded_model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(predictions))

    predicted_class = CLASSES[predicted_index]

    confidence = float(predictions[predicted_index])

    probabilities = {
        CLASSES[i]: float(predictions[i])
        for i in range(len(CLASSES))
    }

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities
    }