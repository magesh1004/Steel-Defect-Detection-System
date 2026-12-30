import numpy as np
from PIL import Image
from io import BytesIO

from tensorflow.keras.applications.resnet50 import preprocess_input


def preprocess_image(image_bytes):

    image = Image.open(BytesIO(image_bytes))

    image = image.convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)

    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(image_array, axis=0)

    return image_array