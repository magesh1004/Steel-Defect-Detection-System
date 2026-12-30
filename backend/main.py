from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.preprocessing import preprocess_image
from backend.model import load_model, predict_defect
from backend.database import (
    initialize_database,
    save_prediction,
    get_all_predictions,
    get_prediction_by_id,
    delete_prediction,
    get_prediction_count
)

app = FastAPI(
    title="Steel Defect Detection API",
    description="AI-powered steel surface defect classification using ResNet50",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.on_event("startup")
def startup_event():

    initialize_database()

    load_model()


@app.get("/")
def home():

    return {
        "message": "Steel Defect Detection API is running"
    }


@app.get("/health")
def health():

    try:
        load_model()

        return {
            "status": "healthy",
            "model_loaded": True,
            "model": "ResNet50"
        }

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/jpg"
    ]

    if file.content_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    image_bytes = await file.read()

    if not image_bytes:

        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(image_bytes) > 10 * 1024 * 1024:

        raise HTTPException(
            status_code=413,
            detail="Maximum image size is 10 MB."
        )

    try:

        image_array = preprocess_image(image_bytes)

        result = predict_defect(image_array)

        prediction_id = save_prediction(
            image_name=file.filename or "uploaded_image",
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            probabilities=result["probabilities"]
        )

        return {
            "prediction_id": prediction_id,
            "image_name": file.filename,
            **result
        }

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(error)}"
        )


@app.get("/history")
def prediction_history(limit: int = 50):

    if not 1 <= limit <= 200:

        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 200."
        )

    return {
        "total_predictions": get_prediction_count(),
        "history": get_all_predictions(limit)
    }


@app.get("/history/{prediction_id}")
def prediction_details(prediction_id: int):

    result = get_prediction_by_id(prediction_id)

    if result is None:

        raise HTTPException(
            status_code=404,
            detail="Prediction not found."
        )

    return result


@app.delete("/history/{prediction_id}")
def remove_prediction(prediction_id: int):

    deleted = delete_prediction(prediction_id)

    if not deleted:

        raise HTTPException(
            status_code=404,
            detail="Prediction not found."
        )

    return {
        "message": "Prediction deleted successfully."
    }