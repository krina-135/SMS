"""Simple FastAPI app for SMS spam prediction."""

from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, StrictStr, validator


MODEL_FILE = Path(__file__).resolve().parent / "model.joblib"
model = joblib.load(MODEL_FILE)

app = FastAPI(title="SMS Spam Detection API")


class MessageRequest(BaseModel):
    """Request body for an SMS message."""

    message: StrictStr

    @validator("message")
    def message_must_not_be_empty(cls, message):
        if not message.strip():
            raise ValueError("Message cannot be empty.")
        return message


class PredictionResponse(BaseModel):
    """Prediction label and its class probabilities."""

    label: str
    ham_probability: float
    spam_probability: float


@app.get("/")
def welcome():
    return {"message": "Welcome to the SMS Spam Detection API."}


@app.post("/predict")
def predict(request: MessageRequest) -> PredictionResponse:
    predicted_label = int(model.predict([request.message])[0])
    probabilities = model.predict_proba([request.message])[0]
    class_probabilities = {
        int(class_label): float(probability)
        for class_label, probability in zip(model.classes_, probabilities)
    }

    return {
        "label": "SPAM" if predicted_label == 1 else "HAM",
        "ham_probability": class_probabilities[0],
        "spam_probability": class_probabilities[1],
    }
