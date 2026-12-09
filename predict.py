"""Predict whether one SMS message is ham or spam."""

from pathlib import Path
import sys

import joblib


MODEL_FILE = Path(__file__).resolve().parent / "model.joblib"


def predict_sms(message):
    """Predict a message and return its label and class probabilities."""
    if not isinstance(message, str):
        raise TypeError("SMS message must be a string.")
    if not message.strip():
        raise ValueError("SMS message cannot be empty or whitespace-only.")
    if not MODEL_FILE.exists():
        raise FileNotFoundError("Model file is missing. Run train.py first to create model.joblib.")

    model = joblib.load(MODEL_FILE)
    predicted_label = int(model.predict([message])[0])
    probabilities = model.predict_proba([message])[0]
    class_probabilities = {
        int(class_label): float(probabilities[index])
        for index, class_label in enumerate(model.classes_)
    }
    return {
        "label": "SPAM" if predicted_label == 1 else "HAM",
        "ham_probability": class_probabilities[0],
        "spam_probability": class_probabilities[1],
    }


def main():
    if not MODEL_FILE.exists():
        print("Model file is missing. Run train.py first to create model.joblib.")
        return 1

    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
    else:
        message = input("Enter an SMS message: ")

    try:
        result = predict_sms(message)
    except (TypeError, ValueError, FileNotFoundError) as error:
        print(f"Error: {error}")
        return 1

    print(f"Prediction: {result['label']}")
    print(f"Ham Probability: {result['ham_probability'] * 100:.2f}%")
    print(f"Spam Probability: {result['spam_probability'] * 100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())