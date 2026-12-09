"""A simple Streamlit frontend for the SMS Spam Detection API."""

import math
from pathlib import Path

import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000/predict"
SPAM_EXAMPLE = (
    "Congratulations! You have won a free cash prize. "
    "Claim your reward now!"
)
HAM_EXAMPLE = "Hi, are you coming to college tomorrow?"
RESULTS_FILE = Path(__file__).resolve().parent / "results" / "final_metrics.txt"


def clear_input():
    """Clear the message and the last result."""
    st.session_state.message_text = ""
    st.session_state.prediction = None


def get_selected_model():
    """Read the selected model name from the saved project results."""
    if RESULTS_FILE.exists():
        for line in RESULTS_FILE.read_text(encoding="utf-8").splitlines():
            if line.startswith("Selected model:"):
                return line.split(":", 1)[1].strip()
    return "Not found in results"


st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="💬",
    layout="centered",
)

# Keep the text area and the last prediction available across reruns.
if "message_text" not in st.session_state:
    st.session_state.message_text = ""
if "prediction" not in st.session_state:
    st.session_state.prediction = None


    

st.title("SMS Spam Detection")
st.write("Detect unwanted and fraudulent SMS messages using Machine Learning.")
st.divider()

st.subheader("Try an example")
spam_column, ham_column = st.columns(2)
with spam_column:
    if st.button("Try Spam Example", use_container_width=True):
        st.session_state.message_text = SPAM_EXAMPLE
        st.session_state.prediction = None
with ham_column:
    if st.button("Try Ham Example", use_container_width=True):
        st.session_state.message_text = HAM_EXAMPLE
        st.session_state.prediction = None

message = st.text_area(
    "Enter an SMS message",
    key="message_text",
    placeholder="For example: Hi, are you free to meet later?",
    height=150,
)
st.caption(f"Character count: {len(message)}")

predict_column, clear_column = st.columns([3, 1])
with predict_column:
    predict_clicked = st.button(
        "Predict Message",
        type="primary",
        use_container_width=True,
    )
with clear_column:
    st.button("Clear", on_click=clear_input, use_container_width=True)

if predict_clicked:
    st.session_state.prediction = None
    if not message.strip():
        st.warning("Please enter a message before requesting a prediction.")
    else:
        try:
            with st.spinner("Checking your message..."):
                response = requests.post(
                    API_URL,
                    json={"message": message},
                    timeout=10,
                )
                response.raise_for_status()
                result = response.json()

            if not isinstance(result, dict):
                raise ValueError("The API response must be a JSON object.")

            required_fields = ("label", "ham_probability", "spam_probability")
            if not all(field in result for field in required_fields):
                raise ValueError("The API response is missing prediction fields.")

            label = result["label"]
            ham_probability = result["ham_probability"]
            spam_probability = result["spam_probability"]
            probabilities = (ham_probability, spam_probability)

            if label not in ("HAM", "SPAM") or any(
                type(probability) not in (int, float)
                or not math.isfinite(probability)
                or not 0 <= probability <= 1
                for probability in probabilities
            ):
                raise ValueError("The API response contains invalid prediction data.")

            st.session_state.prediction = result
        except requests.exceptions.ConnectionError:
            st.error("Please start the FastAPI server first.")
        except requests.exceptions.Timeout:
            st.error("The request timed out. Please try again.")
        except (requests.exceptions.RequestException, ValueError, TypeError):
            st.error("The API returned an invalid response. Please try again.")

prediction = st.session_state.prediction
if prediction is not None:
    if prediction["label"] == "SPAM":
        st.error("SPAM DETECTED")
    else:
        st.success("SAFE MESSAGE - HAM")

    st.info("This is a model prediction, not a guarantee that a message is safe.")

    spam_probability = prediction["spam_probability"]
    ham_probability = prediction["ham_probability"]
    spam_metric, ham_metric = st.columns(2)
    spam_metric.metric("Spam Probability", f"{spam_probability:.1%}")
    ham_metric.metric("Ham Probability", f"{ham_probability:.1%}")

    st.progress(spam_probability, text="Spam probability")
    st.progress(ham_probability, text="Ham probability")

st.divider()

