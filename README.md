# SMS Spam Detection

## Project Overview

This beginner-friendly machine-learning project classifies an SMS message as ham (genuine) or spam. It compares three TF-IDF pipelines with stratified cross-validation, evaluates the selected model once on a held-out test set, saves the complete pipeline, and provides a command-line prediction script.

## Problem and Objective

Unwanted SMS messages can be difficult to separate from ordinary messages. The objective is to build a reproducible binary text classifier and evaluate spam-specific precision, recall, and F1 in addition to accuracy.

## Dataset

The tab-separated `SMSSpamCollection` file has no header: its first column is the `ham`/`spam` label and its second column is the message. Dataset source: [UCI Machine Learning Repository: SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).

The assignment states that the original dataset contains 5,574 messages (4,827 ham and 747 spam). The supplied workspace copy actually contains **5,572 messages: 4,825 ham and 747 spam**. The provided file was used as-is; no external data was added. The exact cleaned row count and cleaning counts are recorded in [results/eda_results.txt](results/eda_results.txt).

Labels are mapped to integers: ham = 0 and spam = 1.

## Exploration and Cleaning

The training script reports dataset shape, column types, missing values, labels and class percentages, then checks missing, empty, whitespace-only, duplicate, and conflicting-label messages. Missing/empty messages are removed. If an exact message has conflicting labels, every copy of that text is removed. Remaining exact duplicate messages are reduced to one copy before splitting. Character length statistics by class and three exploration plots are also saved.

See [results/eda_results.txt](results/eda_results.txt) for actual counts and findings from the supplied data. Because ham is much more common than spam, accuracy alone can be misleading: a model can predict the majority class often and still miss spam. Spam precision, recall, and F1 expose that behavior.

In this run, cleaning retained **5,169 messages**: 4,516 ham (87.37%) and 653 spam (12.63%). No messages were missing, empty, whitespace-only, or associated with conflicting labels. There were 684 rows participating in repeated exact texts; keeping one copy of each removed 403 rows. Mean message length was 70.91 characters for ham and 137.70 for spam; medians were 53 and 148 characters respectively. Spam was longer on both measures in this dataset.

## Split and Leakage Prevention

The cleaned, deduplicated messages are split 80/20 using `train_test_split(test_size=0.2, random_state=42, stratify=y)`. Stratification keeps the class proportions similar. The script verifies that no exact message text is shared between the two splits.

TF-IDF converts text to numerical features using word importance. Each `TfidfVectorizer` is inside its model's scikit-learn `Pipeline`. During cross-validation, each fold fits its own vocabulary and inverse document frequencies using only that fold's training portion. The held-out test set is not used to select the model or fit TF-IDF; it is used only for the final evaluation.

**Why can fitting TF-IDF before the train/test split inflate test performance even when test labels are hidden?** Fitting TF-IDF on the complete dataset exposes the feature-building step to the test messages' vocabulary and word frequencies. That information influences the training features, even without revealing the test labels. Keeping the vectorizer inside a `Pipeline` makes cross-validation fit it separately within each training fold, and ensures final evaluation fits it only on the training split before transforming the test messages.

## Models and Selection

Three pipelines are compared:

- Dummy classifier using the most frequent class as a baseline.
- Multinomial Naive Bayes, a simple text-classification model.
- Logistic Regression with `max_iter=1000` and `random_state=42`.

Five-fold `StratifiedKFold` cross-validation uses `shuffle=True` and `random_state=42`, on the training split only. It reports mean and standard deviation for accuracy, spam precision, spam recall, and spam F1. The model with the highest mean spam F1 is selected; a tie is resolved by higher mean spam recall. The actual table is in [results/model_comparison.csv](results/model_comparison.csv).

Actual five-fold results (mean ± standard deviation):

| Model | Accuracy | Spam precision | Spam recall | Spam F1 |
| --- | ---: | ---: | ---: | ---: |
| Dummy (most frequent) | 0.8738 ± 0.0006 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Multinomial Naive Bayes | 0.9502 ± 0.0037 | 1.0000 ± 0.0000 | 0.6054 ± 0.0281 | 0.7538 ± 0.0222 |
| Logistic Regression | 0.9661 ± 0.0060 | 0.9924 ± 0.0099 | 0.7376 ± 0.0470 | 0.8454 ± 0.0308 |

Logistic Regression was selected because it had the highest mean cross-validation spam F1 (0.8454) and mean spam recall of 0.7376. This is a stronger spam-focused result than accuracy alone, which does not reveal the dummy model's zero spam recall.

## Final Evaluation

The selected pipeline is evaluated once on the held-out test split. Actual scores, the classification report, and confusion-matrix counts are in [results/final_metrics.txt](results/final_metrics.txt); the matrix image is [figures/confusion_matrix.png](figures/confusion_matrix.png).

| Test metric | Result |
| --- | ---: |
| Accuracy | 0.9642 |
| Spam precision | 0.9608 |
| Spam recall | 0.7481 |
| Spam F1-score | 0.8412 |

The test confusion matrix is `[[899, 4], [33, 98]]` in `[[TN, FP], [FN, TP]]` order. Thus, 4 genuine messages were incorrectly blocked and 33 spam messages were missed on this split. This suggests high precision but leaves a meaningful number of spam messages allowed through; changing the decision threshold or model would require evaluating the resulting trade-off on validation data, not tuning against this test set.

In the matrix, TN is correctly identified ham, FP is genuine ham blocked as spam, FN is spam allowed through as ham, and TP is correctly identified spam. Increasing spam recall can reduce missed spam but may also block more genuine messages; higher precision reduces false alarms but may allow more spam through. The error file stores misclassified examples only after masking common URLs, email addresses, phone-like numbers, and numeric identifiers: [results/misclassified_messages.csv](results/misclassified_messages.csv).

## Limitations

This is a small, historical English-language dataset. The model may struggle with new spam patterns, different languages, and intentionally misspelled spam messages. Real-world use should consider the consequences of false positives and false negatives and should monitor model performance over time.

## Project Structure

```text
SMS_Spam_Detection/
├── SMSSpamCollection
├── train.py
├── predict.py
├── app.py
├── streamlit_app.py
├── requirements.txt
├── README.md
├── example_input.txt
├── model.joblib
├── figures/
└── results/
```

`model.joblib`, the figure files, and result files are generated by running the training script.

## Requirements and Usage

Python 3.10 or later is required. Environment markers select NumPy 2.2.6 and scikit-learn 1.7.2 on Python 3.10; this run used Python 3.14.2 with NumPy 2.4.0 and scikit-learn 1.8.0. The remaining pinned dependency versions are shared across both ranges.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Train and evaluate the models:

```bash
python train.py
```

Predict an SMS message (or run without an argument to enter one interactively):

```bash
python predict.py "Congratulations! You won a prize"
```

For a reproducible example, the synthetic message in `example_input.txt` can be passed as the command-line argument. Prediction probabilities are generated by the trained model and may vary if the data or dependencies change.

## FastAPI

The API uses the existing `model.joblib` pipeline; it does not retrain the model. Install the project dependencies, then start the API from the project folder:

```bash
python -m uvicorn app:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for Swagger UI. Expand `POST /predict`, select **Try it out**, and submit a JSON body such as:

```json
{
  "message": "Congratulations! You have won a free prize"
}
```

The response includes the predicted `label`, `ham_probability`, and `spam_probability`. Empty messages and values that are not strings are rejected with a validation error. The root endpoint at [http://127.0.0.1:8000/](http://127.0.0.1:8000/) returns a welcome message.

## Streamlit Frontend

The Streamlit app provides a simple web interface for entering SMS messages, trying spam and ham examples, and viewing the prediction and probabilities. It sends messages to the existing FastAPI backend and does not load or retrain the model itself.

Install all project dependencies from the project folder:

```bash
python -m pip install -r requirements.txt
```

Run the complete application in two VS Code terminals. In the first terminal, start FastAPI:

```bash
python -m uvicorn app:app --reload
```

In the second terminal, start Streamlit:

```bash
python -m streamlit run streamlit_app.py
```

Open the local Streamlit address shown in the second terminal. Enter a message or choose one of the example buttons, then select **Predict Message**. Use **Clear** to remove the message and previous result. Predictions are sent to `http://127.0.0.1:8000/predict`; the interface displays the returned label and probabilities. The probabilities are returned as values from 0 to 1 and displayed as percentages. If FastAPI is stopped, start it in the first terminal before predicting.

Application architecture:

1. `streamlit_app.py` collects the message and sends it as `{"message": "..."}` using the `requests` library.
2. `app.py` validates the request and predicts using the existing `model.joblib` pipeline.
3. FastAPI returns the label, ham probability, and spam probability; Streamlit displays those returned values.

Actual outputs from this run:

```text
$ python predict.py "Congratulations! You have won a free cash prize"
Prediction: SPAM
Ham Probability: 20.10%
Spam Probability: 79.90%

$ python predict.py "Hi, are you coming to college tomorrow?"
Prediction: HAM
Ham Probability: 94.85%
Spam Probability: 5.15%
```

## References and Disclosure

- UCI Machine Learning Repository, [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
- Scikit-learn documentation for [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html), [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), and [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).

**AI assistance disclosure:** GitHub Copilot was used to assist with code generation, debugging, and documentation. The project owner should review the code and results before presenting or submitting the project.