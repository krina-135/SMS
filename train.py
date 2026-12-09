"""Explore the SMS dataset, compare models, and save the selected model."""

from pathlib import Path
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "SMSSpamCollection"
FIGURES_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"


def mask_sensitive_information(message):
    """Hide common contact details, URLs, and numeric identifiers."""
    masked_message = re.sub(
        r"(?i)\b(?:https?://|www\.)\S+|\b[a-z0-9.-]+\.(?:com|net|org|io|co|in|biz|info|uk)\b(?:/\S*)?",
        "[URL]",
        message,
    )
    masked_message = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL]",
        masked_message,
    )
    masked_message = re.sub(
        r"(?i)\bLOVE\s+[A-Z][A-Z]+\s+[A-Z][A-Z]+\b",
        "LOVE [NAME] [NAME]",
        masked_message,
    )
    masked_message = re.sub(r"(?i)\b[A-Z][A-Z]{2,}xx\b", "[NAME]", masked_message)
    masked_message = re.sub(r"\d+(?:[\s().,/:+-]*\d+)*", "[NUMBER]", masked_message)
    return masked_message


def save_exploration_figures(data):
    """Create and save the requested exploratory charts."""
    FIGURES_DIR.mkdir(exist_ok=True)

    label_counts = data["label"].value_counts().reindex(["ham", "spam"], fill_value=0)
    plt.figure(figsize=(7, 5))
    plt.bar(label_counts.index, label_counts.values, color=["#3977a8", "#e17c3a"])
    plt.title("SMS Class Distribution")
    plt.xlabel("Message label")
    plt.ylabel("Number of messages")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    for label, color in [("ham", "#3977a8"), ("spam", "#e17c3a")]:
        plt.hist(
            data.loc[data["label"] == label, "message_length"],
            bins=30,
            alpha=0.6,
            label=label.title(),
            color=color,
        )
    plt.title("SMS Message Length Distribution")
    plt.xlabel("Message length (characters)")
    plt.ylabel("Number of messages")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "message_length_distribution.png", dpi=150)
    plt.close()

    length_summary = data.groupby("label")["message_length"].agg(["mean", "median"])
    length_summary = length_summary.reindex(["ham", "spam"])
    positions = np.arange(len(length_summary.index))
    bar_width = 0.35
    plt.figure(figsize=(7, 5))
    plt.bar(
        positions - bar_width / 2,
        length_summary["mean"],
        bar_width,
        label="Mean",
        color="#3977a8",
    )
    plt.bar(
        positions + bar_width / 2,
        length_summary["median"],
        bar_width,
        label="Median",
        color="#e17c3a",
    )
    plt.xticks(positions, [label.title() for label in length_summary.index])
    plt.title("Mean and Median Message Length")
    plt.xlabel("Message label")
    plt.ylabel("Message length (characters)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "mean_median_message_length.png", dpi=150)
    plt.close()


def print_class_distribution(split_name, labels):
    """Display class counts for a dataset split."""
    counts = labels.value_counts().sort_index()
    readable_counts = {"ham (0)": int(counts.get(0, 0)), "spam (1)": int(counts.get(1, 0))}
    print(f"{split_name} class distribution: {readable_counts}")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    # Load and inspect the tab-separated file without a header row.
    data = pd.read_csv(DATA_FILE, sep="\t", header=None, names=["label", "message"])
    print("First five rows:")
    print(data.head())
    print("\nDataset shape:", data.shape)
    print("Column names:", list(data.columns))
    print("Data types:\n", data.dtypes)
    print("\nDataset information:")
    data.info()
    print("\nMissing values:\n", data.isna().sum())
    print("Unique labels:", sorted(data["label"].dropna().unique().tolist()))
    if set(data["label"].dropna().unique()) != {"ham", "spam"}:
        raise ValueError("The dataset must contain exactly the labels 'ham' and 'spam'.")

    initial_counts = data["label"].value_counts()
    initial_percentages = data["label"].value_counts(normalize=True) * 100
    print("Class distribution:\n", initial_counts)
    print("Class percentages:\n", initial_percentages.round(2))
    data["label_number"] = data["label"].map({"ham": 0, "spam": 1})

    original_size = len(data)
    missing_message_count = int(data["message"].isna().sum())
    filled_messages = data["message"].fillna("").astype(str)
    empty_message_count = int((filled_messages.str.len() == 0).sum())
    whitespace_message_count = int(
        ((filled_messages.str.len() > 0) & filled_messages.str.strip().eq("")).sum()
    )
    exact_duplicate_count = int(filled_messages.duplicated(keep=False).sum())

    valid_messages = data.loc[data["message"].notna()].copy()
    valid_messages["message"] = valid_messages["message"].astype(str)
    valid_messages = valid_messages.loc[valid_messages["message"].str.strip().ne("")].copy()
    conflicting_texts = valid_messages.groupby("message")["label"].nunique()
    conflicting_texts = conflicting_texts[conflicting_texts > 1].index
    conflicting_row_count = int(valid_messages["message"].isin(conflicting_texts).sum())

    print("\nCleaning checks:")
    print("Missing messages:", missing_message_count)
    print("Empty messages:", empty_message_count)
    print("Whitespace-only messages:", whitespace_message_count)
    print("Rows participating in exact duplicate messages:", exact_duplicate_count)
    print("Rows removed for conflicting labels:", conflicting_row_count)

    cleaned_data = valid_messages.loc[~valid_messages["message"].isin(conflicting_texts)].copy()
    cleaned_data = cleaned_data.drop_duplicates(subset="message", keep="first").copy()
    cleaned_data["label_number"] = cleaned_data["label"].map({"ham": 0, "spam": 1})
    cleaned_data["message_length"] = cleaned_data["message"].str.len()
    cleaned_size = len(cleaned_data)
    print(f"Dataset size before cleaning: {original_size}")
    print(f"Dataset size after cleaning: {cleaned_size}")

    length_summary = cleaned_data.groupby("label")["message_length"].agg(["mean", "median"])
    length_summary = length_summary.reindex(["ham", "spam"])
    print("\nMessage length by class (characters):\n", length_summary.round(2))
    save_exploration_figures(cleaned_data)

    ham_count = int((cleaned_data["label"] == "ham").sum())
    spam_count = int((cleaned_data["label"] == "spam").sum())
    ham_percentage = ham_count / cleaned_size * 100
    spam_percentage = spam_count / cleaned_size * 100
    longer_class = "spam" if length_summary.loc["spam", "mean"] > length_summary.loc["ham", "mean"] else "ham"
    findings = [
        f"The cleaned dataset contains {cleaned_size} messages: {ham_count} ham ({ham_percentage:.2f}%) and {spam_count} spam ({spam_percentage:.2f}%).",
        f"The classes are imbalanced: ham messages make up {ham_percentage:.2f}% of the cleaned data, compared with {spam_percentage:.2f}% spam.",
        f"Mean message length is {length_summary.loc['ham', 'mean']:.2f} characters for ham and {length_summary.loc['spam', 'mean']:.2f} for spam; {longer_class} has the larger mean in this dataset.",
        f"Median message length is {length_summary.loc['ham', 'median']:.2f} characters for ham and {length_summary.loc['spam', 'median']:.2f} for spam.",
    ]

    # Split the deduplicated messages before learning any TF-IDF vocabulary.
    features = cleaned_data["message"]
    labels = cleaned_data["label_number"]
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    print(f"\nTraining rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")
    print_class_distribution("Training", y_train)
    print_class_distribution("Testing", y_test)
    shared_messages = set(X_train).intersection(set(X_test))
    print("Identical messages shared between train and test:", len(shared_messages))
    if shared_messages:
        raise ValueError("Duplicate messages were found across the train/test split.")

    models = {
        "Dummy (most frequent)": Pipeline(
            [("tfidf", TfidfVectorizer()), ("classifier", DummyClassifier(strategy="most_frequent"))]
        ),
        "Multinomial Naive Bayes": Pipeline(
            [("tfidf", TfidfVectorizer()), ("classifier", MultinomialNB())]
        ),
        "Logistic Regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
    }
    scoring = {
        "accuracy": "accuracy",
        "spam_precision": make_scorer(precision_score, pos_label=1, zero_division=0),
        "spam_recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "spam_f1": make_scorer(f1_score, pos_label=1, zero_division=0),
    }
    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison_rows = []
    for model_name, model in models.items():
        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cross_validation,
            scoring=scoring,
            return_train_score=False,
        )
        row = {"model": model_name}
        for metric_name in scoring:
            fold_scores = scores[f"test_{metric_name}"]
            row[f"{metric_name}_mean"] = float(np.mean(fold_scores))
            row[f"{metric_name}_std"] = float(np.std(fold_scores))
        comparison_rows.append(row)

    comparison = pd.DataFrame(comparison_rows)
    print("\nFive-fold cross-validation comparison:")
    print(comparison.round(4).to_string(index=False))
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    figure_metrics = ["accuracy", "spam_precision", "spam_recall", "spam_f1"]
    positions = np.arange(len(comparison))
    bar_width = 0.19
    plt.figure(figsize=(10, 6))
    for metric_index, metric_name in enumerate(figure_metrics):
        plt.bar(
            positions + (metric_index - 1.5) * bar_width,
            comparison[f"{metric_name}_mean"],
            bar_width,
            label=metric_name.replace("spam_", "").replace("_", " ").title(),
        )
    plt.xticks(positions, comparison["model"], rotation=12, ha="right")
    plt.ylim(0, 1)
    plt.title("Mean Five-Fold Cross-Validation Scores")
    plt.xlabel("Model")
    plt.ylabel("Mean score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close()

    best_row = comparison.sort_values(
        ["spam_f1_mean", "spam_recall_mean"], ascending=False
    ).iloc[0]
    best_model_name = best_row["model"]
    best_model = models[best_model_name]
    best_model.fit(X_train, y_train)
    print(
        f"\nSelected model: {best_model_name} "
        f"(CV spam F1={best_row['spam_f1_mean']:.4f}, "
        f"spam recall={best_row['spam_recall_mean']:.4f})."
    )

    # The held-out test data is used only after cross-validation selects a model.
    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)
    accuracy = accuracy_score(y_test, predictions)
    spam_precision = precision_score(y_test, predictions, pos_label=1, zero_division=0)
    spam_recall = recall_score(y_test, predictions, pos_label=1, zero_division=0)
    spam_f1 = f1_score(y_test, predictions, pos_label=1, zero_division=0)
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["ham", "spam"],
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    print("\nFinal held-out test metrics:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Spam precision: {spam_precision:.4f}")
    print(f"Spam recall: {spam_recall:.4f}")
    print(f"Spam F1-score: {spam_f1:.4f}")
    print("\nClassification report:\n", report)
    print("Confusion matrix [ [TN, FP], [FN, TP] ]:\n", matrix)
    print(f"TN={tn} (correctly predicted ham)")
    print(f"FP={fp} (ham incorrectly predicted as spam)")
    print(f"FN={fn} (spam incorrectly predicted as ham)")
    print(f"TP={tp} (correctly predicted spam)")

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Ham", "Spam"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix - Held-Out Test Set")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    misclassified_rows = []
    class_names = {0: "ham", 1: "spam"}
    for position, (message, actual, predicted) in enumerate(zip(X_test, y_test, predictions)):
        if actual == predicted:
            continue
        predicted_index = list(best_model.classes_).index(predicted)
        error_type = "False Positive" if actual == 0 else "False Negative"
        misclassified_rows.append(
            {
                "message": mask_sensitive_information(message),
                "actual_label": class_names[int(actual)],
                "predicted_label": class_names[int(predicted)],
                "prediction_probability": float(probabilities[position, predicted_index]),
                "error_type": error_type,
            }
        )
    misclassified = pd.DataFrame(
        misclassified_rows,
        columns=["message", "actual_label", "predicted_label", "prediction_probability", "error_type"],
    )
    misclassified.to_csv(RESULTS_DIR / "misclassified_messages.csv", index=False)
    print(f"\nMisclassified messages saved (all examples): {len(misclassified)}")
    displayed_examples = []
    for error_type in ["False Positive", "False Negative"]:
        displayed_examples.extend(
            misclassified.loc[misclassified["error_type"] == error_type].head(5).to_dict("records")
        )
    for example in displayed_examples:
        print(
            f"{example['error_type']}: {example['message']} | "
            f"actual={example['actual_label']} | predicted={example['predicted_label']} | "
            f"prediction probability={example['prediction_probability']:.4f}"
        )
    if len(misclassified) < 3:
        print("Fewer than three test messages were misclassified; all available errors are shown.")

    metrics_text = [
        f"Selected model: {best_model_name}",
        f"Cross-validation spam F1 mean: {best_row['spam_f1_mean']:.6f}",
        f"Cross-validation spam F1 standard deviation: {best_row['spam_f1_std']:.6f}",
        f"Cross-validation spam recall mean: {best_row['spam_recall_mean']:.6f}",
        f"Test accuracy: {accuracy:.6f}",
        f"Test spam precision: {spam_precision:.6f}",
        f"Test spam recall: {spam_recall:.6f}",
        f"Test spam F1-score: {spam_f1:.6f}",
        f"Test samples: {len(y_test)}",
        f"Confusion matrix [[TN, FP], [FN, TP]]: {matrix.tolist()}",
        f"TN (correctly predicted ham): {tn}",
        f"FP (ham incorrectly predicted as spam): {fp}",
        f"FN (spam incorrectly predicted as ham): {fn}",
        f"TP (correctly predicted spam): {tp}",
        "\nClassification report:\n" + report,
        "False positives block genuine messages; false negatives allow spam messages through.",
        f"On this test split, there were {fp} false positives and {fn} false negatives. The acceptable balance depends on whether blocking genuine messages or allowing spam is more costly for the intended use.",
    ]
    (RESULTS_DIR / "final_metrics.txt").write_text("\n".join(metrics_text), encoding="utf-8")

    eda_text = [
        f"Original rows in supplied file: {original_size}",
        f"Supplied label counts: ham={int(initial_counts.get('ham', 0))}, spam={int(initial_counts.get('spam', 0))}",
        f"Missing messages: {missing_message_count}",
        f"Empty messages: {empty_message_count}",
        f"Whitespace-only messages: {whitespace_message_count}",
        f"Rows participating in exact duplicate texts: {exact_duplicate_count}",
        f"Rows removed due to conflicting labels: {conflicting_row_count}",
        f"Cleaned rows: {cleaned_size}",
        f"Training rows: {len(X_train)}",
        f"Testing rows: {len(X_test)}",
        "\nMessage lengths (characters):",
        length_summary.to_string(float_format=lambda value: f"{value:.2f}"),
        "\nFindings:",
        *[f"- {finding}" for finding in findings],
        "\nThe assignment describes 5,574 original messages (4,827 ham and 747 spam). The supplied workspace file contains the counts reported above; it was not modified or supplemented.",
    ]
    (RESULTS_DIR / "eda_results.txt").write_text("\n".join(eda_text), encoding="utf-8")
    joblib.dump(best_model, PROJECT_DIR / "model.joblib")
    print(f"\nSaved model: {PROJECT_DIR / 'model.joblib'}")
    print("Accuracy alone can hide poor spam detection: a model can score well by favoring the much more common ham class. Spam precision, recall, and F1 show the spam-specific trade-off.")


if __name__ == "__main__":
    main()