from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from .query_classifier import QueryClassifier


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "intent"

OUTPUT_DIR = ROOT / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")


LABELS = [
    "exact",
    "semantic",
    "temporal",
    "relationship",
    "general"
]


# Dataset validation
assert len(train) == 400
assert len(validation) == 100
assert len(test) == 100

train_queries = set(train["query"].str.lower())
validation_queries = set(validation["query"].str.lower())
test_queries = set(test["query"].str.lower())

assert not train_queries & validation_queries
assert not train_queries & test_queries
assert not validation_queries & test_queries

for df in [train, validation, test]:

    assert not df.isnull().any().any()

    assert df["query"].str.lower().is_unique

    assert set(df["label"]) == set(LABELS)

    assert df["label"].value_counts().nunique() == 1

print("All dataset validation assertions passed.")


# Rule-based classification baseline
classifier = QueryClassifier()

test["prediction"] = test["query"].apply(
    classifier.classify
)

accuracy = accuracy_score(
    test["label"],
    test["prediction"]
)

print("\n========== BASELINE RESULTS ==========")

print(f"Accuracy: {accuracy:.4f}")

print("\nClassification report:")

print(classification_report(
    test["label"],
    test["prediction"],
    labels=LABELS,
    zero_division=0
))

matrix = confusion_matrix(
    test["label"],
    test["prediction"],
    labels=LABELS
)

matrix_df = pd.DataFrame(
    matrix,
    index=LABELS,
    columns=LABELS
)

print("\nConfusion matrix:")
print(matrix_df)

print("\nMisclassified examples:")

errors = test[
    test["label"] != test["prediction"]
]

print(errors.head(15).to_string(index=False))


# Save results
test.to_csv(
    OUTPUT_DIR / "intent_baseline_predictions.csv",
    index=False
)

matrix_df.to_csv(
    OUTPUT_DIR / "intent_baseline_confusion_matrix.csv"
)

report = classification_report(
    test["label"],
    test["prediction"],
    labels=LABELS,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "intent_baseline_metrics.csv"
)

print("\nBaseline evaluation results saved.")