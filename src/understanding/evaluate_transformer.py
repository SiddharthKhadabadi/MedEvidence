import json

from pathlib import Path
from time import perf_counter

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from .transformer_classifier import (
    TransformerQueryClassifier
)

from .query_classifier import QueryClassifier


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "intent"

OUTPUT_DIR = ROOT / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


LABELS = [
    "exact",
    "semantic",
    "temporal",
    "relationship",
    "general"
]


def main():

    test = pd.read_csv(DATA_DIR / "test.csv")

    validation = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    print("Loading fine-tuned classifier...")

    start = perf_counter()

    transformer = TransformerQueryClassifier()

    loading_seconds = perf_counter() - start

    baseline = QueryClassifier()

    print("Device:", transformer.device)

    print(
        f"Model loading time: "
        f"{loading_seconds:.4f} seconds"
    )

    # Warm-up
    transformer.predict("type 2 diabetes research")

    predictions = []

    confidences = []

    transformer_latencies = []

    baseline_predictions = []

    baseline_latencies = []

    for query in test["query"]:

        # Rule-based prediction
        start = perf_counter()

        baseline_prediction = baseline.classify(query)

        baseline_elapsed = perf_counter() - start

        baseline_predictions.append(
            baseline_prediction
        )

        baseline_latencies.append(
            baseline_elapsed * 1000
        )

        # Transformer prediction
        start = perf_counter()

        prediction = transformer.predict(query)

        elapsed = perf_counter() - start

        predictions.append(prediction["label"])

        confidences.append(prediction["confidence"])

        transformer_latencies.append(elapsed * 1000)

    test["baseline_prediction"] = baseline_predictions

    test["transformer_prediction"] = predictions

    test["transformer_confidence"] = confidences

    test["baseline_latency_ms"] = baseline_latencies

    test["transformer_latency_ms"] = transformer_latencies

    test["baseline_correct"] = (
        test["label"] == test["baseline_prediction"]
    )

    test["transformer_correct"] = (
        test["label"] == test["transformer_prediction"]
    )

    assert len(test) == 100

    assert set(predictions).issubset(set(LABELS))

    assert test["transformer_confidence"].between(
        0, 1
    ).all()

    print("\n========== TRANSFORMER RESULTS ==========")

    print(
        classification_report(
            test["label"],
            test["transformer_prediction"],
            labels=LABELS,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        test["label"],
        test["transformer_prediction"],
        labels=LABELS
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS
    )

    print("\nConfusion matrix:")

    print(matrix_df)

    baseline_report = classification_report(
        test["label"],
        test["baseline_prediction"],
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    transformer_report = classification_report(
        test["label"],
        test["transformer_prediction"],
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    comparison = pd.DataFrame([
        {
            "model": "rule_based",

            "accuracy": baseline_report["accuracy"],

            "macro_precision":
                baseline_report["macro avg"]["precision"],

            "macro_recall":
                baseline_report["macro avg"]["recall"],

            "macro_f1":
                baseline_report["macro avg"]["f1-score"],

            "average_latency_ms":
                test["baseline_latency_ms"].mean()
        },
        {
            "model": "bert_tiny",

            "accuracy": transformer_report["accuracy"],

            "macro_precision":
                transformer_report["macro avg"]["precision"],

            "macro_recall":
                transformer_report["macro avg"]["recall"],

            "macro_f1":
                transformer_report["macro avg"]["f1-score"],

            "average_latency_ms":
                test["transformer_latency_ms"].mean()
        }
    ])

    print("\n========== MODEL COMPARISON ==========")

    print(comparison.to_string(index=False))

    # Paired error analysis
    improved = test[
        (~test["baseline_correct"])
        & test["transformer_correct"]
    ]

    regressed = test[
        test["baseline_correct"]
        & (~test["transformer_correct"])
    ]

    both_wrong = test[
        (~test["baseline_correct"])
        & (~test["transformer_correct"])
    ]

    both_correct = test[
        test["baseline_correct"]
        & test["transformer_correct"]
    ]

    print("\n========== ERROR ANALYSIS ==========")

    print("Both correct:", len(both_correct))

    print("Corrected by transformer:", len(improved))

    print("New transformer errors:", len(regressed))

    print("Both incorrect:", len(both_wrong))

    columns = [
        "query",
        "label",
        "baseline_prediction",
        "transformer_prediction",
        "transformer_confidence"
    ]

    print("\nExamples corrected by transformer:")

    print(
        improved[columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nExamples where transformer performed worse:")

    print(
        regressed[columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nTransformer misclassifications:")

    print(
        test[~test["transformer_correct"]][columns]
        .head(15)
        .to_string(index=False)
    )

    # Evaluate baseline on validation split as well
    validation_predictions = [
        baseline.classify(query)
        for query in validation["query"]
    ]

    baseline_validation_accuracy = accuracy_score(
        validation["label"],
        validation_predictions
    )

    print(
        "\nBaseline validation accuracy:",
        baseline_validation_accuracy
    )

    # Save experimental results
    test.to_csv(
        OUTPUT_DIR / "intent_transformer_predictions.csv",
        index=False
    )

    matrix_df.to_csv(
        OUTPUT_DIR / "intent_transformer_confusion_matrix.csv"
    )

    pd.DataFrame(
        transformer_report
    ).transpose().to_csv(
        OUTPUT_DIR / "intent_transformer_metrics.csv"
    )

    comparison.to_csv(
        OUTPUT_DIR / "intent_model_comparison.csv",
        index=False
    )

    report = {
        "device": transformer.device,

        "test_examples": len(test),

        "model_loading_seconds": loading_seconds,

        "baseline_validation_accuracy":
            baseline_validation_accuracy,

        "both_correct": len(both_correct),

        "corrected_by_transformer": len(improved),

        "new_transformer_errors": len(regressed),

        "both_incorrect": len(both_wrong),

        "average_transformer_confidence": float(
            test["transformer_confidence"].mean()
        )
    }

    with open(
        OUTPUT_DIR / "intent_evaluation_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nAll evaluation assertions passed.")

    print("Evaluation results saved.")


if __name__ == "__main__":
    main()