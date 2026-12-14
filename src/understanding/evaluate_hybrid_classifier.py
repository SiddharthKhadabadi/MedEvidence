from pathlib import Path
from time import perf_counter

import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from .hybrid_classifier import HybridQueryClassifier


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "intent"

OUTPUT_DIR = ROOT / "evaluation"

LABELS = [
    "exact",
    "semantic",
    "temporal",
    "relationship",
    "general"
]


def main():

    classifier = HybridQueryClassifier()

    classifier.predict(
        "How does metformin affect blood sugar?"
    )

    comparison_rows = []

    for split in ["validation", "test"]:

        df = pd.read_csv(
            DATA_DIR / f"{split}.csv"
        )

        predictions = []

        methods = []

        latencies = []

        for query in df["query"]:

            start = perf_counter()

            result = classifier.predict(query)

            elapsed = perf_counter() - start

            predictions.append(result["label"])

            methods.append(result["method"])

            latencies.append(elapsed * 1000)

        df["prediction"] = predictions

        df["classification_method"] = methods

        df["latency_ms"] = latencies

        assert len(df) == 100

        assert set(predictions).issubset(
            set(LABELS)
        )

        report = classification_report(
            df["label"],
            df["prediction"],
            labels=LABELS,
            output_dict=True,
            zero_division=0
        )

        print(f"\n========== {split.upper()} ==========")

        print(classification_report(
            df["label"],
            df["prediction"],
            labels=LABELS,
            zero_division=0
        ))

        matrix = confusion_matrix(
            df["label"],
            df["prediction"],
            labels=LABELS
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=LABELS,
            columns=LABELS
        )

        print("\nConfusion matrix:")

        print(matrix_df)

        print("\nClassification methods:")

        print(
            df["classification_method"]
            .value_counts()
        )

        print(
            f"\nAverage latency: "
            f"{df['latency_ms'].mean():.6f} ms"
        )

        errors = df[
            df["label"] != df["prediction"]
        ]

        print("\nMisclassified examples:")

        print(
            errors[
                [
                    "query",
                    "label",
                    "prediction",
                    "classification_method"
                ]
            ].head(15).to_string(index=False)
        )

        df.to_csv(
            OUTPUT_DIR /
            f"intent_hybrid_{split}_predictions.csv",
            index=False
        )

        matrix_df.to_csv(
            OUTPUT_DIR /
            f"intent_hybrid_{split}_confusion_matrix.csv"
        )

        pd.DataFrame(
            report
        ).transpose().to_csv(
            OUTPUT_DIR /
            f"intent_hybrid_{split}_metrics.csv"
        )

        comparison_rows.append({
            "split": split,
            "model": "hybrid_classifier",
            "accuracy": report["accuracy"],
            "macro_precision":
                report["macro avg"]["precision"],
            "macro_recall":
                report["macro avg"]["recall"],
            "macro_f1":
                report["macro avg"]["f1-score"],
            "average_latency_ms":
                df["latency_ms"].mean()
        })

    hybrid_results = pd.DataFrame(
        comparison_rows
    )

    hybrid_results.to_csv(
        OUTPUT_DIR / "intent_hybrid_summary.csv",
        index=False
    )

    # Compare all three classifiers on the test split
    previous_comparison = pd.read_csv(
        OUTPUT_DIR / "intent_model_comparison.csv"
    )

    hybrid_test = hybrid_results[
        hybrid_results["split"] == "test"
    ].drop(columns=["split"])

    comparison = pd.concat(
        [previous_comparison, hybrid_test],
        ignore_index=True
    )

    print("\n========== FINAL COMPARISON ==========")

    print(comparison.to_string(index=False))

    comparison.to_csv(
        OUTPUT_DIR / "intent_final_comparison.csv",
        index=False
    )

    print("\nAll hybrid classifier assertions passed.")


if __name__ == "__main__":
    main()