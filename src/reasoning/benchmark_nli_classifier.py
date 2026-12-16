from time import perf_counter

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from .nli_classifier import NLIClassifier


def main():

    print("Loading NLI classifier...")

    start = perf_counter()

    classifier = NLIClassifier()

    loading_time = perf_counter() - start

    print("Device:", classifier.device)

    print("Labels:", classifier.labels)

    print(
        "Model loading time:",
        round(loading_time, 4),
        "seconds"
    )

    test_cases = [

        (
            "Metformin reduced HbA1c in patients "
            "with type 2 diabetes.",

            "Metformin lowered HbA1c in patients "
            "with type 2 diabetes.",

            "entailment"
        ),

        (
            "Semaglutide reduced body weight "
            "in the study population.",

            "Semaglutide increased body weight "
            "in the same study population.",

            "contradiction"
        ),

        (
            "Empagliflozin reduced albuminuria.",

            "Empagliflozin reduced cardiovascular "
            "mortality.",

            "neutral"
        ),

        (
            "Metformin did not reduce HbA1c "
            "in the study.",

            "Metformin reduced HbA1c "
            "in the study.",

            "contradiction"
        ),

        (
            "Oral semaglutide was associated with "
            "a reduction in body weight.",

            "Body weight decreased among patients "
            "receiving oral semaglutide.",

            "entailment"
        ),

        (
            "Metformin reduced HbA1c "
            "in older adults.",

            "Metformin reduced HbA1c "
            "in children.",

            "neutral"
        ),

        (
            "The treatment reduced HbA1c "
            "by 1 percentage point.",

            "The treatment reduced HbA1c "
            "by 2 percentage points.",

            "contradiction"
        ),

        (
            "Empagliflozin reduced eGFR "
            "during the first week.",

            "Empagliflozin preserved kidney "
            "function over two years.",

            "neutral"
        ),

        (
            "The trial included 200 participants "
            "with type 2 diabetes.",

            "The trial included participants "
            "with type 2 diabetes.",

            "entailment"
        ),

        (
            "Semaglutide reduced body weight "
            "in mice.",

            "Semaglutide reduced body weight "
            "in humans.",

            "neutral"
        ),

        (
            "Metformin increased fasting "
            "blood glucose.",

            "Metformin decreased fasting "
            "blood glucose.",

            "contradiction"
        ),

        (
            "Participants receiving semaglutide "
            "experienced nausea.",

            "Nausea occurred among participants "
            "receiving semaglutide.",

            "entailment"
        )
    ]

    # Warm-up
    classifier.predict(
        "The treatment reduced blood glucose.",
        "Blood glucose decreased."
    )

    pairs = [
        (premise, hypothesis)
        for premise, hypothesis, label
        in test_cases
    ]

    expected_labels = [
        label
        for premise, hypothesis, label
        in test_cases
    ]

    start = perf_counter()

    results = classifier.predict_batch(pairs)

    elapsed = perf_counter() - start

    predicted_labels = []

    for index, (result, expected) in enumerate(
        zip(results, expected_labels),
        start=1
    ):

        predicted_labels.append(
            result["label"]
        )

        print("\n" + "=" * 70)

        print("TEST:", index)

        print("Premise:", result["premise"])

        print(
            "Hypothesis:",
            result["hypothesis"]
        )

        print("Expected:", expected)

        print("Predicted:", result["label"])

        print(
            "Confidence:",
            round(result["confidence"], 6)
        )

        print(
            "Probabilities:",
            {
                label: round(score, 6)
                for label, score
                in result["probabilities"].items()
            }
        )

        print(
            "Correct:",
            result["label"] == expected
        )

        assert result["label"] in {
            "entailment",
            "contradiction",
            "neutral"
        }

        assert abs(
            sum(result["probabilities"].values())
            - 1.0
        ) < 1e-5

        assert 0 <= result["confidence"] <= 1

    labels = [
        "entailment",
        "neutral",
        "contradiction"
    ]

    print("\n========== NLI EVALUATION ==========")

    print(
        "Accuracy:",
        accuracy_score(
            expected_labels,
            predicted_labels
        )
    )

    print("\nClassification report:")

    print(
        classification_report(
            expected_labels,
            predicted_labels,
            labels=labels,
            zero_division=0
        )
    )

    print("Confusion matrix:")

    print("Label order:", labels)

    print(
        confusion_matrix(
            expected_labels,
            predicted_labels,
            labels=labels
        )
    )

    print(
        "\nTotal inference time:",
        round(elapsed * 1000, 3),
        "ms"
    )

    print(
        "Average latency per pair:",
        round(
            elapsed * 1000 / len(test_cases),
            3
        ),
        "ms"
    )

    assert len(results) == len(test_cases)

    assert classifier.predict_batch([]) == []

    print("\nAll NLI functional assertions passed.")


if __name__ == "__main__":
    main()
