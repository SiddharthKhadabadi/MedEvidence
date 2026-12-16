import json

from pathlib import Path
from time import perf_counter

from sklearn.metrics import (
    accuracy_score,
    classification_report
)

from .contradiction_detector import (
    ContradictionDetector
)


ROOT = Path(__file__).resolve().parents[2]


def main():

    print("Loading contradiction detector...")

    detector = ContradictionDetector()

    test_cases = [

        (
            "Metformin reduced HbA1c.",
            "Metformin lowered HbA1c.",
            "consistent"
        ),

        (
            "Semaglutide reduced body weight.",
            "Semaglutide increased body weight.",
            "potential_contradiction"
        ),

        (
            "Empagliflozin reduced albuminuria.",
            "Empagliflozin reduced cardiovascular "
            "mortality.",
            "contextual_difference"
        ),

        (
            "Metformin reduced HbA1c in older adults.",
            "Metformin reduced HbA1c in children.",
            "contextual_difference"
        ),

        (
            "Empagliflozin reduced eGFR during "
            "the first week.",
            "Empagliflozin preserved kidney "
            "function over two years.",
            "contextual_difference"
        ),

        (
            "Semaglutide reduced body weight in mice.",
            "Semaglutide reduced body weight in humans.",
            "contextual_difference"
        ),

        (
            "Metformin reduced HbA1c after 12 weeks.",
            "Metformin increased HbA1c after 52 weeks.",
            "contextual_difference"
        ),

        (
            "Metformin monotherapy reduced HbA1c.",
            "Metformin combination therapy "
            "reduced HbA1c.",
            "contextual_difference"
        ),

        (
            "Metformin did not reduce HbA1c.",
            "Metformin reduced HbA1c.",
            "potential_contradiction"
        ),

        (
            "Semaglutide may reduce body weight.",
            "Semaglutide reduced body weight.",
            "insufficient_information"
        ),

        (
            "Metformin reduced HbA1c.",
            "Empagliflozin reduced HbA1c.",
            "contextual_difference"
        ),

        (
            "Metformin increased fasting blood glucose.",
            "Metformin decreased fasting blood glucose.",
            "potential_contradiction"
        ),

        (
            "Semaglutide reduced body weight "
            "in adults.",
            "Semaglutide reduced body weight "
            "in older adults.",
            "insufficient_information"
        )
    ]

    expected_labels = []

    predicted_labels = []

    reports = []

    # Warm-up
    detector.compare(
        "Metformin reduced HbA1c.",
        "Metformin lowered HbA1c."
    )

    start = perf_counter()

    for index, (a, b, expected) in enumerate(
        test_cases,
        start=1
    ):

        result = detector.compare(a, b)

        expected_labels.append(expected)

        predicted_labels.append(
            result["label"]
        )

        print("\n" + "=" * 70)

        print("TEST:", index)

        print("Statement A:", a)

        print("Statement B:", b)

        print("\nClaim A:", result["claim_a"])

        print("Claim B:", result["claim_b"])

        print(
            "\nContext differences:",
            result["context_differences"]
        )

        print(
            "Raw NLI:",
            result["nli_forward"]["label"]
        )

        print(
            "Raw NLI confidence:",
            round(
                result["nli_forward"]["confidence"],
                6
            )
        )

        print("Expected:", expected)

        print("Predicted:", result["label"])

        print("Reason:", result["reason"])

        print(
            "Correct:",
            result["label"] == expected
        )

        assert result["label"] in {
            "consistent",
            "potential_contradiction",
            "contextual_difference",
            "insufficient_information"
        }

        if result["context_differences"]:

            assert (
                result["label"]
                == "contextual_difference"
            )

        reports.append({
            **result,
            "expected_label": expected,
            "correct": result["label"] == expected
        })

    elapsed = perf_counter() - start

    accuracy = accuracy_score(
        expected_labels,
        predicted_labels
    )

    print("\n========== EVALUATION ==========")

    print("Accuracy:", accuracy)

    print(
        classification_report(
            expected_labels,
            predicted_labels,
            zero_division=0
        )
    )

    print(
        "Average latency:",
        round(
            elapsed * 1000 / len(test_cases),
            3
        ),
        "ms"
    )

    output_dir = ROOT / "evaluation"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_dir / "contradiction_test_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "accuracy": accuracy,
                "test_cases": len(test_cases),
                "results": reports
            },
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nAll functional assertions passed.")

    print("Contradiction evaluation results saved.")


if __name__ == "__main__":
    main()
