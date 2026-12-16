import json

from pathlib import Path
from collections import Counter

from .claim_quality_filter import ClaimQualityFilter


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT
    / "evaluation"
    / "evidence_analysis_results.json"
)

OUTPUT_PATH = (
    ROOT
    / "evaluation"
    / "claim_quality_results.json"
)


def main():

    with open(
        INPUT_PATH,
        encoding="utf-8"
    ) as file:

        reports = json.load(file)

    quality_filter = ClaimQualityFilter()

    results = []

    rejection_counts = Counter()

    warning_counts = Counter()

    for report in reports:

        investigation = report["investigation"]

        analysis = report["analysis"]

        result = quality_filter.filter(
            investigation,
            analysis
        )

        print("\n" + "=" * 70)

        print("QUERY:", investigation["query"])

        print("Summary:", result["summary"])

        print("\n========== ACCEPTED ==========")

        for claim in result["accepted"]:

            print("\nClaim:", claim["claim_id"])

            print("Statement:", claim["statement"])

            print("Drugs:", claim["drugs"])

            print("Direction:", claim["direction"])

            print(
                "Matched steps:",
                claim["matched_steps"]
            )

            print("Warnings:", claim["warnings"])

            warning_counts.update(
                claim["warnings"]
            )

            assert claim["matched_steps"]

            assert claim["drugs"]

            assert not claim["rejection_reasons"]

        print("\n========== REJECTED ==========")

        for claim in result["rejected"]:

            print("\nClaim:", claim["claim_id"])

            print("Statement:", claim["statement"])

            print(
                "Reasons:",
                claim["rejection_reasons"]
            )

            rejection_counts.update(
                claim["rejection_reasons"]
            )

            assert claim["rejection_reasons"]

        assert (
            len(result["accepted"])
            + len(result["rejected"])
            == len(analysis["claims"])
        )

        if investigation["query"] == (
            "metformin HbA1c reduction"
        ):

            assert all(
                "metformin" in claim["drugs"]
                for claim in result["accepted"]
            )

        results.append({
            "investigation": investigation,

            "analysis": analysis,

            "quality": result
        })

    total = sum(
        item["quality"]["summary"]["total_claims"]
        for item in results
    )

    accepted = sum(
        item["quality"]["summary"]["accepted_claims"]
        for item in results
    )

    rejected = total - accepted

    print("\n========== SUMMARY ==========")

    print("Test queries:", len(results))

    print("Original claims:", total)

    print("Accepted claims:", accepted)

    print("Rejected claims:", rejected)

    print(
        "Acceptance rate:",
        round(accepted / total, 4)
        if total
        else 0.0
    )

    print("\nRejection reasons:")

    for reason, count in rejection_counts.items():

        print(f"{reason}: {count}")

    print("\nWarnings:")

    for warning, count in warning_counts.items():

        print(f"{warning}: {count}")

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nAll quality filter assertions passed.")

    print("Quality filter results saved.")


if __name__ == "__main__":
    main()
