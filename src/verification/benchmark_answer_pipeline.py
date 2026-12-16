import json

from pathlib import Path
from collections import Counter

from src.retrieval.corpus import load_corpus
from src.retrieval.bm25_retriever import BM25Retriever

from src.reasoning.evidence_analyzer import EvidenceAnalyzer
from src.reasoning.answer_generator import AnswerGenerator

from .evidence_verifier import EvidenceVerifier


ROOT = Path(__file__).resolve().parents[2]


def main():

    input_path = (
        ROOT
        / "evaluation"
        / "claim_quality_results.json"
    )

    with open(
        input_path,
        encoding="utf-8"
    ) as file:

        reports = json.load(file)

    print("Initialising BM25 verification retrieval...")

    chunks = load_corpus()

    bm25 = BM25Retriever(chunks)

    print("Initialising verification models...")

    analyzer = EvidenceAnalyzer()

    verifier = EvidenceVerifier(
        bm25,
        analyzer=analyzer
    )

    generator = AnswerGenerator()

    results = []

    status_counts = Counter()

    for report in reports:

        investigation = report["investigation"]

        analysis = report["analysis"]

        quality = report["quality"]

        print("\n" + "=" * 70)

        print("QUERY:", investigation["query"])

        verification = verifier.verify(
            investigation,
            quality
        )

        answer = generator.generate(
            investigation,
            analysis,
            verification
        )

        print("\nVerification summary:")

        for key, value in verification[
            "summary"
        ].items():

            print(f"{key}: {value}")

        print("\nVerification statuses:")

        for claim in verification["findings"]:

            status = claim["verification_status"]

            status_counts.update([status])

            print(
                claim["claim_id"],
                status
            )

        print("\n========== GENERATED ANSWER ==========")

        print(answer["answer"])

        # Functional validation.
        registry = {
            evidence["evidence_id"]: evidence
            for evidence in (
                investigation["evidence"]
                + verification["additional_evidence"]
            )
        }

        for claim in answer["findings"]:

            assert verifier.validate_source(
                claim,
                registry
            )

        for reference_id in answer["references"]:

            assert reference_id in registry

        assert all(
            claim["verification_status"]
            != "unsupported"
            for claim in answer["findings"]
        )

        if (
            not investigation["query"]
            or "after 2099" in investigation["query"]
        ):

            assert not answer["findings"]

        results.append({
            **report,

            "verification": verification,

            "answer": answer
        })

    # Negative control: deliberately alter a claim
    # to test whether source validation rejects it.

    original_report = next(
        (
            report
            for report in reports
            if report["quality"]["accepted"]
        ),
        None
    )

    if original_report is not None:

        original_claim = original_report[
            "quality"
        ]["accepted"][0]

        registry = {
            evidence["evidence_id"]: evidence
            for evidence in original_report[
                "investigation"
            ]["evidence"]
        }

        fabricated_claim = {
            **original_claim,

            "statement": (
                "The treatment eliminated diabetes "
                "in every participant within one day."
            )
        }

        negative_result = verifier.verify_claim(
            fabricated_claim,
            registry,
            []
        )

        assert not negative_result["source_valid"]

        assert (
            negative_result["verification_status"]
            == "unsupported"
        )

        print("\nNegative control passed.")

    output_path = (
        ROOT
        / "evaluation"
        / "answer_pipeline_results.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== FINAL SUMMARY ==========")

    print("Queries:", len(results))

    print(
        "Total recovered claims:",
        sum(
            result["verification"]["summary"][
                "recovered_claims"
            ]
            for result in results
        )
    )

    print(
        "Total generated findings:",
        sum(
            result["answer"]["summary"][
                "finding_count"
            ]
            for result in results
        )
    )

    print("\nVerification status distribution:")

    for status, count in status_counts.items():

        print(f"{status}: {count}")

    print("\nAll answer pipeline assertions passed.")

    print("Answer pipeline results saved.")


if __name__ == "__main__":
    main()
