import json

from pathlib import Path

from src.retrieval.corpus import load_corpus

from src.retrieval.tfidf_retriever import (
    TFIDFRetriever
)

from src.retrieval.bm25_retriever import (
    BM25Retriever
)

from src.retrieval.semantic_retriever import (
    SemanticRetriever
)

from src.retrieval.hybrid_retriever import (
    HybridRetriever
)

from src.retrieval.adaptive_retriever import (
    AdaptiveRetriever
)

from src.understanding.hybrid_classifier import (
    HybridQueryClassifier
)

from .reasoning_engine import ReasoningEngine


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "evaluation"


def main():

    print("Initialising retrieval system...")

    chunks = load_corpus()

    tfidf = TFIDFRetriever(chunks)

    bm25 = BM25Retriever(chunks)

    semantic = SemanticRetriever(chunks)

    hybrid = HybridRetriever(
        tfidf,
        bm25,
        semantic
    )

    adaptive = AdaptiveRetriever(
        hybrid,
        corpus_size=len(chunks),
        classifier=HybridQueryClassifier()
    )

    engine = ReasoningEngine(adaptive)

    # Warm-up
    engine.investigate(
        "metformin HbA1c reduction"
    )

    test_cases = [
        (
            "metformin HbA1c reduction",
            1
        ),
        (
            "Compare metformin and semaglutide",
            2
        ),
        (
            "Compare metformin and empagliflozin "
            "in terms of HbA1c and kidney function",
            4
        ),
        (
            "Semaglutide effects on HbA1c "
            "and body weight",
            2
        ),
        (
            "Compare metformin and semaglutide "
            "after 2022",
            2
        ),
        (
            "Compare metformin and empagliflozin "
            "for HbA1c in older adults",
            2
        ),
        (
            "metformin studies published after 2099",
            1
        ),
        (
            "",
            0
        )
    ]

    reports = []

    for query, expected_steps in test_cases:

        print("\n" + "=" * 70)

        print("QUERY:", query)

        result = engine.investigate(query)

        summary = result["summary"]

        print("\nInvestigation summary:")

        for key, value in summary.items():

            print(f"{key}: {value}")

        for finding in result["findings"]:

            print("\nSTEP:", finding["step_id"])

            print("Subquery:", finding["query"])

            print("Status:", finding["status"])

            print(
                "Candidates:",
                finding["candidate_count"]
            )

            print(
                "Selected evidence:",
                finding["evidence_count"]
            )

            print(
                "Evidence IDs:",
                finding["evidence_ids"]
            )

            print(
                "Documents:",
                finding["document_ids"]
            )

        print("\n========== EVIDENCE ==========")

        for evidence in result["evidence"]:

            print("\nID:", evidence["evidence_id"])

            print("Document:", evidence["document_id"])

            print("Year:", evidence["year"])

            print("Section:", evidence["section_heading"])

            print(
                "Supporting steps:",
                evidence["supporting_steps"]
            )

            print("Text:", evidence["text"][:350])

            print("Source:", evidence["source_url"])

        print("\nMissing information:")

        print(result["missing_information"])

        # Structural assertions

        assert summary["total_steps"] == expected_steps

        assert summary["retrieval_operations"] == (
            expected_steps
        )

        assert 0 <= summary["evidence_coverage"] <= 1

        assert len({
            evidence["chunk_id"]
            for evidence in result["evidence"]
        }) == len(result["evidence"])

        evidence_ids = {
            evidence["evidence_id"]
            for evidence in result["evidence"]
        }

        for finding in result["findings"]:

            assert set(
                finding["evidence_ids"]
            ).issubset(evidence_ids)

            assert finding["evidence_count"] <= 3

            assert len(
                finding["document_ids"]
            ) == finding["evidence_count"]

        if "after 2022" in query:

            assert all(
                int(evidence["year"]) > 2022
                for evidence in result["evidence"]
            )

        if "after 2099" in query:

            assert summary["covered_steps"] == 0

            assert len(result["evidence"]) == 0

            assert len(
                result["missing_information"]
            ) == 1

        if not query:

            assert result["evidence"] == []

            assert result["findings"] == []

        reports.append(result)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_DIR / "reasoning_test_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            reports,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== SUMMARY ==========")

    print("Test cases:", len(test_cases))

    print("All reasoning assertions passed.")

    print("Reasoning results saved.")


if __name__ == "__main__":
    main()
