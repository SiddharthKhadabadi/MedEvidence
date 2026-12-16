import json

from pathlib import Path

from src.retrieval.corpus import load_corpus
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.adaptive_retriever import AdaptiveRetriever

from src.understanding.hybrid_classifier import (
    HybridQueryClassifier
)

from .reasoning_engine import ReasoningEngine
from .evidence_analyzer import EvidenceAnalyzer


ROOT = Path(__file__).resolve().parents[2]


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

    print("Initialising evidence analyzer...")

    analyzer = EvidenceAnalyzer()

    # Warm-up
    analyzer.detector.compare(
        "Metformin reduced HbA1c.",
        "Metformin lowered HbA1c."
    )

    engine.investigate(
        "metformin HbA1c reduction"
    )

    queries = [
        "metformin HbA1c reduction",

        "semaglutide body weight",

        "empagliflozin kidney function",

        "Compare metformin and empagliflozin "
        "in terms of HbA1c and kidney function",

        "Semaglutide effects on HbA1c "
        "and body weight",

        "metformin studies published after 2099",

        ""
    ]

    reports = []

    for query in queries:

        print("\n" + "=" * 70)

        print("QUERY:", query)

        investigation = engine.investigate(query)

        analysis = analyzer.analyze(investigation)

        print("\nReasoning summary:")

        print(investigation["summary"])

        print("\nEvidence analysis summary:")

        for key, value in analysis["summary"].items():

            print(f"{key}: {value}")

        print("\n========== CANDIDATE CLAIMS ==========")

        for claim in analysis["claims"]:

            print("\nClaim ID:", claim["claim_id"])

            print("Evidence:", claim["evidence_id"])

            print("Document:", claim["document_id"])

            print("Statement:", claim["statement"])

            print("Drugs:", claim["drugs"])

            print("Outcomes:", claim["outcomes"])

            print("Direction:", claim["direction"])

            print("Source:", claim["source_url"])

        print("\n========== COMPARISONS ==========")

        for comparison in analysis["comparisons"]:

            print(
                "\nComparison:",
                comparison["comparison_id"]
            )

            print(
                "Claim A:",
                comparison["claim_a"]["statement"]
            )

            print(
                "Claim B:",
                comparison["claim_b"]["statement"]
            )

            print(
                "Documents:",
                comparison["document_a"],
                comparison["document_b"]
            )

            print("Label:", comparison["label"])

            print(
                "Context differences:",
                comparison["context_differences"]
            )

            print("Reason:", comparison["reason"])

        # Validate source traceability.

        evidence_ids = {
            evidence["evidence_id"]
            for evidence in investigation["evidence"]
        }

        claim_ids = {
            claim["claim_id"]
            for claim in analysis["claims"]
        }

        assert len(claim_ids) == len(
            analysis["claims"]
        )

        for claim in analysis["claims"]:

            assert claim["evidence_id"] in evidence_ids

            assert claim["drugs"]

            assert claim["outcomes"]

        for comparison in analysis["comparisons"]:

            assert (
                comparison["document_a"]
                != comparison["document_b"]
            )

            assert comparison["claim_a_id"] in claim_ids

            assert comparison["claim_b_id"] in claim_ids

            assert comparison["evidence_a_id"] in evidence_ids

            assert comparison["evidence_b_id"] in evidence_ids

        assert analysis["summary"]["compared_pairs"] <= 30

        assert sum(
            analysis["summary"]["label_counts"].values()
        ) == len(analysis["comparisons"])

        if not query or "after 2099" in query:

            assert analysis["claims"] == []

            assert analysis["comparisons"] == []

        reports.append({
            "investigation": investigation,
            "analysis": analysis
        })

    output_dir = ROOT / "evaluation"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_dir / "evidence_analysis_results.json",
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

    print("Test queries:", len(queries))

    print(
        "Total candidate claims:",
        sum(
            report["analysis"]["summary"]["claim_count"]
            for report in reports
        )
    )

    print(
        "Total comparisons:",
        sum(
            report["analysis"]["summary"]["compared_pairs"]
            for report in reports
        )
    )

    print(
        "Total potential contradictions:",
        sum(
            len(
                report["analysis"]["potential_contradictions"]
            )
            for report in reports
        )
    )

    print("All evidence analysis assertions passed.")

    print("Evidence analysis results saved.")


if __name__ == "__main__":
    main()
