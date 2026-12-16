from time import perf_counter

from .corpus import load_corpus

from .tfidf_retriever import TFIDFRetriever

from .bm25_retriever import BM25Retriever

from .semantic_retriever import SemanticRetriever

from .hybrid_retriever import HybridRetriever

from .adaptive_retriever import AdaptiveRetriever

from src.understanding.hybrid_classifier import (
    HybridQueryClassifier
)


def main():

    chunks = load_corpus()

    tfidf = TFIDFRetriever(chunks)

    bm25 = BM25Retriever(chunks)

    semantic = SemanticRetriever(chunks)

    hybrid_retriever = HybridRetriever(
        tfidf,
        bm25,
        semantic
    )

    classifier = HybridQueryClassifier()

    adaptive = AdaptiveRetriever(
        hybrid_retriever,
        corpus_size=len(chunks),
        classifier=classifier
    )

    # Warm-up
    adaptive.search(
        "How does metformin affect blood sugar?"
    )

    queries = [
        "metformin HbA1c reduction",

        "Tell me whether semaglutide helps with weight loss",

        "semaglutide studies published after 2022",

        "Compare metformin and empagliflozin",

        "Contrast the effects of metformin and semaglutide",

        "How are empagliflozin and kidney function connected?",

        "type 2 diabetes research"
    ]

    latencies = []

    for query in queries:

        print("\n" + "=" * 70)

        print("QUERY:", query)

        classification = classifier.predict(query)

        start = perf_counter()

        response = adaptive.search(
            query,
            top_k=5
        )

        elapsed = perf_counter() - start

        latencies.append(elapsed * 1000)

        print(
            "Rule prediction:",
            classification["rule_prediction"]
        )

        print(
            "Transformer prediction:",
            classification["transformer_prediction"]
        )

        print(
            "Classification method:",
            classification["method"]
        )

        print("Final intent:", response["intent"])

        print("Weights:", response["weights"])

        print("Year range:", response["year_range"])

        print(
            f"Retrieval latency: "
            f"{elapsed * 1000:.3f} ms"
        )

        results = response["results"]

        print("Results returned:", len(results))

        for result in results:

            print("\nRank:", result["rank"])

            print("Document:", result["document_id"])

            print("Year:", result["year"])

            print("Section:", result["section_heading"])

            print("Evidence:", result["text"][:250])

            print("Source:", result["source_url"])

        assert response["intent"] == (
            classification["label"]
        )

        assert 0 < len(results) <= 5

        assert len({
            result["chunk_id"]
            for result in results
        }) == len(results)

        if response["year_range"] is not None:

            start_year, end_year = (
                response["year_range"]
            )

            for result in results:

                year = int(result["year"])

                if start_year is not None:
                    assert year >= start_year

                if end_year is not None:
                    assert year <= end_year

    assert adaptive.search("")["results"] == []

    print("\n========== SUMMARY ==========")

    print(
        f"Average retrieval latency: "
        f"{sum(latencies) / len(latencies):.3f} ms"
    )

    print("All integration assertions passed.")


if __name__ == "__main__":
    main()
