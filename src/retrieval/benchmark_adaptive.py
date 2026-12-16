from time import perf_counter

from .corpus import load_corpus
from .tfidf_retriever import TFIDFRetriever
from .bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from .hybrid_retriever import HybridRetriever
from .adaptive_retriever import AdaptiveRetriever


chunks = load_corpus()

tfidf = TFIDFRetriever(chunks)
bm25 = BM25Retriever(chunks)
semantic = SemanticRetriever(chunks)

hybrid = HybridRetriever(tfidf, bm25, semantic)

adaptive = AdaptiveRetriever(
    hybrid,
    corpus_size=len(chunks)
)

# Warm-up
adaptive.search("type 2 diabetes")

test_cases = [
    (
        "metformin HbA1c reduction",
        "exact"
    ),
    (
        "Can semaglutide help people lose weight?",
        "semantic"
    ),
    (
        "semaglutide studies published after 2022",
        "temporal"
    ),
    (
        "metformin studies published before 2020",
        "temporal"
    ),
    (
        "Compare metformin and empagliflozin",
        "relationship"
    ),
    (
        "relationship between empagliflozin and kidney function",
        "relationship"
    ),
    (
        "type 2 diabetes research",
        "general"
    )
]

latencies = []

for query, expected_intent in test_cases:

    print("\n" + "=" * 70)
    print("QUERY:", query)

    start = perf_counter()

    response = adaptive.search(query, top_k=5)

    elapsed = perf_counter() - start
    latencies.append(elapsed)

    print("Expected intent:", expected_intent)
    print("Predicted intent:", response["intent"])
    print("Retrieval weights:", response["weights"])
    print("Year range:", response["year_range"])
    print(f"Retrieval time: {elapsed * 1000:.3f} ms")

    results = response["results"]

    print("Results returned:", len(results))

    for result in results:

        print("\nRank:", result["rank"])
        print("Document:", result["document_id"])
        print("Title:", result["title"])
        print("Year:", result["year"])
        print("Section:", result["section_heading"])
        print("Matched entities:", result["matched_entities"])
        print(f"Score: {result['score']:.6f}")
        print("Evidence:", result["text"][:300])
        print("Source:", result["source_url"])

    assert response["intent"] == expected_intent
    assert len(results) <= 5

    assert len({
        result["chunk_id"] for result in results
    }) == len(results)

    if expected_intent == "temporal":

        start_year, end_year = response["year_range"]

        for result in results:

            year = int(result["year"])

            if start_year is not None:
                assert year >= start_year

            if end_year is not None:
                assert year <= end_year

    for document_id in {
        result["document_id"] for result in results
    }:

        assert sum(
            result["document_id"] == document_id
            for result in results
        ) <= 2


# Independent temporal parsing checks
temporal = adaptive.temporal_filter

assert temporal.extract_year_range(
    "studies after 2022"
) == (2023, None)

assert temporal.extract_year_range(
    "studies before 2020"
) == (None, 2019)

assert temporal.extract_year_range(
    "studies between 2017 and 2024"
) == (2017, 2024)

assert temporal.extract_year_range(
    "studies since 2020"
) == (2020, None)

# Empty query checks
assert adaptive.search("")["results"] == []

assert adaptive.search(
    "metformin",
    top_k=0
)["results"] == []

print("\n========== SUMMARY ==========")

print(f"Intent classification checks: {len(test_cases)}/7")

print(
    f"Average query latency: "
    f"{sum(latencies) / len(latencies) * 1000:.3f} ms"
)

print("All adaptive retrieval assertions passed.")
