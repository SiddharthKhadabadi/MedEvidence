
import time

from .corpus import load_corpus
from .tfidf_retriever import TFIDFRetriever
from .bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from .hybrid_retriever import HybridRetriever


chunks = load_corpus()

tfidf = TFIDFRetriever(chunks)

bm25 = BM25Retriever(chunks)

semantic = SemanticRetriever(chunks)

hybrid = HybridRetriever(
    tfidf,
    bm25,
    semantic
)

# Warm up the retrieval system.
hybrid.search("type 2 diabetes", top_k=1)


queries = [
    "metformin HbA1c reduction",
    "semaglutide weight loss",
    "empagliflozin kidney function eGFR",
    "gastrointestinal adverse effects of semaglutide",
    "cardiovascular outcomes in older adults"
]


query_times = []


for query in queries:

    print("\n" + "=" * 70)

    print("QUERY:", query)

    start = time.perf_counter()

    results = hybrid.search(
        query,
        top_k=5,
        max_per_document=2,
        candidate_k=30
    )

    elapsed = time.perf_counter() - start

    query_times.append(elapsed)

    print(
        "Retrieval time:",
        round(elapsed, 6),
        "seconds"
    )

    for result in results:

        print("\nRank:", result["rank"])

        print("Fusion score:", round(result["score"], 6))

        print("Individual ranks:", result["method_ranks"])

        print("Individual scores:", result["method_scores"])

        print("Document:", result["document_id"])

        print("Title:", result["title"])

        print("Category:", result["research_category"])

        print("Section:", result["section_heading"])

        print("Evidence:", result["text"][:300])

        print("Source:", result["source_url"])

        # Verify the fusion score.
        expected_score = sum(
            1 / (60 + rank)
            for rank in result["method_ranks"].values()
        )

        assert abs(
            result["score"] - expected_score
        ) < 1e-9

    assert len(results) == 5

    assert len({
        result["chunk_id"]
        for result in results
    }) == len(results)

    assert all(
        result["score"] > 0
        for result in results
    )

    assert all(
        results[i]["score"] >= results[i + 1]["score"]
        for i in range(len(results) - 1)
    )

    for document_id in {
        result["document_id"]
        for result in results
    }:

        assert sum(
            result["document_id"] == document_id
            for result in results
        ) <= 2


assert hybrid.search("") == []

assert hybrid.search("metformin", top_k=0) == []


# Test configurable retrieval weights.
weighted_results = hybrid.search(
    "semaglutide weight loss",
    top_k=5,
    weights={
        "tfidf": 0,
        "bm25": 0,
        "semantic": 1
    }
)

assert len(weighted_results) == 5

assert all(
    set(result["method_ranks"]) == {"semantic"}
    for result in weighted_results
)


print("\n========== SUMMARY ==========")

print(
    "Average query latency:",
    round(
        sum(query_times) / len(query_times) * 1000,
        3
    ),
    "ms"
)

print("\nAll hybrid retrieval assertions passed.")
