
import time
import numpy as np

from .corpus import load_corpus
from .semantic_retriever import SemanticRetriever


chunks = load_corpus()

start = time.perf_counter()

retriever = SemanticRetriever(chunks)

initialization_time = time.perf_counter() - start


print("\n========== SEMANTIC INDEX ==========")

print("Chunks:", len(chunks))

print("Embedding shape:", retriever.embeddings.shape)

print("Device:", retriever.device)

print(
    "Initialization time:",
    round(initialization_time, 4),
    "seconds"
)


# Warm up the model before measuring latency.
retriever.search("type 2 diabetes", top_k=1)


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

    results = retriever.search(
        query,
        top_k=5,
        max_per_document=2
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

        print("Score:", round(result["score"], 6))

        print("Document:", result["document_id"])

        print("Title:", result["title"])

        print("Category:", result["research_category"])

        print("Section:", result["section_heading"])

        print("Evidence:", result["text"][:300])

        print("Source:", result["source_url"])


    assert len(results) == 5

    assert all(
        np.isfinite(result["score"])
        for result in results
    )

    assert all(
        -1.00001 <= result["score"] <= 1.00001
        for result in results
    )

    assert all(
        results[i]["score"] >= results[i + 1]["score"]
        for i in range(len(results) - 1)
    )

    assert len({
        result["chunk_id"]
        for result in results
    }) == len(results)

    for document_id in {
        result["document_id"]
        for result in results
    }:

        assert sum(
            result["document_id"] == document_id
            for result in results
        ) <= 2


assert retriever.search("") == []

assert retriever.search("   ") == []

assert retriever.search("metformin", top_k=0) == []


print("\n========== SUMMARY ==========")

print(
    "Average query latency:",
    round(
        sum(query_times) / len(query_times) * 1000,
        3
    ),
    "ms"
)

print("\nAll semantic retrieval assertions passed.")


# Additional semantic retrieval examples.
print("\n========== SEMANTIC QUERY EXAMPLES ==========")

semantic_queries = [
    "Does semaglutide help people lose body mass?",
    "Can empagliflozin protect the kidneys?",
    "Does metformin improve long-term blood sugar control?",
    "Which treatments cause digestive problems?",
    "How do astronauts repair satellites?"
]

for query in semantic_queries:

    print("\nQUERY:", query)

    results = retriever.search(
        query,
        top_k=3,
        max_per_document=1
    )

    for result in results:

        print("\nRank:", result["rank"])

        print("Score:", round(result["score"], 6))

        print("Document:", result["document_id"])

        print("Evidence:", result["text"][:300])
