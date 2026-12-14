
import time

from .corpus import load_corpus
from .bm25_retriever import BM25Retriever


chunks = load_corpus()

start = time.perf_counter()

retriever = BM25Retriever(chunks)

index_time = time.perf_counter() - start


print("\n========== BM25 INDEX ==========")

print("Chunks:", retriever.corpus_size)

print("Vocabulary:", len(retriever.idf))

print(
    "Average document length:",
    round(retriever.average_document_length, 2)
)

print(
    "Index construction time:",
    round(index_time, 4),
    "seconds"
)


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


    assert 0 < len(results) <= 5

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


assert retriever.search("") == []

assert retriever.search(
    "zzzxxyyqqqnonexistenttoken"
) == []


print("\n========== SUMMARY ==========")

print(
    "Average query latency:",
    round(
        sum(query_times) / len(query_times) * 1000,
        3
    ),
    "ms"
)

print("\nAll BM25 retrieval assertions passed.")
