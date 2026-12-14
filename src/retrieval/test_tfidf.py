
import time

from .corpus import load_corpus

from .tfidf_retriever import TFIDFRetriever


chunks = load_corpus()


print("\n========== CORPUS INFORMATION ==========")

print("Chunks:", len(chunks))


start = time.perf_counter()

retriever = TFIDFRetriever(chunks)

index_time = time.perf_counter() - start


print("\n========== TF-IDF INDEX ==========")

print(
    "Vocabulary size:",
    len(retriever.vectorizer.vocabulary_)
)

print(
    "Matrix shape:",
    retriever.document_vectors.shape
)

print(
    "Non-zero values:",
    retriever.document_vectors.nnz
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

    print(
        "Retrieval time:",
        round(elapsed, 6),
        "seconds"
    )

    for result in results:

        print(
            "\nRank:", result["rank"]
        )

        print(
            "Score:",
            round(result["score"], 6)
        )

        print(
            "Document:",
            result["document_id"]
        )

        print(
            "Title:",
            result["title"]
        )

        print(
            "Category:",
            result["research_category"]
        )

        print(
            "Section:",
            result["section_heading"]
        )

        print(
            "Evidence:",
            result["text"][:300]
        )

        print(
            "Source:",
            result["source_url"]
        )

    assert len(results) <= 5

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


print("\nAll TF-IDF retrieval assertions passed.")
