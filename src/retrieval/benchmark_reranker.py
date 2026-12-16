from time import perf_counter

from .corpus import load_corpus
from .tfidf_retriever import TFIDFRetriever
from .bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from .hybrid_retriever import HybridRetriever
from .evidence_reranker import EvidenceReranker


chunks = load_corpus()

tfidf = TFIDFRetriever(chunks)
bm25 = BM25Retriever(chunks)
semantic = SemanticRetriever(chunks)

hybrid = HybridRetriever(tfidf, bm25, semantic)
reranker = EvidenceReranker()

# Warm-up
hybrid.search("type 2 diabetes")

queries = [
    "metformin HbA1c reduction",
    "semaglutide weight loss",
    "empagliflozin kidney function eGFR",
    "gastrointestinal adverse effects of semaglutide",
    "cardiovascular outcomes in older adults"
]

latencies = []

for query in queries:

    print("\n" + "=" * 70)
    print("QUERY:", query)
    print("Query entities:", reranker.get_query_entities(query))

    start = perf_counter()

    candidates = hybrid.search(
        query,
        top_k=30,
        candidate_k=30,
        max_per_document=None
    )

    results = reranker.rerank(
        query,
        candidates,
        top_k=5,
        max_per_document=2
    )

    elapsed = perf_counter() - start
    latencies.append(elapsed)

    print(f"Retrieval time: {elapsed:.6f} seconds")

    for result in results:

        print("\nRank:", result["rank"])
        print("Original rank:", result["original_rank"])
        print("Document:", result["document_id"])
        print("Section:", result["section_heading"])

        print(f"Original score: {result['original_score']:.6f}")
        print(f"Reranked score: {result['score']:.6f}")

        print("Matched entities:", result["matched_entities"])
        print("Entity coverage:", result["entity_coverage"])
        print("Section weight:", result["section_weight"])

        print("Evidence:", result["text"][:300])
        print("Source:", result["source_url"])

    assert len(results) == 5

    assert len({
        result["chunk_id"] for result in results
    }) == 5

    assert all(
        results[i]["score"] >= results[i + 1]["score"]
        for i in range(len(results) - 1)
    )

    assert all(
        0 <= result["entity_coverage"] <= 1
        for result in results
    )

    for document_id in {
        result["document_id"] for result in results
    }:
        assert sum(
            result["document_id"] == document_id
            for result in results
        ) <= 2

print("\n========== SUMMARY ==========")

print(
    f"Average query latency: "
    f"{sum(latencies) / len(latencies) * 1000:.3f} ms"
)

print("All reranking assertions passed.")
