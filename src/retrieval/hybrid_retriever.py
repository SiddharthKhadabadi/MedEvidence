
from collections import defaultdict


class HybridRetriever:

    def __init__(
        self,
        tfidf_retriever,
        bm25_retriever,
        semantic_retriever,
        rrf_k=60
    ):

        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")

        self.retrievers = {
            "tfidf": tfidf_retriever,
            "bm25": bm25_retriever,
            "semantic": semantic_retriever
        }

        self.rrf_k = rrf_k

    def search(
        self,
        query,
        top_k=5,
        max_per_document=None,
        candidate_k=30,
        weights=None
    ):

        if not query.strip() or top_k <= 0:
            return []

        if candidate_k <= 0:
            return []

        if weights is None:

            weights = {
                "tfidf": 1.0,
                "bm25": 1.0,
                "semantic": 1.0
            }

        if any(weight < 0 for weight in weights.values()):
            raise ValueError("Weights cannot be negative.")

        fused_scores = defaultdict(float)

        candidates = {}

        method_ranks = defaultdict(dict)

        method_scores = defaultdict(dict)

        # Retrieve candidates using each algorithm.
        for method, retriever in self.retrievers.items():

            weight = weights.get(method, 0)

            if weight == 0:
                continue

            results = retriever.search(
                query,
                top_k=candidate_k,
                max_per_document=3
            )

            for result in results:

                chunk_id = result["chunk_id"]

                rank = result["rank"]

                # Reciprocal Rank Fusion.
                fused_scores[chunk_id] += (
                    weight / (self.rrf_k + rank)
                )

                candidates[chunk_id] = result

                method_ranks[chunk_id][method] = rank

                method_scores[chunk_id][method] = (
                    result["score"]
                )

        ranked_ids = sorted(
            fused_scores,
            key=lambda chunk_id: (
                -fused_scores[chunk_id],
                chunk_id
            )
        )

        results = []

        document_counts = defaultdict(int)

        for chunk_id in ranked_ids:

            chunk = candidates[chunk_id]

            document_id = chunk["document_id"]

            if (
                max_per_document is not None
                and document_counts[document_id]
                >= max_per_document
            ):
                continue

            results.append({
                **chunk,
                "score": float(fused_scores[chunk_id]),
                "retrieval_method": "hybrid",
                "rank": len(results) + 1,
                "method_ranks": method_ranks[chunk_id],
                "method_scores": method_scores[chunk_id]
            })

            document_counts[document_id] += 1

            if len(results) >= top_k:
                break

        return results
