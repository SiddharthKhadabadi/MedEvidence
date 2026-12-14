from src.understanding.query_classifier import QueryClassifier

from .temporal_filter import TemporalFilter
from .evidence_reranker import EvidenceReranker


class AdaptiveRetriever:

    WEIGHTS = {
        "exact": {
            "tfidf": 1.5,
            "bm25": 2.0,
            "semantic": 0.5
        },
        "semantic": {
            "tfidf": 0.5,
            "bm25": 1.0,
            "semantic": 2.0
        },
        "temporal": {
            "tfidf": 1.0,
            "bm25": 1.0,
            "semantic": 1.0
        },
        "relationship": {
            "tfidf": 0.5,
            "bm25": 1.0,
            "semantic": 2.0
        },
        "general": {
            "tfidf": 1.0,
            "bm25": 1.0,
            "semantic": 1.0
        }
    }

    def __init__(
        self,
        hybrid_retriever,
        corpus_size,
        classifier=None
    ):

        self.hybrid = hybrid_retriever
        self.corpus_size = corpus_size

        self.classifier = (
            classifier
            if classifier is not None
            else QueryClassifier()
        )

        self.temporal_filter = TemporalFilter()
        self.reranker = EvidenceReranker()

    def search(self, query, top_k=5, max_per_document=2):

        intent = self.classifier.classify(query)

        weights = self.WEIGHTS.get(
            intent,
            self.WEIGHTS["general"]
        )

        response = {
            "query": query,
            "intent": intent,
            "weights": weights,
            "year_range": None,
            "results": []
        }

        if not query.strip() or top_k <= 0:
            return response

        candidate_k = max(30, top_k * 3)

        year_range = self.temporal_filter.extract_year_range(
            query
        )

        has_year_filter = year_range != (None, None)

        # Use a wider candidate pool for temporal queries
        # so older documents are not excluded prematurely.
        if has_year_filter:
            candidate_k = self.corpus_size

        candidates = self.hybrid.search(
            query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            max_per_document=None,
            weights=weights
        )

        if has_year_filter:

            response["year_range"] = year_range

            candidates = self.temporal_filter.filter(
                candidates,
                query
            )

        results = self.reranker.rerank(
            query,
            candidates,
            top_k=top_k,
            max_per_document=max_per_document
        )

        for result in results:
            result["retrieval_method"] = "adaptive"
            result["query_intent"] = intent

        response["results"] = results

        return response