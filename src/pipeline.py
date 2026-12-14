from time import perf_counter

from src.retrieval.corpus import load_corpus
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.adaptive_retriever import AdaptiveRetriever

from src.understanding.hybrid_classifier import (
    HybridQueryClassifier
)

from src.reasoning.reasoning_engine import ReasoningEngine
from src.reasoning.evidence_analyzer import EvidenceAnalyzer
from src.reasoning.answer_generator import AnswerGenerator

from src.verification.claim_quality_filter import (
    ClaimQualityFilter
)

from src.verification.evidence_verifier import (
    EvidenceVerifier
)


class MedEvidencePipeline:

    def __init__(self):

        start = perf_counter()

        self.chunks = load_corpus()

        self.tfidf = TFIDFRetriever(self.chunks)
        self.bm25 = BM25Retriever(self.chunks)
        self.semantic = SemanticRetriever(self.chunks)

        self.hybrid = HybridRetriever(
            self.tfidf,
            self.bm25,
            self.semantic
        )

        self.classifier = HybridQueryClassifier()

        self.adaptive = AdaptiveRetriever(
            self.hybrid,
            corpus_size=len(self.chunks),
            classifier=self.classifier
        )

        self.engine = ReasoningEngine(
            self.adaptive
        )

        self.analyzer = EvidenceAnalyzer()

        self.quality_filter = ClaimQualityFilter()

        self.verifier = EvidenceVerifier(
            self.bm25,
            analyzer=self.analyzer
        )

        self.generator = AnswerGenerator()

        self.initialisation_seconds = (
            perf_counter() - start
        )

    def investigate(self, query):

        query = query.strip()

        if not query:
            raise ValueError(
                "Please enter a research question."
            )

        start = perf_counter()

        investigation = self.engine.investigate(
            query
        )

        analysis = self.analyzer.analyze(
            investigation
        )

        quality = self.quality_filter.filter(
            investigation,
            analysis
        )

        verification = self.verifier.verify(
            investigation,
            quality
        )

        answer = self.generator.generate(
            investigation,
            analysis,
            verification
        )

        return {
            "query": query,

            "classification":
                self.classifier.predict(query),

            "investigation": investigation,

            "analysis": analysis,

            "quality": quality,

            "verification": verification,

            "answer": answer,

            "latency_ms":
                (perf_counter() - start) * 1000
        }

    def compare_retrieval(
        self,
        query,
        top_k=5
    ):

        if not query.strip():
            return {}

        retrievers = {
            "TF-IDF": self.tfidf,
            "BM25": self.bm25,
            "Semantic": self.semantic,
            "Hybrid": self.hybrid,
            "Adaptive": self.adaptive
        }

        comparison = {}

        for name, retriever in retrievers.items():

            start = perf_counter()

            response = retriever.search(
                query,
                top_k=top_k
            )

            latency = (
                perf_counter() - start
            ) * 1000

            if isinstance(response, dict):

                results = response["results"]

            else:

                results = response

            comparison[name] = {
                "results": results,

                "latency_ms": latency,

                "result_count": len(results),

                "document_count": len({
                    result["document_id"]
                    for result in results
                })
            }

        return comparison

    def corpus_statistics(self):

        documents = {
            chunk["document_id"]
            for chunk in self.chunks
        }

        formats = {
            chunk["file_format"]
            for chunk in self.chunks
        }

        return {
            "documents": len(documents),

            "chunks": len(self.chunks),

            "formats": sorted(formats),

            "retrieval_methods": 5,

            "initialisation_seconds":
                self.initialisation_seconds
        }