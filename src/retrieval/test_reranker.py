import pytest
from time import perf_counter
from .corpus import load_corpus
from .tfidf_retriever import TFIDFRetriever
from .bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from .hybrid_retriever import HybridRetriever
from .evidence_reranker import EvidenceReranker

@pytest.fixture(scope="module")
def retrieval_setup():
    chunks = load_corpus()
    tfidf = TFIDFRetriever(chunks)
    bm25 = BM25Retriever(chunks)
    semantic = SemanticRetriever(chunks)
    hybrid = HybridRetriever(tfidf, bm25, semantic)
    reranker = EvidenceReranker()
    hybrid.search('type 2 diabetes')
    return reranker, hybrid

@pytest.mark.parametrize('query', ['metformin HbA1c reduction', 'semaglutide weight loss', 'empagliflozin kidney function eGFR', 'gastrointestinal adverse effects of semaglutide', 'cardiovascular outcomes in older adults'])
def test_retrieval(retrieval_setup, query):
    reranker, hybrid = retrieval_setup
    candidates = hybrid.search(query, top_k=30, candidate_k=30, max_per_document=None)
    results = reranker.rerank(query, candidates, top_k=5, max_per_document=2)
    assert len(results) == 5
    assert len({result['chunk_id'] for result in results}) == 5
    assert all((results[i]['score'] >= results[i + 1]['score'] for i in range(len(results) - 1)))
    assert all((0 <= result['entity_coverage'] <= 1 for result in results))
    for document_id in {result['document_id'] for result in results}:
        assert sum((result['document_id'] == document_id for result in results)) <= 2
