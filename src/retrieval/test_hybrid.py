import pytest
import time
from .corpus import load_corpus
from .tfidf_retriever import TFIDFRetriever
from .bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from .hybrid_retriever import HybridRetriever

@pytest.fixture(scope="module")
def retrieval_setup():
    chunks = load_corpus()
    tfidf = TFIDFRetriever(chunks)
    bm25 = BM25Retriever(chunks)
    semantic = SemanticRetriever(chunks)
    hybrid = HybridRetriever(tfidf, bm25, semantic)
    hybrid.search('type 2 diabetes', top_k=1)
    return hybrid

@pytest.mark.parametrize('query', ['metformin HbA1c reduction', 'semaglutide weight loss', 'empagliflozin kidney function eGFR', 'gastrointestinal adverse effects of semaglutide', 'cardiovascular outcomes in older adults'])
def test_retrieval(retrieval_setup, query):
    hybrid = retrieval_setup
    results = hybrid.search(query, top_k=5, max_per_document=2, candidate_k=30)
    for result in results:
        expected_score = sum((1 / (60 + rank) for rank in result['method_ranks'].values()))
        assert abs(result['score'] - expected_score) < 1e-09
    assert len(results) == 5
    assert len({result['chunk_id'] for result in results}) == len(results)
    assert all((result['score'] > 0 for result in results))
    assert all((results[i]['score'] >= results[i + 1]['score'] for i in range(len(results) - 1)))
    for document_id in {result['document_id'] for result in results}:
        assert sum((result['document_id'] == document_id for result in results)) <= 2


def test_edge_cases(retrieval_setup):
    hybrid = retrieval_setup
    assert hybrid.search('') == []
    assert hybrid.search('metformin', top_k=0) == []
    weighted_results = hybrid.search('semaglutide weight loss', top_k=5, weights={'tfidf': 0, 'bm25': 0, 'semantic': 1})
    assert len(weighted_results) == 5
    assert all((set(result['method_ranks']) == {'semantic'} for result in weighted_results))
