import pytest
import time
from .corpus import load_corpus
from .bm25_retriever import BM25Retriever

@pytest.fixture(scope="module")
def retrieval_setup():
    chunks = load_corpus()
    start = time.perf_counter()
    retriever = BM25Retriever(chunks)
    index_time = time.perf_counter() - start
    return retriever

@pytest.mark.parametrize('query', ['metformin HbA1c reduction', 'semaglutide weight loss', 'empagliflozin kidney function eGFR', 'gastrointestinal adverse effects of semaglutide', 'cardiovascular outcomes in older adults'])
def test_retrieval(retrieval_setup, query):
    retriever = retrieval_setup
    results = retriever.search(query, top_k=5, max_per_document=2)
    assert 0 < len(results) <= 5
    assert all((result['score'] > 0 for result in results))
    assert all((results[i]['score'] >= results[i + 1]['score'] for i in range(len(results) - 1)))
    for document_id in {result['document_id'] for result in results}:
        assert sum((result['document_id'] == document_id for result in results)) <= 2


def test_edge_cases(retrieval_setup):
    retriever = retrieval_setup
    assert retriever.search('') == []
    assert retriever.search('zzzxxyyqqqnonexistenttoken') == []
