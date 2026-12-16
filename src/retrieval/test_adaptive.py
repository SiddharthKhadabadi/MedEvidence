import pytest
from time import perf_counter
from .corpus import load_corpus
from .tfidf_retriever import TFIDFRetriever
from .bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from .hybrid_retriever import HybridRetriever
from .adaptive_retriever import AdaptiveRetriever

@pytest.fixture(scope="module")
def retrieval_setup():
    chunks = load_corpus()
    tfidf = TFIDFRetriever(chunks)
    bm25 = BM25Retriever(chunks)
    semantic = SemanticRetriever(chunks)
    hybrid = HybridRetriever(tfidf, bm25, semantic)
    adaptive = AdaptiveRetriever(hybrid, corpus_size=len(chunks))
    adaptive.search('type 2 diabetes')
    return adaptive

@pytest.mark.parametrize('query, expected_intent', [('metformin HbA1c reduction', 'exact'), ('Can semaglutide help people lose weight?', 'semantic'), ('semaglutide studies published after 2022', 'temporal'), ('metformin studies published before 2020', 'temporal'), ('Compare metformin and empagliflozin', 'relationship'), ('relationship between empagliflozin and kidney function', 'relationship'), ('type 2 diabetes research', 'general')])
def test_retrieval(retrieval_setup, query, expected_intent):
    adaptive = retrieval_setup
    response = adaptive.search(query, top_k=5)
    results = response['results']
    assert response['intent'] == expected_intent
    assert len(results) <= 5
    assert len({result['chunk_id'] for result in results}) == len(results)
    if expected_intent == 'temporal':
        start_year, end_year = response['year_range']
        for result in results:
            year = int(result['year'])
            if start_year is not None:
                assert year >= start_year
            if end_year is not None:
                assert year <= end_year
    for document_id in {result['document_id'] for result in results}:
        assert sum((result['document_id'] == document_id for result in results)) <= 2


def test_edge_cases(retrieval_setup):
    adaptive = retrieval_setup
    temporal = adaptive.temporal_filter
    assert temporal.extract_year_range('studies after 2022') == (2023, None)
    assert temporal.extract_year_range('studies before 2020') == (None, 2019)
    assert temporal.extract_year_range('studies between 2017 and 2024') == (2017, 2024)
    assert temporal.extract_year_range('studies since 2020') == (2020, None)
    assert adaptive.search('')['results'] == []
    assert adaptive.search('metformin', top_k=0)['results'] == []
