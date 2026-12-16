import pytest
from time import perf_counter
from .corpus import load_corpus
from .tfidf_retriever import TFIDFRetriever
from .bm25_retriever import BM25Retriever
from .semantic_retriever import SemanticRetriever
from .hybrid_retriever import HybridRetriever
from .adaptive_retriever import AdaptiveRetriever
from src.understanding.hybrid_classifier import HybridQueryClassifier

@pytest.fixture(scope="module")
def retrieval_setup():
    chunks = load_corpus()
    tfidf = TFIDFRetriever(chunks)
    bm25 = BM25Retriever(chunks)
    semantic = SemanticRetriever(chunks)
    hybrid_retriever = HybridRetriever(tfidf, bm25, semantic)
    classifier = HybridQueryClassifier()
    adaptive = AdaptiveRetriever(hybrid_retriever, corpus_size=len(chunks), classifier=classifier)
    adaptive.search('How does metformin affect blood sugar?')
    return adaptive, classifier

@pytest.mark.parametrize('query', ['metformin HbA1c reduction', 'Tell me whether semaglutide helps with weight loss', 'semaglutide studies published after 2022', 'Compare metformin and empagliflozin', 'Contrast the effects of metformin and semaglutide', 'How are empagliflozin and kidney function connected?', 'type 2 diabetes research'])
def test_retrieval(retrieval_setup, query):
    adaptive, classifier = retrieval_setup
    classification = classifier.predict(query)
    response = adaptive.search(query, top_k=5)
    results = response['results']
    assert response['intent'] == classification['label']
    assert 0 < len(results) <= 5
    assert len({result['chunk_id'] for result in results}) == len(results)
    if response['year_range'] is not None:
        start_year, end_year = response['year_range']
        for result in results:
            year = int(result['year'])
            if start_year is not None:
                assert year >= start_year
            if end_year is not None:
                assert year <= end_year


def test_edge_cases(retrieval_setup):
    adaptive, classifier = retrieval_setup
    assert adaptive.search('')['results'] == []
