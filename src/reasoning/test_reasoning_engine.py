import pytest
from src.retrieval.corpus import load_corpus
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.adaptive_retriever import AdaptiveRetriever
from src.understanding.hybrid_classifier import HybridQueryClassifier
from .reasoning_engine import ReasoningEngine

CASES = [('metformin HbA1c reduction', 1), ('Compare metformin and semaglutide', 2), ('Compare metformin and empagliflozin in terms of HbA1c and kidney function', 4), ('Semaglutide effects on HbA1c and body weight', 2), ('Compare metformin and semaglutide after 2022', 2), ('Compare metformin and empagliflozin for HbA1c in older adults', 2), ('metformin studies published after 2099', 1), ('', 0)]

@pytest.fixture(scope="module")
def system():
    chunks = load_corpus()
    tfidf = TFIDFRetriever(chunks)
    bm25 = BM25Retriever(chunks)
    semantic = SemanticRetriever(chunks)
    hybrid = HybridRetriever(tfidf, bm25, semantic)
    adaptive = AdaptiveRetriever(hybrid, corpus_size=len(chunks), classifier=HybridQueryClassifier())
    engine = ReasoningEngine(adaptive)
    return engine

@pytest.mark.parametrize("query,expected_steps", CASES)
def test_reasoning(system,query,expected_steps):
    result = system.investigate(query)
    summary = result["summary"]
    evidence_ids = {evidence['evidence_id'] for evidence in result['evidence']}
    assert summary['total_steps'] == expected_steps
    assert summary['retrieval_operations'] == expected_steps
    assert 0 <= summary['evidence_coverage'] <= 1
    assert len({evidence['chunk_id'] for evidence in result['evidence']}) == len(result['evidence'])
    for finding in result['findings']:
        assert set(finding['evidence_ids']).issubset(evidence_ids)
        assert finding['evidence_count'] <= 3
        assert len(finding['document_ids']) == finding['evidence_count']
    if 'after 2022' in query:
        assert all((int(evidence['year']) > 2022 for evidence in result['evidence']))
    if 'after 2099' in query:
        assert summary['covered_steps'] == 0
        assert len(result['evidence']) == 0
        assert len(result['missing_information']) == 1
    if not query:
        assert result['evidence'] == []
        assert result['findings'] == []
