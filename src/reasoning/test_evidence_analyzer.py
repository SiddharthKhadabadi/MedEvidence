import pytest
from src.retrieval.corpus import load_corpus
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.adaptive_retriever import AdaptiveRetriever
from src.understanding.hybrid_classifier import HybridQueryClassifier
from .reasoning_engine import ReasoningEngine
from .evidence_analyzer import EvidenceAnalyzer

CASES = ['metformin HbA1c reduction', 'semaglutide body weight', 'empagliflozin kidney function', 'Compare metformin and empagliflozin in terms of HbA1c and kidney function', 'Semaglutide effects on HbA1c and body weight', 'metformin studies published after 2099', '']

@pytest.fixture(scope="module")
def system():
    chunks = load_corpus()
    tfidf = TFIDFRetriever(chunks)
    bm25 = BM25Retriever(chunks)
    semantic = SemanticRetriever(chunks)
    hybrid = HybridRetriever(tfidf, bm25, semantic)
    adaptive = AdaptiveRetriever(hybrid, corpus_size=len(chunks), classifier=HybridQueryClassifier())
    engine = ReasoningEngine(adaptive)
    analyzer = EvidenceAnalyzer()
    return engine, analyzer

@pytest.mark.parametrize("query", CASES)
def test_evidence_analysis(system,query):
    engine, analyzer = system
    investigation = engine.investigate(query)
    analysis = analyzer.analyze(investigation)
    evidence_ids = {evidence['evidence_id'] for evidence in investigation['evidence']}
    claim_ids = {claim['claim_id'] for claim in analysis['claims']}
    assert len(claim_ids) == len(analysis['claims'])
    for claim in analysis['claims']:
        assert claim['evidence_id'] in evidence_ids
        assert claim['drugs']
        assert claim['outcomes']
    for comparison in analysis['comparisons']:
        assert comparison['document_a'] != comparison['document_b']
        assert comparison['claim_a_id'] in claim_ids
        assert comparison['claim_b_id'] in claim_ids
        assert comparison['evidence_a_id'] in evidence_ids
        assert comparison['evidence_b_id'] in evidence_ids
    assert analysis['summary']['compared_pairs'] <= 30
    assert sum(analysis['summary']['label_counts'].values()) == len(analysis['comparisons'])
    if not query or 'after 2099' in query:
        assert analysis['claims'] == []
        assert analysis['comparisons'] == []
