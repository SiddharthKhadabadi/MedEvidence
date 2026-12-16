import json
from pathlib import Path
import pytest
from src.retrieval.corpus import load_corpus
from src.retrieval.bm25_retriever import BM25Retriever
from src.reasoning.evidence_analyzer import EvidenceAnalyzer
from src.reasoning.answer_generator import AnswerGenerator
from .evidence_verifier import EvidenceVerifier

ROOT = Path(__file__).resolve().parents[2]

@pytest.fixture(scope="module")
def reports():
    with (ROOT / "evaluation/claim_quality_results.json").open(encoding="utf-8") as f:
        data = json.load(f)
    assert len(data) == 7
    return data

@pytest.fixture(scope="module")
def verifier():
    return EvidenceVerifier(BM25Retriever(load_corpus()), analyzer=EvidenceAnalyzer())

@pytest.fixture(scope="module")
def generator():
    return AnswerGenerator()

@pytest.mark.parametrize("index", range(7))
def test_answer_pipeline(index, reports, verifier, generator):
    report = reports[index]
    investigation, analysis, quality = (report[k] for k in ("investigation", "analysis", "quality"))
    verification = verifier.verify(investigation, quality)
    answer = generator.generate(investigation, analysis, verification)
    registry = {e["evidence_id"]: e for e in investigation["evidence"] + verification["additional_evidence"]}
    for claim in answer["findings"]:
        assert verifier.validate_source(claim, registry)
        assert claim["verification_status"] != "unsupported"
    for reference_id in answer["references"]:
        assert reference_id in registry
    if not investigation["query"] or "after 2099" in investigation["query"]:
        assert not answer["findings"]

def test_fabricated_claim_rejected(reports, verifier):
    report = next((r for r in reports if r["quality"]["accepted"]), None)
    assert report is not None, "Negative control requires an accepted claim"
    registry = {e["evidence_id"]: e for e in report["investigation"]["evidence"]}
    claim = {**report["quality"]["accepted"][0], "statement": "The treatment eliminated diabetes in every participant within one day."}
    result = verifier.verify_claim(claim, registry, [])
    assert not result["source_valid"]
    assert result["verification_status"] == "unsupported"
