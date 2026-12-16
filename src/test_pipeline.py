import pytest
from .pipeline import MedEvidencePipeline

@pytest.fixture(scope="module")
def pipeline():
    return MedEvidencePipeline()

@pytest.mark.parametrize("query", [
    "metformin HbA1c reduction",
    "Compare metformin and empagliflozin in terms of HbA1c and kidney function",
    "metformin studies published after 2099",
])
def test_investigation(pipeline, query):
    result = pipeline.investigate(query)
    assert result["query"] == query
    assert result["latency_ms"] >= 0
    if "2099" in query:
        assert not result["answer"]["findings"]

def test_retrieval_comparison(pipeline):
    comparison = pipeline.compare_retrieval("semaglutide body weight", top_k=5)
    assert len(comparison) == 5
    for result in comparison.values():
        assert 0 < result["result_count"] <= 5

def test_empty_query(pipeline):
    with pytest.raises(ValueError):
        pipeline.investigate("")
