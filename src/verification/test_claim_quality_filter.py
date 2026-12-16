import json
from pathlib import Path
import pytest
from .claim_quality_filter import ClaimQualityFilter

ROOT = Path(__file__).resolve().parents[2]

@pytest.fixture(scope="module")
def reports():
    with (ROOT / "evaluation/evidence_analysis_results.json").open(encoding="utf-8") as f:
        data = json.load(f)
    assert len(data) == 7
    return data

@pytest.fixture(scope="module")
def quality_filter():
    return ClaimQualityFilter()

@pytest.mark.parametrize("index", range(7))
def test_claim_quality(index, reports, quality_filter):
    report = reports[index]
    investigation, analysis = report["investigation"], report["analysis"]
    result = quality_filter.filter(investigation, analysis)
    for claim in result["accepted"]:
        assert claim["matched_steps"]
        assert claim["drugs"]
        assert not claim["rejection_reasons"]
    for claim in result["rejected"]:
        assert claim["rejection_reasons"]
    assert len(result["accepted"]) + len(result["rejected"]) == len(analysis["claims"])
    if investigation["query"] == "metformin HbA1c reduction":
        assert all("metformin" in c["drugs"] for c in result["accepted"])
