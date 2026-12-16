import pytest
from .contradiction_detector import ContradictionDetector

CASES = [('Metformin reduced HbA1c.', 'Metformin lowered HbA1c.', 'consistent'), ('Semaglutide reduced body weight.', 'Semaglutide increased body weight.', 'potential_contradiction'), ('Empagliflozin reduced albuminuria.', 'Empagliflozin reduced cardiovascular mortality.', 'contextual_difference'), ('Metformin reduced HbA1c in older adults.', 'Metformin reduced HbA1c in children.', 'contextual_difference'), ('Empagliflozin reduced eGFR during the first week.', 'Empagliflozin preserved kidney function over two years.', 'contextual_difference'), ('Semaglutide reduced body weight in mice.', 'Semaglutide reduced body weight in humans.', 'contextual_difference'), ('Metformin reduced HbA1c after 12 weeks.', 'Metformin increased HbA1c after 52 weeks.', 'contextual_difference'), ('Metformin monotherapy reduced HbA1c.', 'Metformin combination therapy reduced HbA1c.', 'contextual_difference'), ('Metformin did not reduce HbA1c.', 'Metformin reduced HbA1c.', 'potential_contradiction'), ('Semaglutide may reduce body weight.', 'Semaglutide reduced body weight.', 'insufficient_information'), ('Metformin reduced HbA1c.', 'Empagliflozin reduced HbA1c.', 'contextual_difference'), ('Metformin increased fasting blood glucose.', 'Metformin decreased fasting blood glucose.', 'potential_contradiction'), ('Semaglutide reduced body weight in adults.', 'Semaglutide reduced body weight in older adults.', 'insufficient_information')]

@pytest.fixture(scope="module")
def detector():
    return ContradictionDetector()

@pytest.mark.parametrize("a,b,expected", CASES)
def test_contradiction(detector,a,b,expected):
    result = detector.compare(a, b)
    assert result['label'] in {'consistent', 'potential_contradiction', 'contextual_difference', 'insufficient_information'}
    if result['context_differences']:
        assert result['label'] == 'contextual_difference'
    assert result["label"] == expected
