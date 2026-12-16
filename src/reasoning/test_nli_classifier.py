import pytest
from .nli_classifier import NLIClassifier

CASES = [('Metformin reduced HbA1c in patients with type 2 diabetes.', 'Metformin lowered HbA1c in patients with type 2 diabetes.', 'entailment'), ('Semaglutide reduced body weight in the study population.', 'Semaglutide increased body weight in the same study population.', 'contradiction'), ('Empagliflozin reduced albuminuria.', 'Empagliflozin reduced cardiovascular mortality.', 'neutral'), ('Metformin did not reduce HbA1c in the study.', 'Metformin reduced HbA1c in the study.', 'contradiction'), ('Oral semaglutide was associated with a reduction in body weight.', 'Body weight decreased among patients receiving oral semaglutide.', 'entailment'), ('Metformin reduced HbA1c in older adults.', 'Metformin reduced HbA1c in children.', 'neutral'), ('The treatment reduced HbA1c by 1 percentage point.', 'The treatment reduced HbA1c by 2 percentage points.', 'contradiction'), ('Empagliflozin reduced eGFR during the first week.', 'Empagliflozin preserved kidney function over two years.', 'neutral'), ('The trial included 200 participants with type 2 diabetes.', 'The trial included participants with type 2 diabetes.', 'entailment'), ('Semaglutide reduced body weight in mice.', 'Semaglutide reduced body weight in humans.', 'neutral'), ('Metformin increased fasting blood glucose.', 'Metformin decreased fasting blood glucose.', 'contradiction'), ('Participants receiving semaglutide experienced nausea.', 'Nausea occurred among participants receiving semaglutide.', 'entailment')]

@pytest.fixture(scope="module")
def classifier():
    return NLIClassifier()

@pytest.fixture(scope="module")
def results(classifier):
    output = classifier.predict_batch([(a,b) for a,b,_ in CASES])
    assert len(output) == len(CASES)
    return output

@pytest.mark.parametrize("index", range(len(CASES)))
def test_nli_output(results,index):
    result = results[index]
    premise,hypothesis,_ = CASES[index]
    assert result["premise"] == premise
    assert result["hypothesis"] == hypothesis
    assert result['label'] in {'entailment', 'contradiction', 'neutral'}
    assert abs(sum(result['probabilities'].values()) - 1.0) < 1e-05
    assert 0 <= result['confidence'] <= 1

def test_empty_batch(classifier):
    assert classifier.predict_batch([]) == []
