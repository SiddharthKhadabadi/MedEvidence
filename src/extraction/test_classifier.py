import json
from pathlib import Path
from collections import Counter
from .document_classifier import classify_document

def test_classifier():
    ROOT = Path(__file__).resolve().parents[2]
    INPUT_PATH = ROOT / 'data' / 'processed' / 'documents.jsonl'
    counts = Counter()
    with INPUT_PATH.open('r', encoding='utf-8') as file:
        for line in file:
            if not line.strip():
                continue
            document = json.loads(line)
            category = classify_document(document)
            counts[category] += 1
    for category, count in counts.most_common():
        pass
    assert sum(counts.values()) == 39
    assert counts == {"clinical_research": 18, "review_article": 8, "preclinical_research": 3, "health_economics": 2, "other_research": 3, "clinical_trial_registry": 5}
