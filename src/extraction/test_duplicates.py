import json
import time
from pathlib import Path
from .duplicate_detector import DuplicateDetector

def test_duplicates():
    ROOT = Path(__file__).resolve().parents[2]
    INPUT_PATH = ROOT / 'data' / 'processed' / 'documents.jsonl'
    REPORT_PATH = ROOT / 'data' / 'processed' / 'duplicate_report.json'
    with INPUT_PATH.open('r', encoding='utf-8') as file:
        documents = [json.loads(line) for line in file if line.strip()]
    detector = DuplicateDetector(threshold=0.85)
    start_time = time.perf_counter()
    duplicates, all_pairs = detector.detect(documents)
    elapsed = time.perf_counter() - start_time
    for pair in all_pairs[:10]:
        pass
    report = {'documents': len(documents), 'pairs_compared': len(all_pairs), 'threshold': detector.threshold, 'potential_duplicates': len(duplicates), 'duplicate_pairs': duplicates, 'top_10_similar_pairs': all_pairs[:10], 'runtime_seconds': round(elapsed, 3)}
    assert len(documents) == 39
    assert len(all_pairs) == len(documents) * (len(documents) - 1) // 2
    assert all(0 <= p["similarity"] <= 1.000001 for p in all_pairs)
    assert not duplicates
