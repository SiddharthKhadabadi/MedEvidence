import json
from pathlib import Path
from collections import Counter
from .document_classifier import classify_document

def main():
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
            print('\nID:', document['document_id'])
            print('Title:', document['title'])
            print('Category:', category)
    print('\n========== CLASSIFICATION SUMMARY ==========')
    for category, count in counts.most_common():
        print(f'{category}: {count}')
    print('\nTotal classified:', sum(counts.values()))

if __name__ == "__main__":
    main()
