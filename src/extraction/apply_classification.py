
import json

from pathlib import Path
from collections import Counter

from .document_classifier import classify_document


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

DOCUMENTS_PATH = DATA_DIR / "documents.jsonl"

CHUNKS_PATH = DATA_DIR / "chunks.jsonl"

OUTPUT_PATH = DATA_DIR / "classified_chunks.jsonl"

REPORT_PATH = DATA_DIR / "classification_report.json"


def main():

    categories = {}
    document_counts = Counter()
    chunk_counts = Counter()

    with DOCUMENTS_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            document = json.loads(line)

            category = classify_document(document)

            categories[
                document["document_id"]
            ] = category

            document_counts[category] += 1

    with CHUNKS_PATH.open(
        "r", encoding="utf-8"
    ) as input_file, OUTPUT_PATH.open(
        "w", encoding="utf-8"
    ) as output_file:

        for line in input_file:

            if not line.strip():
                continue

            chunk = json.loads(line)

            category = categories[
                chunk["document_id"]
            ]

            chunk["research_category"] = category

            chunk_counts[category] += 1

            output_file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )

    report = {
        "documents_classified": len(categories),

        "chunks_classified": sum(
            chunk_counts.values()
        ),

        "documents_by_category": dict(
            document_counts
        ),

        "chunks_by_category": dict(
            chunk_counts
        ),

        "document_categories": categories
    }

    with REPORT_PATH.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=2)

    print("\n========== CLASSIFICATION REPORT ==========")

    print(json.dumps(report, indent=2))

    print("\nClassified chunks saved to:", OUTPUT_PATH)

    print("Report saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()
