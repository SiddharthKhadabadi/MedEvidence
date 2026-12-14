
import json
import time

from pathlib import Path

from .duplicate_detector import DuplicateDetector


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data" / "processed" / "documents.jsonl"
)

REPORT_PATH = (
    ROOT / "data" / "processed" / "duplicate_report.json"
)


with INPUT_PATH.open(
    "r", encoding="utf-8"
) as file:

    documents = [
        json.loads(line)
        for line in file
        if line.strip()
    ]


detector = DuplicateDetector(
    threshold=0.85
)

start_time = time.perf_counter()

duplicates, all_pairs = detector.detect(
    documents
)

elapsed = time.perf_counter() - start_time


print("\n========== DUPLICATE DETECTION ==========")

print("Documents:", len(documents))

print("Pairs compared:", len(all_pairs))

print("Similarity threshold:", detector.threshold)

print("Potential duplicates:", len(duplicates))

print("Runtime:", round(elapsed, 3), "seconds")


print("\n========== TOP 10 SIMILAR PAIRS ==========")

for pair in all_pairs[:10]:

    print("\nDocument A:", pair["document_a"])

    print("Title A:", pair["title_a"])

    print("Document B:", pair["document_b"])

    print("Title B:", pair["title_b"])

    print("Similarity:", pair["similarity"])


report = {
    "documents": len(documents),
    "pairs_compared": len(all_pairs),
    "threshold": detector.threshold,
    "potential_duplicates": len(duplicates),
    "duplicate_pairs": duplicates,
    "top_10_similar_pairs": all_pairs[:10],
    "runtime_seconds": round(elapsed, 3)
}


with REPORT_PATH.open(
    "w", encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=2,
        ensure_ascii=False
    )


print("\nReport saved to:", REPORT_PATH)
