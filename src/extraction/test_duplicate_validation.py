
import json
import random

from pathlib import Path

from .duplicate_detector import DuplicateDetector


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data" / "processed" / "documents.jsonl"
)

REPORT_PATH = (
    ROOT / "data" / "processed"
    / "duplicate_validation_report.json"
)


with INPUT_PATH.open(
    "r", encoding="utf-8"
) as file:

    documents = [
        json.loads(line)
        for line in file
        if line.strip()
    ]


original = documents[0]

words = original["text"].split()

rng = random.Random(42)

removed_indices = set(
    rng.sample(
        range(len(words)),
        int(len(words) * 0.05)
    )
)

modified_text = " ".join(
    word
    for index, word in enumerate(words)
    if index not in removed_indices
)


def create_variant(name, text):

    return {
        **original,
        "document_id": name,
        "title": name,
        "text": text
    }


variants = [
    create_variant(
        "exact_copy",
        original["text"]
    ),

    create_variant(
        "formatting_variation",
        original["text"].upper().replace(
            " ", "   "
        )
    ),

    create_variant(
        "near_duplicate_5_percent",
        modified_text
    ),

    create_variant(
        "partial_document_50_percent",
        " ".join(words[:len(words) // 2])
    ),

    create_variant(
        "unrelated_document",
        "Astronomers observe distant galaxies "
        "and measure stellar radiation. "
        "Planetary orbits are influenced "
        "by gravitational forces."
    )
]


test_documents = [original] + variants

detector = DuplicateDetector(
    threshold=0.85
)

duplicates, all_pairs = detector.detect(
    test_documents
)


expected = {
    "exact_copy": True,
    "formatting_variation": True,
    "near_duplicate_5_percent": True,
    "partial_document_50_percent": None,
    "unrelated_document": False
}


results = []

print("\n========== CONTROLLED EXPERIMENT ==========")

print("Original document:", original["document_id"])

for pair in all_pairs:

    if pair["document_a"] != original["document_id"]:
        continue

    name = pair["document_b"]

    score = pair["similarity"]

    detected = score >= detector.threshold

    expected_result = expected[name]

    passed = (
        detected == expected_result
        if expected_result is not None
        else None
    )

    result = {
        "test_case": name,
        "similarity": score,
        "detected": detected,
        "expected": expected_result,
        "passed": passed
    }

    results.append(result)

    print("\nTest case:", name)
    print("Similarity:", score)
    print("Detected:", detected)
    print("Expected:", expected_result)
    print("Passed:", passed)


evaluated = [
    result for result in results
    if result["passed"] is not None
]

passed_count = sum(
    result["passed"]
    for result in evaluated
)

report = {
    "original_document": original["document_id"],
    "threshold": detector.threshold,
    "random_seed": 42,
    "tests_evaluated": len(evaluated),
    "tests_passed": passed_count,
    "results": results
}


with REPORT_PATH.open(
    "w", encoding="utf-8"
) as file:

    json.dump(report, file, indent=2)


print("\n========== VALIDATION SUMMARY ==========")

print(
    f"Tests passed: "
    f"{passed_count}/{len(evaluated)}"
)

print("Report saved to:", REPORT_PATH)
