import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

with (
    ROOT / "evaluation/ground_truth.jsonl"
).open(encoding="utf-8") as file:

    queries = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

with (
    ROOT / "data/processed/enriched_chunks.jsonl"
).open(encoding="utf-8") as file:

    chunks = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

chunk_lookup = {
    chunk["chunk_id"]: chunk
    for chunk in chunks
}

document_ids = {
    chunk["document_id"]
    for chunk in chunks
}

assert len(queries) == 50

assert len({
    query["query_id"]
    for query in queries
}) == 50

assert len({
    query["query"].strip().lower()
    for query in queries
}) == 50

categories = Counter(
    query["category"]
    for query in queries
)

answerable = sum(
    query["answerable"]
    for query in queries
)

for query in queries:

    assert query["reference_answer"]

    for document_id in query["relevant_document_ids"]:
        assert document_id in document_ids

    for chunk_id in query["relevant_chunk_ids"]:
        assert chunk_id in chunk_lookup

    if query["answerable"]:
        assert query["relevant_document_ids"]
        assert query["relevant_chunk_ids"]
        assert query["supporting_evidence"]

    else:
        assert not query["relevant_document_ids"]
        assert not query["relevant_chunk_ids"]

    for evidence in query["supporting_evidence"]:

        original = chunk_lookup[evidence["chunk_id"]]

        assert evidence["text"] == original["text"]

        assert (
            evidence["document_id"]
            == original["document_id"]
        )

    if query["category"] == "relationship":
        assert len(query["relevant_document_ids"]) >= 2

assert answerable == 40
assert len(queries) - answerable == 10

assert len(categories) == 5
assert all(count == 10 for count in categories.values())

print("Evaluation queries:", len(queries))
print("Answerable:", answerable)
print("Unanswerable:", len(queries) - answerable)
print("Corpus documents:", len(document_ids))
print("Corpus passages:", len(chunks))

print("\nQuery categories:")

for category, count in categories.items():
    print(f"{category}: {count}")

print("\nAll document IDs validated.")
print("All passage IDs validated.")
print("All supporting passages matched.")
print("All multi-document questions validated.")

print("\nAll ground-truth integrity assertions passed.")