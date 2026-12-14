
import csv

from pathlib import Path
from .json_loader import load_json


ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = ROOT / "data" / "trial_manifest.csv"


with MANIFEST_PATH.open(
    "r", encoding="utf-8", newline=""
) as file:

    records = list(csv.DictReader(file))


documents = []

for record in records:

    file_path = ROOT / record["file_path"]

    document = load_json(file_path, record)

    assert document.text.strip(), "Empty document"

    assert document.sha256 == record["sha256"], (
        "Hash mismatch"
    )

    assert document.document_id == record["document_id"], (
        "Document ID mismatch"
    )

    documents.append(document)

    print("\n" + "=" * 60)

    print("ID:", document.document_id)
    print("Title:", document.title)
    print("Year:", document.year)
    print("Drug:", document.drugs)
    print("Words:", document.word_count)
    print("Sections:", len(document.sections))
    print("Has results:", document.metadata["has_results"])


print("\n========== JSON SUMMARY ==========")

print("Documents loaded:", len(documents))

print(
    "Unique hashes:",
    len({doc.sha256 for doc in documents})
)

print(
    "Total extracted words:",
    sum(doc.word_count for doc in documents)
)

if documents:

    print("\n========== SAMPLE SECTIONS ==========")

    for section in documents[0].sections:

        print(
            section["heading"],
            "-",
            len(section["text"].split()),
            "words"
        )

    print("\n========== TEXT PREVIEW ==========")

    print(documents[0].text[:1000])
