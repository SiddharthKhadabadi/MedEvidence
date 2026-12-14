
import csv

from pathlib import Path
from .xml_loader import load_xml


ROOT = Path(__file__).resolve().parents[2]

manifest_path = ROOT / "data" / "article_manifest.csv"

with manifest_path.open(
    "r", encoding="utf-8", newline=""
) as file:

    records = list(csv.DictReader(file))


documents = []

for record in records:

    file_path = ROOT / record["file_path"]

    document = load_xml(file_path, record)

    assert document.text.strip(), "Empty document"

    assert document.sha256 == record["sha256"], (
        "Hash mismatch"
    )

    documents.append(document)


print("Documents loaded:", len(documents))

print(
    "Total extracted words:",
    sum(doc.word_count for doc in documents)
)

document = documents[0]

print("\n========== SAMPLE DOCUMENT ==========")

print("ID:", document.document_id)
print("Title:", document.title)
print("Year:", document.year)
print("Drugs:", document.drugs)
print("Sections:", len(document.sections))
print("Words:", document.word_count)
print("Licence:", document.license)

print("\n========== SECTION HEADINGS ==========")

for section in document.sections:

    print(
        section["heading"],
        "-",
        len(section["text"].split()),
        "words"
    )

print("\n========== TEXT PREVIEW ==========")

print(document.text[:1000])
