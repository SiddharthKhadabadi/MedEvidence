import json
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DOCUMENTS_PATH = (
    ROOT / "data/processed/documents.jsonl"
)

OUTPUT_DIR = ROOT / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


with DOCUMENTS_PATH.open(encoding="utf-8") as file:
    documents = [
        json.loads(line)
        for line in file
        if line.strip()
    ]


catalogue = []
research_sections = []


for document in documents:

    catalogue.append({
        "document_id": document["document_id"],
        "title": document["title"],
        "year": document.get("year"),
        "format": document.get("file_format"),
        "document_type": document.get("document_type"),
        "drugs": ", ".join(document.get("drugs", [])),
        "source_url": document.get("source_url"),
        "word_count": document.get("word_count")
    })

    for section in document.get("sections", []):

        research_sections.append({
            "document_id": document["document_id"],
            "title": document["title"],
            "year": document.get("year"),
            "section_id": section.get("section_id"),
            "heading": section.get("heading"),
            "source_url": document.get("source_url"),
            "text": section.get("text", "")
        })


catalogue_path = OUTPUT_DIR / "document_catalogue.csv"

with catalogue_path.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(catalogue[0].keys())
    )

    writer.writeheader()
    writer.writerows(catalogue)


sections_path = OUTPUT_DIR / "reference_sections.jsonl"

with sections_path.open(
    "w",
    encoding="utf-8"
) as file:

    for section in research_sections:

        file.write(
            json.dumps(section, ensure_ascii=False) + "\n"
        )


print("Documents exported:", len(catalogue))
print("Research sections exported:", len(research_sections))

print("\nGenerated files:")

print(catalogue_path)
print(sections_path)

assert len(catalogue) == 39

assert len({
    document["document_id"]
    for document in catalogue
}) == 39

print("\nGround-truth preparation assertions passed.")