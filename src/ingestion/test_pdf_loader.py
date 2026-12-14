
from pathlib import Path
from .pdf_loader import load_pdf


ROOT = Path(__file__).resolve().parents[2]

PDF_DIR = ROOT / "data" / "raw" / "pdf"

files = sorted(PDF_DIR.glob("*.pdf"))

documents = []

for file_path in files:

    metadata = {
        "document_id": file_path.stem
    }

    document = load_pdf(file_path, metadata)

    assert document.text.strip(), (
        f"Empty document: {file_path.name}"
    )

    documents.append(document)

    print("\n" + "=" * 60)
    print("File:", file_path.name)
    print("Title:", document.title)
    print("Pages with text:", len(document.sections))
    print("Words:", document.word_count)
    print("SHA-256:", document.sha256)
    print("Preview:", document.text[:300])


print("\n========== PDF SUMMARY ==========")

print("PDF files loaded:", len(documents))

print(
    "Unique file hashes:",
    len({doc.sha256 for doc in documents})
)

print(
    "Total extracted words:",
    sum(doc.word_count for doc in documents)
)
