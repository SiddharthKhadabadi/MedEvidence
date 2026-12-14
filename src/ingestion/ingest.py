
import csv
import json
import time

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

from .xml_loader import load_xml
from .pdf_loader import load_pdf
from .json_loader import load_json


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"

OUTPUT_DIR = DATA_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DOCUMENTS_PATH = OUTPUT_DIR / "documents.jsonl"

REPORT_PATH = OUTPUT_DIR / "ingestion_report.json"


# Map each format to its manifest and loader

SOURCES = [
    {
        "format": "xml",
        "manifest": DATA_DIR / "article_manifest.csv",
        "loader": load_xml
    },
    {
        "format": "pdf",
        "manifest": DATA_DIR / "pdf_manifest.csv",
        "loader": load_pdf
    },
    {
        "format": "json",
        "manifest": DATA_DIR / "trial_manifest.csv",
        "loader": load_json
    }
]


def read_manifest(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def normalise_doi(doi):

    if not doi:
        return ""

    doi = doi.strip().lower()

    doi = doi.removeprefix("https://doi.org/")
    doi = doi.removeprefix("http://doi.org/")
    doi = doi.removeprefix("doi:")

    return doi.strip()


def ingest_documents():

    start_time = time.perf_counter()

    documents = []

    seen_hashes = set()
    seen_ids = set()
    seen_dois = set()

    duplicates = []
    errors = []

    attempted = 0

    for source in SOURCES:

        file_format = source["format"]
        manifest = source["manifest"]
        loader = source["loader"]

        print(f"\nProcessing {file_format.upper()} documents")

        if not manifest.exists():

            errors.append({
                "source": file_format,
                "reason": "Manifest missing"
            })

            print("Manifest missing:", manifest)

            continue

        records = read_manifest(manifest)

        for record in records:

            attempted += 1

            document_id = record.get("document_id", "")

            try:

                file_path = ROOT / record["file_path"]

                if not file_path.exists():
                    raise FileNotFoundError(file_path)

                document = loader(file_path, record)

                if not document.text.strip():
                    raise ValueError("Empty document")

                expected_hash = record.get("sha256")

                if expected_hash:
                    if document.sha256 != expected_hash:
                        raise ValueError("Hash mismatch")

                doi = normalise_doi(document.doi)

                duplicate_reason = None

                if document.sha256 in seen_hashes:
                    duplicate_reason = "Identical SHA-256"

                elif document.document_id in seen_ids:
                    duplicate_reason = "Identical document ID"

                elif doi and doi in seen_dois:
                    duplicate_reason = "Identical DOI"

                if duplicate_reason:

                    duplicates.append({
                        "document_id": document.document_id,
                        "file_path": record["file_path"],
                        "reason": duplicate_reason
                    })

                    print(
                        "Duplicate:",
                        document.document_id,
                        duplicate_reason
                    )

                    continue

                # Store portable relative paths
                document.file_path = record["file_path"]

                documents.append(document)

                seen_hashes.add(document.sha256)
                seen_ids.add(document.document_id)

                if doi:
                    seen_dois.add(doi)

                print(
                    "Loaded:",
                    document.document_id,
                    f"({document.word_count} words)"
                )

            except Exception as error:

                errors.append({
                    "document_id": document_id,
                    "format": file_format,
                    "reason": str(error)
                })

                print("Error:", document_id, error)

    elapsed = time.perf_counter() - start_time

    report = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "attempted_documents": attempted,
        "accepted_documents": len(documents),
        "duplicate_count": len(duplicates),
        "error_count": len(errors),
        "documents_by_format": dict(
            Counter(
                doc.file_format for doc in documents
            )
        ),
        "total_words": sum(
            doc.word_count for doc in documents
        ),
        "runtime_seconds": round(elapsed, 3),
        "duplicates": duplicates,
        "errors": errors
    }

    return documents, report


def save_documents(documents):

    with DOCUMENTS_PATH.open(
        "w", encoding="utf-8"
    ) as file:

        for document in documents:

            record = document.to_dict()

            record["word_count"] = document.word_count

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


def main():

    documents, report = ingest_documents()

    if not documents:
        raise RuntimeError("No documents were ingested")

    save_documents(documents)

    with REPORT_PATH.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)

    print("INGESTION SUMMARY")

    print("=" * 60)

    print(json.dumps(report, indent=2))

    print("\nCorpus saved to:", DOCUMENTS_PATH)

    print("Report saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()
