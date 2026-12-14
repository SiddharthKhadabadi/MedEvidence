
import csv
import hashlib
import re
import pymupdf

from pathlib import Path
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[2]

PDF_DIR = ROOT / "data" / "raw" / "pdf"

MANIFEST_PATH = ROOT / "data" / "pdf_manifest.csv"


ARTICLE_METADATA = {
    "PMC5647555": {
        "drug": "metformin",
        "year": 2017
    },
    "PMC11440709": {
        "drug": "metformin",
        "year": 2024
    },
    "PMC9840940": {
        "drug": "semaglutide",
        "year": 2022
    },
    "PMC11410837": {
        "drug": "semaglutide",
        "year": 2024
    },
    "PMC8510986": {
        "drug": "empagliflozin",
        "year": 2021
    }
}


def extract_license(text):

    text = " ".join(text.split())

    match = re.search(
        r"https?://creativecommons\.org/"
        r"(licenses/[a-z-]+/\d\.\d|"
        r"publicdomain/zero/1\.0)/?",
        text,
        re.IGNORECASE
    )

    return match.group(0) if match else ""


def extract_doi(text):

    match = re.search(
        r"10\.\d{4,9}/[-._;()/:A-Z0-9]+",
        text,
        re.IGNORECASE
    )

    return match.group(0).rstrip(".,;)") if match else ""


def main():

    records = []

    seen_hashes = set()

    for file_path in sorted(PDF_DIR.glob("*.pdf")):

        document_id = file_path.stem

        if document_id not in ARTICLE_METADATA:

            print("Unrecognised filename:", file_path.name)

            continue

        content = file_path.read_bytes()

        sha256 = hashlib.sha256(content).hexdigest()

        if sha256 in seen_hashes:

            print("Duplicate skipped:", file_path.name)

            continue

        with pymupdf.open(file_path) as pdf:

            metadata = pdf.metadata or {}

            text = "\n".join(
                page.get_text() for page in pdf
            )

            first_page = pdf[0].get_text()

            page_count = len(pdf)

        article = ARTICLE_METADATA[document_id]

        record = {
            "document_id": document_id,
            "title": metadata.get("title") or document_id,
            "drug": article["drug"],
            "year": article["year"],
            "doi": extract_doi(first_page),
            "license": extract_license(text),
            "source": "PubMed Central",
            "source_url": (
                f"https://pmc.ncbi.nlm.nih.gov/"
                f"articles/{document_id}/"
            ),
            "format": "pdf",
            "file_path": file_path.relative_to(ROOT).as_posix(),
            "page_count": page_count,
            "word_count": len(text.split()),
            "sha256": sha256,
            "manifest_created_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        records.append(record)

        seen_hashes.add(sha256)

        print("\nProcessed:", document_id)
        print("Title:", record["title"])
        print("DOI:", record["doi"])
        print("Licence:", record["license"])
        print("Pages:", page_count)

        if not record["license"]:
            print("WARNING: Manual licence verification required")

    if records:

        with MANIFEST_PATH.open(
            "w", encoding="utf-8", newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(records[0].keys())
            )

            writer.writeheader()
            writer.writerows(records)

    print("\n========== PDF MANIFEST SUMMARY ==========")

    print("Documents:", len(records))
    print("Manifest:", MANIFEST_PATH)


if __name__ == "__main__":
    main()
