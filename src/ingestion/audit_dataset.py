
import csv
import hashlib
import re
import xml.etree.ElementTree as ET

from pathlib import Path

import pymupdf


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest(filename):
    with (DATA / filename).open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def get_text(element):
    if element is None:
        return ""
    return " ".join(
        " ".join(element.itertext()).split()
    )


def audit_xml():
    print("\n========== XML AUDIT ==========")

    for row in read_manifest("article_manifest.csv"):
        path = ROOT / row["file_path"]
        root = ET.parse(path).getroot()

        # Remove XML namespaces for simpler lookup.
        for element in root.iter():
            element.tag = element.tag.split("}")[-1]

        meta = root.find("./front/article-meta")

        print("\nDocument:", row["document_id"])
        print("Hash matches:", sha256(path) == row["sha256"])

        if meta is None:
            print("Article metadata not found")
            continue

        print(
            "Title:",
            get_text(meta.find("./title-group/article-title"))
        )

        identifiers = {
            element.get("pub-id-type"): get_text(element)
            for element in meta.findall("article-id")
        }

        print("DOI:", identifiers.get("doi", "Missing"))
        print("PMID:", identifiers.get("pmid", "Missing"))
        print("Manifest licence:", row["license"])

        licences = meta.findall(".//license")

        for licence in licences:
            print("Original licence:", get_text(licence))

            for key, value in licence.attrib.items():
                print("Licence attribute:", key, value)

        if not licences:
            print("WARNING: No licence element found")


def audit_pdf():
    print("\n========== PDF AUDIT ==========")

    for row in read_manifest("pdf_manifest.csv"):
        path = ROOT / row["file_path"]

        print("\nDocument:", row["document_id"])
        print("Hash matches:", sha256(path) == row["sha256"])
        print("Manifest title:", row["title"])
        print("Manifest licence:", row["license"])

        with pymupdf.open(path) as pdf:
            print("PDF metadata:", pdf.metadata)

            print("\nFirst page preview:")
            print(pdf[0].get_text()[:2500])

            print("\nPossible licence notices:")

            found = False

            for page in pdf:
                text = " ".join(page.get_text().split())

                pattern = (
                    r"creative commons|"
                    r"creativecommons\.org|"
                    r"copyright|"
                    r"CC BY"
                )

                for match in re.finditer(
                    pattern, text, re.IGNORECASE
                ):
                    start = max(0, match.start() - 80)
                    end = min(len(text), match.end() + 450)

                    print(
                        f"Page {page.number + 1}:",
                        text[start:end]
                    )

                    found = True

            if not found:
                print("No licence notice detected")


def audit_trials():
    print("\n========== JSON AUDIT ==========")

    for row in read_manifest("trial_manifest.csv"):
        path = ROOT / row["file_path"]

        print(
            row["document_id"],
            "| Hash matches:",
            sha256(path) == row["sha256"]
        )


def audit_fixtures():
    print("\n========== FIXTURE AUDIT ==========")

    raw_hashes = {
        sha256(path): path.name
        for path in (DATA / "raw" / "pdf").glob("*.pdf")
    }

    for path in (ROOT / "tests" / "fixtures").glob("*.pdf"):
        print(
            path.name,
            "| Matches raw PDF:",
            raw_hashes.get(sha256(path), "No")
        )


if __name__ == "__main__":
    audit_xml()
    audit_pdf()
    audit_trials()
    audit_fixtures()
