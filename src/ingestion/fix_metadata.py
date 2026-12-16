
import csv
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BACKUP = DATA / "backup" / "metadata_before_correction"

XML_CORRECTIONS = {
    "PMC13657616": {
        "doi": "10.1097/MD.0000000000051019",
        "pmid": "42854065",
    },
    "PMC13301239": {
        "doi": "10.3390/jcm15124421",
        "pmid": "42355589",
    },
    "PMC13863169": {
        "doi": "10.12669/pjms.42.12.20368",
    },
}

PDF_CORRECTIONS = {
    "PMC5647555": {
        "title": (
            "Efficacy and safety of metformin in the "
            "management of type 2 diabetes mellitus in "
            "older adults: a systematic review for the "
            "development of recommendations to reduce "
            "potentially inappropriate prescribing"
        ),
    },
    "PMC9840940": {
        "title": (
            "Efficacy of Semaglutide in Treating Obesity: "
            "A Systematic Review of Randomized "
            "Controlled Trials (RCTs)"
        ),
        "license": (
            "https://creativecommons.org/licenses/by/4.0/"
        ),
    },
}


def update_manifest(filename, corrections):
    path = DATA / filename

    with path.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fields = reader.fieldnames

    document_ids = {
        row["document_id"] for row in rows
    }

    missing = set(corrections) - document_ids

    if missing:
        raise ValueError(f"Missing documents: {missing}")

    for updates in corrections.values():
        if not set(updates).issubset(fields):
            raise ValueError("Invalid manifest field")

    BACKUP.mkdir(parents=True, exist_ok=True)

    backup_path = BACKUP / filename

    if not backup_path.exists():
        shutil.copy2(path, backup_path)

    changes = 0

    print(f"\n========== {filename} ==========")

    for row in rows:
        document_id = row["document_id"]
        updates = corrections.get(document_id, {})

        for field, new_value in updates.items():
            old_value = row[field]

            if old_value == new_value:
                continue

            print(f"\nDocument: {document_id}")
            print(f"Field: {field}")
            print(f"Before: {old_value or '[missing]'}")
            print(f"After:  {new_value}")

            row[field] = new_value
            changes += 1

    if changes:
        temp_path = path.with_suffix(".csv.tmp")

        with temp_path.open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=fields
            )
            writer.writeheader()
            writer.writerows(rows)

        temp_path.replace(path)

    print(f"\nTotal documents: {len(rows)}")
    print(f"Fields corrected: {changes}")

    return changes


if __name__ == "__main__":
    xml_changes = update_manifest(
        "article_manifest.csv",
        XML_CORRECTIONS,
    )

    pdf_changes = update_manifest(
        "pdf_manifest.csv",
        PDF_CORRECTIONS,
    )

    print("\n========== SUMMARY ==========")
    print("XML corrections:", xml_changes)
    print("PDF corrections:", pdf_changes)
    print("Total corrections:", xml_changes + pdf_changes)
    print("Backups:", BACKUP)
    print("Raw documents were not modified.")
