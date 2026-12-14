
import requests
import json
import csv
import hashlib
import time

from pathlib import Path
from datetime import datetime, timezone
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# 1. Configuration

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "data" / "raw" / "json"

MANIFEST_PATH = ROOT / "data" / "trial_manifest.csv"

BASE_URL = "https://clinicaltrials.gov/api/v2/studies"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = {
    "metformin": 2,
    "semaglutide": 2,
    "empagliflozin": 1
}

SESSION = requests.Session()

SESSION.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=3,
            backoff_factor=2,
            status_forcelist=[429, 500, 502, 503, 504]
        )
    )
)


# 2. Search clinical trials

def search_trials(drug):

    params = {
        "query.cond": "Type 2 Diabetes",
        "query.intr": drug,
        "filter.overallStatus": "COMPLETED",
        "filter.advanced": (
            "AREA[StudyFirstPostDate]"
            "RANGE[01/01/2015,12/31/2025]"
        ),
        "pageSize": 50,
        "format": "json"
    }

    print(f"\nSearching clinical trials for {drug}...")

    response = SESSION.get(
        BASE_URL,
        params=params,
        timeout=(10, 90)
    )

    response.raise_for_status()

    return response.json().get("studies", [])


# 3. Extract trial metadata

def extract_metadata(study):

    protocol = study.get("protocolSection", {})

    identification = protocol.get(
        "identificationModule", {}
    )

    status = protocol.get("statusModule", {})

    design = protocol.get("designModule", {})

    sponsor = protocol.get(
        "sponsorCollaboratorsModule", {}
    )

    return {
        "document_id": identification.get("nctId", ""),
        "title": identification.get("briefTitle", ""),
        "study_type": design.get("studyType", ""),
        "status": status.get("overallStatus", ""),
        "start_date": status.get(
            "startDateStruct", {}
        ).get("date", ""),
        "completion_date": status.get(
            "completionDateStruct", {}
        ).get("date", ""),
        "first_posted": status.get(
            "studyFirstPostDateStruct", {}
        ).get("date", ""),
        "sponsor": sponsor.get(
            "leadSponsor", {}
        ).get("name", ""),
        "has_results": study.get("hasResults", False)
    }


# 4. Load existing manifest

def load_manifest():

    if not MANIFEST_PATH.exists():
        return []

    with MANIFEST_PATH.open(
        "r", encoding="utf-8", newline=""
    ) as file:

        return list(csv.DictReader(file))


# 5. Save manifest

def save_manifest(records):

    if not records:
        return

    with MANIFEST_PATH.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)


# 6. Main acquisition pipeline

def main():

    records = load_manifest()

    seen_ids = {
        record["document_id"]
        for record in records
    }

    for drug, target in TARGETS.items():

        count = sum(
            record["drug"] == drug
            for record in records
        )

        if count >= target:
            print(f"{drug}: target already reached")
            continue

        try:
            studies = search_trials(drug)

        except requests.RequestException as error:
            print(f"Search failed: {error}")
            continue

        for study in studies:

            if count >= target:
                break

            metadata = extract_metadata(study)

            nct_id = metadata["document_id"]

            if not nct_id or nct_id in seen_ids:
                continue

            # Prefer interventional clinical trials
            if metadata["study_type"] != "INTERVENTIONAL":
                continue

            # Require posted results
            if not metadata["has_results"]:
                continue

            file_path = OUTPUT_DIR / f"{nct_id}.json"

            content = json.dumps(
                study,
                indent=2,
                ensure_ascii=False
            ).encode("utf-8")

            file_path.write_bytes(content)

            record = {
                **metadata,
                "drug": drug,
                "source": "ClinicalTrials.gov",
                "source_url": (
                    f"https://clinicaltrials.gov/study/{nct_id}"
                ),
                "format": "json",
                "file_path": file_path.relative_to(
                    ROOT
                ).as_posix(),
                "sha256": hashlib.sha256(
                    content
                ).hexdigest(),
                "downloaded_at": datetime.now(
                    timezone.utc
                ).isoformat()
            }

            records.append(record)

            seen_ids.add(nct_id)

            count += 1

            save_manifest(records)

            print(f"[{count}/{target}] {drug}: {nct_id}")
            print(f"Title: {metadata['title']}")
            print(f"Started: {metadata['start_date']}")
            print(f"Completed: {metadata['completion_date']}")

            time.sleep(0.5)

        print(f"Completed {drug}: {count} trials")

    print("\n" + "=" * 50)
    print("CLINICAL TRIAL ACQUISITION SUMMARY")
    print("=" * 50)

    for drug in TARGETS:

        count = sum(
            record["drug"] == drug
            for record in records
        )

        print(f"{drug}: {count}")

    print(f"Total clinical trials: {len(records)}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
