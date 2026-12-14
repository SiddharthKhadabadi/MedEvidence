
import json
import hashlib
import re

from pathlib import Path
from .document import Document


def readable_key(key):

    # Convert camelCase keys into readable labels
    return re.sub(
        r"(?<=[a-z0-9])(?=[A-Z])",
        " ",
        key
    ).capitalize()


def flatten_json(value, prefix=""):

    lines = []

    if isinstance(value, dict):

        for key, item in value.items():

            label = readable_key(key)

            path = (
                f"{prefix} > {label}"
                if prefix else label
            )

            lines.extend(
                flatten_json(item, path)
            )

    elif isinstance(value, list):

        for index, item in enumerate(value):

            lines.extend(
                flatten_json(
                    item,
                    f"{prefix} [{index + 1}]"
                )
            )

    elif value is not None:

        text = str(value).strip()

        if text:

            lines.append(f"{prefix}: {text}")

    return lines


def load_json(file_path, metadata):

    file_path = Path(file_path)

    content = file_path.read_bytes()

    study = json.loads(content)

    protocol = study.get("protocolSection", {})

    results = study.get("resultsSection", {})

    identification = protocol.get(
        "identificationModule", {}
    )

    status = protocol.get("statusModule", {})

    sections = []

    # Extract protocol information
    protocol_modules = [
        "identificationModule",
        "statusModule",
        "descriptionModule",
        "conditionsModule",
        "designModule",
        "armsInterventionsModule",
        "outcomesModule",
        "eligibilityModule"
    ]

    for module_name in protocol_modules:

        module = protocol.get(module_name)

        if not module:
            continue

        text = "\n".join(flatten_json(module))

        sections.append({
            "section_id": f"protocol_{module_name}",
            "heading": readable_key(module_name),
            "text": text
        })

    # Extract actual reported trial results
    for module_name, module in results.items():

        text = "\n".join(flatten_json(module))

        if not text:
            continue

        sections.append({
            "section_id": f"results_{module_name}",
            "heading": readable_key(module_name),
            "text": text
        })

    full_text = "\n\n".join(
        section["text"]
        for section in sections
    )

    document_id = identification.get(
        "nctId",
        file_path.stem
    )

    first_posted = status.get(
        "studyFirstPostDateStruct", {}
    ).get("date", "")

    year = (
        int(first_posted[:4])
        if first_posted[:4].isdigit()
        else None
    )

    return Document(
        document_id=document_id,
        title=identification.get(
            "briefTitle",
            document_id
        ),
        text=full_text,
        source="ClinicalTrials.gov",
        source_url=(
            f"https://clinicaltrials.gov/"
            f"study/{document_id}"
        ),
        file_path=str(file_path),
        file_format="json",
        sha256=hashlib.sha256(content).hexdigest(),
        year=year,
        document_type="clinical-trial",
        drugs=[metadata["drug"]]
              if metadata.get("drug") else [],
        sections=sections,
        metadata={
            **metadata,
            "first_posted": first_posted,
            "has_results": study.get(
                "hasResults", False
            ),
            "start_date": status.get(
                "startDateStruct", {}
            ).get("date"),
            "completion_date": status.get(
                "completionDateStruct", {}
            ).get("date")
        }
    )
