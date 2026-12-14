
import hashlib
import xml.etree.ElementTree as ET

from pathlib import Path
from .document import Document


def extract_text(element):

    if element is None:
        return ""

    return " ".join(
        " ".join(element.itertext()).split()
    )


def load_xml(file_path, metadata):

    file_path = Path(file_path)

    content = file_path.read_bytes()

    root = ET.fromstring(content)

    sections = []

    # Extract abstract
    abstract = root.find(
        "./front/article-meta/abstract"
    )

    abstract_text = extract_text(abstract)

    if abstract_text:
        sections.append({
            "section_id": "abstract",
            "heading": "Abstract",
            "text": abstract_text
        })

    # Extract article body
    body = root.find("body")

    if body is not None:

        for index, element in enumerate(body):

            text = extract_text(element)

            if not text:
                continue

            heading = extract_text(
                element.find("title")
            )

            sections.append({
                "section_id": f"body_{index}",
                "heading": heading or "Body",
                "text": text
            })

    full_text = "\n\n".join(
        section["text"]
        for section in sections
    )

    return Document(
        document_id=metadata["document_id"],
        title=metadata["title"],
        text=full_text,
        source=metadata["source"],
        source_url=metadata["source_url"],
        file_path=str(file_path),
        file_format="xml",
        sha256=hashlib.sha256(content).hexdigest(),
        year=int(metadata["year"]) if metadata.get("year") else None,
        doi=metadata.get("doi") or None,
        license=metadata.get("license") or None,
        document_type=metadata.get(
            "article_type", "unknown"
        ),
        drugs=[metadata["drug"]] if metadata.get("drug") else [],
        sections=sections,
        metadata=metadata
    )
