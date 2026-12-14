
import hashlib
import re
import pymupdf

from pathlib import Path
from .document import Document


def clean_page_text(text):

    # Remove hyphenation caused by line breaks
    text = re.sub(
        r"(?<=\w)-\n(?=\w)",
        "",
        text
    )

    # Normalise whitespace
    text = " ".join(text.split())

    return text


def load_pdf(file_path, metadata):

    file_path = Path(file_path)

    content = file_path.read_bytes()

    sections = []

    with pymupdf.open(file_path) as pdf:

        pdf_metadata = pdf.metadata or {}

        for index, page in enumerate(pdf):

            raw_text = page.get_text(
                "text",
                sort=True
            )

            text = clean_page_text(raw_text)

            if not text:
                continue

            sections.append({
                "section_id": f"page_{index + 1}",
                "heading": f"Page {index + 1}",
                "page_number": index + 1,
                "text": text
            })

    full_text = "\n\n".join(
        section["text"]
        for section in sections
    )

    return Document(
        document_id=metadata["document_id"],
        title=metadata.get("title") or
              pdf_metadata.get("title") or
              file_path.stem,
        text=full_text,
        source=metadata.get("source", ""),
        source_url=metadata.get("source_url", ""),
        file_path=str(file_path),
        file_format="pdf",
        sha256=hashlib.sha256(content).hexdigest(),
        year=int(metadata["year"])
             if metadata.get("year") else None,
        doi=metadata.get("doi") or None,
        license=metadata.get("license") or None,
        document_type=metadata.get(
            "article_type", "unknown"
        ),
        drugs=[metadata["drug"]]
              if metadata.get("drug") else [],
        sections=sections,
        metadata={
            **metadata,
            "pdf_metadata": pdf_metadata
        }
    )
