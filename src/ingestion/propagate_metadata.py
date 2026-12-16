
import argparse
import csv
import hashlib
import json
import shutil
import copy

from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from src.extraction.document_classifier import classify_document
from src.ingestion.fix_metadata import (
    XML_CORRECTIONS,
    PDF_CORRECTIONS,
)


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"

DOCUMENTS = "documents.jsonl"
CHUNKS = "chunks.jsonl"
CLASSIFIED = "classified_chunks.jsonl"
ENRICHED = "enriched_chunks.jsonl"
CLASSIFICATION = "classification_report.json"
EMBEDDING_METADATA = "embedding_metadata.json"
EMBEDDINGS = "embeddings.npy"

CORRECTIONS = {
    **XML_CORRECTIONS,
    **PDF_CORRECTIONS,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(filename):
    return json.loads(
        (PROCESSED / filename).read_text(
            encoding="utf-8"
        )
    )


def read_jsonl(filename):
    with (PROCESSED / filename).open(
        encoding="utf-8"
    ) as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def write_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )


def write_jsonl(path, records):
    with path.open(
        "w", encoding="utf-8", newline="\n"
    ) as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


def validate_unchanged(before, after, allowed_fields):
    require(
        len(before) == len(after),
        "Record count changed"
    )

    for old, new in zip(before, after):
        old_values = {
            k: v for k, v in old.items()
            if k not in allowed_fields
        }

        new_values = {
            k: v for k, v in new.items()
            if k not in allowed_fields
        }

        require(
            old_values == new_values,
            "Unexpected non-metadata change"
        )


def validate_manifests():
    manifests = {}

    for filename in [
        "article_manifest.csv",
        "pdf_manifest.csv",
    ]:
        with (DATA / filename).open(
            encoding="utf-8-sig", newline=""
        ) as file:
            for row in csv.DictReader(file):
                manifests[row["document_id"]] = row

    for document_id, updates in CORRECTIONS.items():
        for key, value in updates.items():
            require(
                manifests[document_id][key] == value,
                f"Manifest mismatch: {document_id} {key}"
            )


def main(apply=False):
    validate_manifests()

    documents = read_jsonl(DOCUMENTS)
    chunks = read_jsonl(CHUNKS)
    classified = read_jsonl(CLASSIFIED)
    enriched = read_jsonl(ENRICHED)

    metadata = read_json(EMBEDDING_METADATA)
    old_report = read_json(CLASSIFICATION)

    embeddings_path = PROCESSED / EMBEDDINGS

    embedding_hash = sha256(embeddings_path)

    embeddings = np.load(
        embeddings_path,
        allow_pickle=False
    )

    ids = [c["chunk_id"] for c in enriched]

    print("========== BASELINE VALIDATION ==========")

    require(len(documents) == 39, "Expected 39 documents")
    require(len(enriched) == 5021, "Expected 5021 chunks")

    require(
        sha256(PROCESSED / ENRICHED)
        == metadata["corpus_sha256"],
        "Original corpus hash mismatch"
    )

    require(
        ids == metadata["chunk_ids"],
        "Embedding ID alignment mismatch"
    )

    require(
        len(ids) == len(set(ids)),
        "Duplicate chunk IDs"
    )

    require(
        embeddings.shape == (5021, 384),
        "Unexpected embedding shape"
    )

    require(
        embeddings.dtype == np.float32,
        "Unexpected embedding dtype"
    )

    require(
        np.isfinite(embeddings).all(),
        "Invalid embedding values"
    )

    require(
        np.allclose(
            np.linalg.norm(embeddings, axis=1),
            1.0,
            atol=1e-5
        ),
        "Embeddings are not normalized"
    )

    for records in [chunks, classified]:
        require(
            [c["chunk_id"] for c in records] == ids,
            "Chunk files are not aligned"
        )

    print("All baseline checks passed.")
    print("Embedding SHA-256:", embedding_hash)

    new_documents = copy.deepcopy(documents)

    old_categories = {
        d["document_id"]: classify_document(d)
        for d in documents
    }

    require(
        old_categories == old_report["document_categories"],
        "Existing classification report mismatch"
    )

    document_map = {
        d["document_id"]: d
        for d in new_documents
    }

    print("\n========== METADATA CORRECTIONS ==========")

    changes = 0

    for document_id, updates in CORRECTIONS.items():
        document = document_map[document_id]

        for key, value in updates.items():

            # PMID belongs to nested metadata only.
            if key != "pmid":
                if document.get(key) != value:
                    print(
                        document_id,
                        "|", key,
                        "|", document.get(key),
                        "->", value
                    )
                    document[key] = value
                    changes += 1

            nested = document["metadata"]

            if nested.get(key) != value:
                nested[key] = value
                changes += 1

    categories = {
        d["document_id"]: classify_document(d)
        for d in new_documents
    }

    print("\n========== CATEGORY CHANGES ==========")

    for document_id, category in categories.items():
        old_category = old_categories[document_id]

        if old_category != category:
            print(
                document_id,
                "|", old_category,
                "->", category
            )

    def update_chunks(records, include_category):
        updated = copy.deepcopy(records)

        for chunk in updated:
            document_id = chunk["document_id"]

            chunk["title"] = (
                document_map[document_id]["title"]
            )

            if include_category:
                chunk["research_category"] = (
                    categories[document_id]
                )

        return updated

    new_chunks = update_chunks(chunks, False)

    new_classified = update_chunks(
        classified, True
    )

    new_enriched = update_chunks(
        enriched, True
    )

    report = {
        "documents_classified": len(categories),
        "chunks_classified": len(new_classified),
        "documents_by_category": dict(
            Counter(categories.values())
        ),
        "chunks_by_category": dict(
            Counter(
                c["research_category"]
                for c in new_classified
            )
        ),
        "document_categories": categories
    }

    print("\n========== MIGRATION VALIDATION ==========")

    validate_unchanged(
        documents,
        new_documents,
        {"title", "doi", "license", "metadata"}
    )

    validate_unchanged(
        chunks,
        new_chunks,
        {"title"}
    )

    validate_unchanged(
        classified,
        new_classified,
        {"title", "research_category"}
    )

    validate_unchanged(
        enriched,
        new_enriched,
        {"title", "research_category"}
    )

    require(
        sha256(embeddings_path) == embedding_hash,
        "Embedding file changed"
    )

    print("Document text unchanged: True")
    print("Document sections unchanged: True")
    print("Chunk IDs and ordering unchanged: True")
    print("Passage text unchanged: True")
    print("Lexical tokens unchanged: True")
    print("Entities unchanged: True")
    print("Relationships unchanged: True")
    print("Embedding file unchanged: True")

    print("\n========== CLASSIFICATION SUMMARY ==========")

    print(json.dumps(
        report["documents_by_category"],
        indent=2
    ))

    print("\nMetadata field updates:", changes)

    if not apply:
        print("\nPREVIEW ONLY: No files modified.")
        print("Use --apply to execute the migration.")
        return

    if (
        documents == new_documents
        and chunks == new_chunks
        and classified == new_classified
        and enriched == new_enriched
        and old_report == report
    ):
        print("Already up to date.")
        return

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup = (
        DATA / "backup"
        / f"metadata_migration_{timestamp}"
    )

    staging = backup / "staging"

    staging.mkdir(
        parents=True,
        exist_ok=False
    )

    filenames = [
        DOCUMENTS,
        CHUNKS,
        CLASSIFIED,
        ENRICHED,
        CLASSIFICATION,
        EMBEDDING_METADATA,
    ]

    for filename in filenames:
        shutil.copy2(
            PROCESSED / filename,
            backup / filename
        )

    shutil.copy2(
        embeddings_path,
        backup / EMBEDDINGS
    )

    write_jsonl(staging / DOCUMENTS, new_documents)
    write_jsonl(staging / CHUNKS, new_chunks)
    write_jsonl(staging / CLASSIFIED, new_classified)
    write_jsonl(staging / ENRICHED, new_enriched)

    write_json(staging / CLASSIFICATION, report)

    metadata["corpus_sha256"] = sha256(
        staging / ENRICHED
    )

    write_json(
        staging / EMBEDDING_METADATA,
        metadata
    )

    try:
        for filename in filenames:
            (staging / filename).replace(
                PROCESSED / filename
            )

        require(
            sha256(PROCESSED / ENRICHED)
            == read_json(
                EMBEDDING_METADATA
            )["corpus_sha256"],
            "Final corpus hash mismatch"
        )

        require(
            sha256(embeddings_path) == embedding_hash,
            "Final embedding hash mismatch"
        )

        require(
            read_jsonl(ENRICHED) == new_enriched,
            "Final corpus validation failed"
        )

    except Exception:
        for filename in filenames:
            shutil.copy2(
                backup / filename,
                PROCESSED / filename
            )

        print("Migration failed. Files restored.")
        raise

    print("\n========== MIGRATION COMPLETE ==========")
    print("Documents:", len(new_documents))
    print("Chunks:", len(new_enriched))
    print("Embeddings preserved:", embeddings.shape)
    print("Embedding SHA-256:", embedding_hash)
    print("New corpus SHA-256:", metadata["corpus_sha256"])
    print("Backup:", backup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true"
    )

    args = parser.parse_args()

    main(apply=args.apply)
