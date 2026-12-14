import json
import hashlib
import re
import xml.etree.ElementTree as ET

from pathlib import Path
from time import perf_counter

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .pdf_loader import load_pdf
from .xml_loader import load_xml, extract_text
from .json_loader import load_json

from src.preprocessing.chunker import DocumentChunker

from src.extraction.document_classifier import (
    classify_document
)

from src.extraction.hybrid_ner import (
    HybridEntityExtractor
)

from src.extraction.relationship_extractor import (
    RelationshipExtractor
)


ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "data" / "processed"

UPLOAD_DIR = ROOT / "data" / "uploads"

DOCUMENTS_PATH = PROCESSED / "documents.jsonl"

CORPUS_PATH = PROCESSED / "enriched_chunks.jsonl"

EMBEDDINGS_PATH = PROCESSED / "embeddings.npy"

METADATA_PATH = PROCESSED / "embedding_metadata.json"


class IncrementalIngestion:

    def __init__(self, pipeline):

        self.pipeline = pipeline

        self.chunker = DocumentChunker()

        self.entity_extractor = None

        self.relationship_extractor = (
            RelationshipExtractor()
        )

        UPLOAD_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

    def read_documents(self):

        with DOCUMENTS_PATH.open(
            "r", encoding="utf-8"
        ) as file:

            return [
                json.loads(line)
                for line in file
                if line.strip()
            ]

    def prepare_metadata(
        self,
        filename,
        content,
        metadata
    ):

        digest = hashlib.sha256(
            content
        ).hexdigest()

        extension = Path(filename).suffix.lower()

        prepared = {
            "document_id": f"UPLOAD_{digest[:12]}",

            "title": "",

            "source": "User upload",

            "source_url": "",

            "year": None,

            "doi": None,

            "license": None,

            "article_type": "unknown",

            **metadata
        }

        if extension == ".xml":

            root = ET.fromstring(content)

            if root.tag != "article":

                raise ValueError(
                    "Only JATS article XML is supported."
                )

            article_meta = root.find(
                "./front/article-meta"
            )

            if article_meta is not None:

                title = extract_text(
                    article_meta.find(
                        "./title-group/article-title"
                    )
                )

                if title and not prepared["title"]:

                    prepared["title"] = title

                for element in article_meta.findall(
                    "article-id"
                ):

                    value = extract_text(element)

                    identifier_type = element.get(
                        "pub-id-type"
                    )

                    if identifier_type == "doi":

                        prepared["doi"] = value

                    elif identifier_type in {
                        "pmc", "pmcid"
                    }:

                        pmcid = (
                            value.upper()
                            if value.upper().startswith("PMC")
                            else f"PMC{value}"
                        )

                        prepared["document_id"] = pmcid

                        prepared["source"] = "Europe PMC"

                        prepared["source_url"] = (
                            "https://europepmc.org/articles/"
                            + pmcid
                        )

                if not prepared.get("year"):

                    for date in article_meta.findall(
                        "pub-date"
                    ):

                        year = extract_text(
                            date.find("year")
                        )

                        if year.isdigit():

                            prepared["year"] = int(year)

                            break

                prepared["article_type"] = root.get(
                    "article-type",
                    "unknown"
                )

        elif extension == ".json":

            study = json.loads(content)

            if not isinstance(study, dict):

                raise ValueError(
                    "Expected a ClinicalTrials.gov study."
                )

            identification = study.get(
                "protocolSection", {}
            ).get(
                "identificationModule", {}
            )

            nct_id = identification.get(
                "nctId", ""
            )

            if not re.fullmatch(
                r"NCT\d{8}", nct_id
            ):

                raise ValueError(
                    "Invalid ClinicalTrials.gov JSON."
                )

            prepared["document_id"] = nct_id

        if prepared.get("doi"):

            if not prepared.get("source_url"):

                prepared["source_url"] = (
                    "https://doi.org/"
                    + prepared["doi"]
                )

        if extension == ".xml":

            prepared["title"] = (
                prepared["title"]
                or Path(filename).stem
            )

        return prepared

    def normalise_doi(self, doi):

        return (
            str(doi or "")
            .lower()
            .strip()
            .removeprefix("https://doi.org/")
            .removeprefix("http://doi.org/")
            .removeprefix("doi:")
            .strip()
        )

    def check_duplicates(
        self,
        document,
        existing_documents
    ):

        new_doi = self.normalise_doi(
            document.get("doi")
        )

        for existing in existing_documents:

            if document["sha256"] == existing["sha256"]:

                raise ValueError(
                    "Exact duplicate of "
                    + existing["document_id"]
                )

            if (
                document["document_id"]
                == existing["document_id"]
            ):

                raise ValueError(
                    "Document ID already exists: "
                    + existing["document_id"]
                )

            existing_doi = self.normalise_doi(
                existing.get("doi")
            )

            if new_doi and new_doi == existing_doi:

                raise ValueError(
                    "Duplicate DOI: "
                    + new_doi
                )

        # Near-duplicate detection using TF-IDF.
        texts = [
            existing["text"]
            for existing in existing_documents
        ]

        texts.append(document["text"])

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        matrix = vectorizer.fit_transform(texts)

        scores = cosine_similarity(
            matrix[-1],
            matrix[:-1]
        )[0]

        if len(scores):

            best_index = int(np.argmax(scores))

            best_score = float(scores[best_index])

            if best_score >= 0.85:

                raise ValueError(
                    "Possible near duplicate of "
                    + existing_documents[
                        best_index
                    ]["document_id"]
                    + f" (similarity: {best_score:.3f})"
                )

            return best_score

        return 0.0

    def enrich_chunks(self, chunks):

        if self.entity_extractor is None:

            self.entity_extractor = (
                HybridEntityExtractor()
            )

        batch_size = 8

        for index in range(
            0, len(chunks), batch_size
        ):

            batch = chunks[
                index:index + batch_size
            ]

            texts = [
                chunk["text"]
                for chunk in batch
            ]

            entities = (
                self.entity_extractor.extract_batch(
                    texts,
                    batch_size=batch_size
                )
            )

            for chunk, extracted in zip(
                batch, entities
            ):

                chunk["entities"] = extracted

                relationships = (
                    self.relationship_extractor.extract(
                        chunk["text"]
                    )
                )

                for relation in relationships:

                    relation["chunk_id"] = (
                        chunk["chunk_id"]
                    )

                    relation["document_id"] = (
                        chunk["document_id"]
                    )

                    relation["source_url"] = (
                        chunk["source_url"]
                    )

                chunk["relationships"] = relationships

        return chunks

    def save_updates(
        self,
        document,
        new_chunks,
        new_embeddings
    ):

        # Prepare updated data before replacing files.

        updated_chunks = (
            self.pipeline.chunks + new_chunks
        )

        updated_embeddings = np.vstack([
            self.pipeline.semantic.embeddings,
            new_embeddings
        ])

        chunk_ids = [
            chunk["chunk_id"]
            for chunk in updated_chunks
        ]

        if len(chunk_ids) != len(set(chunk_ids)):

            raise ValueError(
                "Duplicate chunk IDs detected."
            )

        if len(updated_chunks) != len(updated_embeddings):

            raise ValueError(
                "Embedding and corpus counts differ."
            )

        if not np.isfinite(updated_embeddings).all():

            raise ValueError(
                "Invalid embedding values."
            )

        corpus_bytes = CORPUS_PATH.read_bytes()

        current_hash = hashlib.sha256(
            corpus_bytes
        ).hexdigest()

        if current_hash != (
            self.pipeline.semantic.metadata[
                "corpus_sha256"
            ]
        ):

            raise ValueError(
                "Corpus changed on disk. "
                "Restart the application."
            )

        if corpus_bytes and not corpus_bytes.endswith(
            b"\n"
        ):

            corpus_bytes += b"\n"

        new_corpus_bytes = corpus_bytes + "".join(
            json.dumps(
                chunk,
                ensure_ascii=False
            ) + "\n"
            for chunk in new_chunks
        ).encode("utf-8")

        documents_bytes = DOCUMENTS_PATH.read_bytes()

        if documents_bytes and not documents_bytes.endswith(
            b"\n"
        ):

            documents_bytes += b"\n"

        documents_bytes += (
            json.dumps(
                document,
                ensure_ascii=False
            ) + "\n"
        ).encode("utf-8")

        metadata = {
            **self.pipeline.semantic.metadata,

            "chunk_count": len(updated_chunks),

            "chunk_ids": chunk_ids,

            "storage_mb":
                updated_embeddings.nbytes / 1_000_000,

            "corpus_sha256": hashlib.sha256(
                new_corpus_bytes
            ).hexdigest(),

            "last_incremental_update": {
                "document_id": document["document_id"],

                "new_chunks": len(new_chunks),

                "reused_embeddings":
                    len(self.pipeline.chunks)
            }
        }

        # Write temporary files first.

        corpus_temp = CORPUS_PATH.with_suffix(
            ".jsonl.tmp"
        )

        documents_temp = DOCUMENTS_PATH.with_suffix(
            ".jsonl.tmp"
        )

        embeddings_temp = EMBEDDINGS_PATH.with_suffix(
            ".tmp.npy"
        )

        metadata_temp = METADATA_PATH.with_suffix(
            ".json.tmp"
        )

        corpus_temp.write_bytes(new_corpus_bytes)

        documents_temp.write_bytes(documents_bytes)

        np.save(
            embeddings_temp,
            updated_embeddings
        )

        metadata_temp.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8"
        )

        # Retain original data for rollback.

        replacements = [
            (corpus_temp, CORPUS_PATH),
            (documents_temp, DOCUMENTS_PATH),
            (embeddings_temp, EMBEDDINGS_PATH),
            (metadata_temp, METADATA_PATH)
        ]

        originals = {
            target: target.read_bytes()
            for _, target in replacements
        }

        try:

            for temporary, target in replacements:

                temporary.replace(target)

        except Exception:

            for target, content in originals.items():

                target.write_bytes(content)

            raise

        finally:

            for temporary, _ in replacements:

                temporary.unlink(missing_ok=True)

    def add_document(
        self,
        filename,
        content,
        metadata=None
    ):

        start = perf_counter()

        metadata = metadata or {}

        extension = Path(filename).suffix.lower()

        loaders = {
            ".pdf": load_pdf,
            ".xml": load_xml,
            ".json": load_json
        }

        if extension not in loaders:

            raise ValueError(
                "Unsupported document format."
            )

        if not content:

            raise ValueError("Empty file.")

        if len(content) > 25 * 1024 * 1024:

            raise ValueError(
                "File exceeds the 25 MB upload limit."
            )

        existing_documents = self.read_documents()

        digest = hashlib.sha256(
            content
        ).hexdigest()

        for existing in existing_documents:

            if existing["sha256"] == digest:

                raise ValueError(
                    "Exact duplicate of "
                    + existing["document_id"]
                )

        prepared = self.prepare_metadata(
            filename,
            content,
            metadata
        )

        file_path = UPLOAD_DIR / (
            digest + extension
        )

        file_path.write_bytes(content)

        try:

            document = loaders[extension](
                file_path,
                prepared
            ).to_dict()

            if not document["text"].strip():

                raise ValueError(
                    "No readable document text."
                )

            document["file_path"] = (
                file_path.relative_to(ROOT).as_posix()
            )

            document["word_count"] = len(
                document["text"].split()
            )

            duplicate_score = self.check_duplicates(
                document,
                existing_documents
            )

            category = classify_document(document)

            document["research_category"] = category

            new_chunks = self.chunker.chunk_document(
                document
            )

            if not new_chunks:

                raise ValueError(
                    "No passages could be generated."
                )

            for chunk in new_chunks:

                chunk["research_category"] = category

            new_chunks = self.enrich_chunks(
                new_chunks
            )

            embedding_start = perf_counter()

            new_embeddings = (
                self.pipeline.semantic.model.encode(
                    [
                        chunk["text"]
                        for chunk in new_chunks
                    ],
                    batch_size=32,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False
                ).astype(np.float32)
            )

            embedding_seconds = (
                perf_counter() - embedding_start
            )

            self.save_updates(
                document,
                new_chunks,
                new_embeddings
            )

        except Exception:

            file_path.unlink(missing_ok=True)

            raise

        return {
            "document_id": document["document_id"],

            "title": document["title"],

            "format": document["file_format"],

            "category": category,

            "year": document.get("year"),

            "near_duplicate_similarity":
                duplicate_score,

            "new_chunks": len(new_chunks),

            "reused_embeddings":
                len(self.pipeline.chunks),

            "new_embeddings":
                len(new_embeddings),

            "total_chunks":
                len(self.pipeline.chunks)
                + len(new_chunks),

            "embedding_seconds":
                embedding_seconds,

            "total_seconds":
                perf_counter() - start
        }