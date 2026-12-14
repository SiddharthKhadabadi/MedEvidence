
from transformers import AutoTokenizer

from .text_cleaner import (
    lexical_tokenize,
    semantic_preprocess
)


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 220
CHUNK_OVERLAP = 40


class DocumentChunker:

    def __init__(
        self,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    ):

        if not 0 <= overlap < chunk_size <= 254:
            raise ValueError(
                "Invalid chunk size or overlap"
            )

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.stride = chunk_size - overlap

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            use_fast=True
        )

    def chunk_document(self, document):

        chunks = []

        for section in document["sections"]:

            text = semantic_preprocess(
                section["text"]
            )

            if not text:
                continue

            encoded = self.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
                verbose=False
            )

            offsets = encoded["offset_mapping"]

            total_tokens = len(offsets)

            for start in range(
                0, total_tokens, self.stride
            ):

                end = min(
                    start + self.chunk_size,
                    total_tokens
                )

                char_start = offsets[start][0]
                char_end = offsets[end - 1][1]

                chunk_text = text[
                    char_start:char_end
                ]

                chunk = {
                    "chunk_id": (
                        f"{document['document_id']}"
                        f"_{section['section_id']}"
                        f"_{start}"
                    ),

                    "document_id": document["document_id"],
                    "title": document["title"],
                    "section_id": section["section_id"],
                    "section_heading": section["heading"],

                    "page_number": section.get(
                        "page_number"
                    ),

                    "text": chunk_text,

                    "lexical_tokens": lexical_tokenize(
                        chunk_text
                    ),

                    "token_count": end - start,
                    "token_start": start,
                    "token_end": end,

                    "char_start": char_start,
                    "char_end": char_end,

                    "source": document["source"],
                    "source_url": document["source_url"],
                    "file_format": document["file_format"],
                    "document_type": document["document_type"],
                    "year": document.get("year"),
                    "drugs": document.get("drugs", [])
                }

                chunks.append(chunk)

                if end == total_tokens:
                    break

        return chunks
