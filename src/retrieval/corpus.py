
import json

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

CORPUS_PATH = (
    ROOT / "data" / "processed"
    / "enriched_chunks.jsonl"
)


def load_corpus(path=CORPUS_PATH):

    with Path(path).open(
        "r", encoding="utf-8"
    ) as file:

        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not chunks:
        raise ValueError("Corpus is empty.")

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found.")

    return chunks
