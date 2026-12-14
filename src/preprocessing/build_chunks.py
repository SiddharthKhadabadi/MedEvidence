
import json
import time

from pathlib import Path
from collections import Counter
from statistics import mean

from .chunker import DocumentChunker


ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data" / "processed" / "documents.jsonl"
)

OUTPUT_PATH = (
    ROOT / "data" / "processed" / "chunks.jsonl"
)

REPORT_PATH = (
    ROOT / "data" / "processed" / "chunking_report.json"
)


def main():

    start_time = time.perf_counter()

    chunker = DocumentChunker(
        chunk_size=220,
        overlap=40
    )

    chunk_counts = Counter()
    format_counts = Counter()
    token_counts = []
    chunk_ids = set()

    document_count = 0

    with INPUT_PATH.open(
        "r", encoding="utf-8"
    ) as input_file, OUTPUT_PATH.open(
        "w", encoding="utf-8"
    ) as output_file:

        for line in input_file:

            if not line.strip():
                continue

            document = json.loads(line)

            chunks = chunker.chunk_document(
                document
            )

            document_count += 1

            for chunk in chunks:

                assert chunk["text"].strip()

                assert (
                    chunk["chunk_id"] not in chunk_ids
                ), "Duplicate chunk ID"

                actual_tokens = len(
                    chunker.tokenizer(
                        chunk["text"],
                        add_special_tokens=True,
                        truncation=False,
                        verbose=False
                    )["input_ids"]
                )

                assert actual_tokens <= 256, (
                    "Chunk exceeds model token limit"
                )

                chunk_ids.add(chunk["chunk_id"])

                token_counts.append(
                    chunk["token_count"]
                )

                chunk_counts[
                    chunk["document_id"]
                ] += 1

                format_counts[
                    chunk["file_format"]
                ] += 1

                output_file.write(
                    json.dumps(
                        chunk,
                        ensure_ascii=False
                    ) + "\n"
                )

            print(
                document["document_id"],
                "->",
                len(chunks),
                "chunks"
            )

    if not token_counts:
        raise RuntimeError("No chunks generated")

    elapsed = time.perf_counter() - start_time

    report = {
        "documents_processed": document_count,
        "total_chunks": len(token_counts),
        "chunk_size": chunker.chunk_size,
        "overlap": chunker.overlap,
        "stride": chunker.stride,

        "minimum_tokens": min(token_counts),
        "maximum_tokens": max(token_counts),
        "average_tokens": round(
            mean(token_counts), 2
        ),

        "chunks_by_format": dict(format_counts),
        "chunks_by_document": dict(chunk_counts),

        "runtime_seconds": round(elapsed, 3)
    }

    with REPORT_PATH.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=2)

    print("\n" + "=" * 60)
    print("CHUNKING SUMMARY")
    print("=" * 60)

    print(json.dumps(report, indent=2))

    print("\nChunks saved to:", OUTPUT_PATH)
    print("Report saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()
