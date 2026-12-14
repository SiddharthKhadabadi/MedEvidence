
import json
import time

from pathlib import Path
from collections import Counter

from tqdm import tqdm

from .hybrid_ner import HybridEntityExtractor
from .relationship_extractor import RelationshipExtractor


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

INPUT_PATH = DATA_DIR / "classified_chunks.jsonl"

OUTPUT_PATH = DATA_DIR / "enriched_chunks.jsonl"

REPORT_PATH = DATA_DIR / "extraction_report.json"

BATCH_SIZE = 8


def main():

    with INPUT_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    entity_extractor = HybridEntityExtractor()

    relationship_extractor = RelationshipExtractor()

    entity_counts = Counter()
    method_counts = Counter()
    relationship_counts = Counter()

    chunks_with_entities = 0
    chunks_with_relationships = 0

    start = time.perf_counter()

    with OUTPUT_PATH.open(
        "w", encoding="utf-8"
    ) as output_file:

        for index in tqdm(
            range(0, len(chunks), BATCH_SIZE),
            desc="Extracting medical information"
        ):

            batch = chunks[index:index + BATCH_SIZE]

            texts = [
                chunk["text"]
                for chunk in batch
            ]

            batch_entities = (
                entity_extractor.extract_batch(
                    texts,
                    batch_size=BATCH_SIZE
                )
            )

            for chunk, entities in zip(
                batch, batch_entities
            ):

                relationships = (
                    relationship_extractor.extract(
                        chunk["text"]
                    )
                )

                chunk["entities"] = entities

                chunk["relationships"] = relationships

                if entities:
                    chunks_with_entities += 1

                if relationships:
                    chunks_with_relationships += 1

                for entity in entities:

                    entity_counts[entity["label"]] += 1

                    method_counts[entity["method"]] += 1

                for relation in relationships:

                    relation["chunk_id"] = chunk["chunk_id"]

                    relation["document_id"] = (
                        chunk["document_id"]
                    )

                    relation["source_url"] = (
                        chunk["source_url"]
                    )

                    relationship_counts[
                        relation["relation"]
                    ] += 1

                output_file.write(
                    json.dumps(
                        chunk,
                        ensure_ascii=False
                    ) + "\n"
                )

    elapsed = time.perf_counter() - start

    report = {
        "chunks_processed": len(chunks),

        "chunks_with_entities": chunks_with_entities,

        "chunks_with_relationships": (
            chunks_with_relationships
        ),

        "total_entities": sum(entity_counts.values()),

        "total_relationships": sum(
            relationship_counts.values()
        ),

        "entities_by_type": dict(entity_counts),

        "entities_by_method": dict(method_counts),

        "relationships_by_type": dict(
            relationship_counts
        ),

        "transformer_model": "d4data/biomedical-ner-all",

        "aggregation_strategy": "average",

        "confidence_threshold": 0.55,

        "batch_size": BATCH_SIZE,

        "runtime_seconds": round(elapsed, 3)
    }

    with REPORT_PATH.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=2)

    print("\n========== EXTRACTION REPORT ==========")

    print(json.dumps(report, indent=2))

    print("\nEnriched chunks saved to:", OUTPUT_PATH)

    print("Report saved to:", REPORT_PATH)


if __name__ == "__main__":
    main()
