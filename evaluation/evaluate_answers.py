import json
import sys
import re
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.pipeline import MedEvidencePipeline


EVALUATION_DIR = ROOT / "evaluation"


def load_ground_truth():

    with (
        EVALUATION_DIR / "ground_truth.jsonl"
    ).open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def extract_citations(answer_text):

    document_ids = re.findall(
        r"Document:\s*([^\s.]+)",
        answer_text
    )

    chunk_ids = re.findall(
        r"Chunk:\s*([^\s.]+)",
        answer_text
    )

    return set(document_ids), set(chunk_ids)


def main():

    queries = load_ground_truth()

    print("Initialising MedEvidence...")

    pipeline = MedEvidencePipeline()

    # Warm up the complete pipeline.
    pipeline.investigate(
        "type 2 diabetes research"
    )

    records = []
    detailed_results = []

    start = time.perf_counter()

    for index, query in enumerate(
        queries, start=1
    ):

        result = pipeline.investigate(
            query["query"]
        )

        answer = result["answer"]

        answer_text = answer["answer"]

        answer_summary = answer["summary"]

        verification_summary = (
            result["verification"]["summary"]
        )

        cited_documents, cited_chunks = (
            extract_citations(answer_text)
        )

        relevant_documents = set(
            query["relevant_document_ids"]
        )

        relevant_chunks = set(
            query["relevant_chunk_ids"]
        )

        matched_documents = (
            cited_documents & relevant_documents
        )

        matched_chunks = (
            cited_chunks & relevant_chunks
        )

        finding_count = answer_summary[
            "finding_count"
        ]

        abstained = finding_count == 0

        expected_abstention = (
            not query["answerable"]
        )

        record = {
            "query_id": query["query_id"],
            "query": query["query"],
            "category": query["category"],
            "answerable": query["answerable"],

            "reference_answer": (
                query["reference_answer"]
            ),

            "generated_answer": answer_text,

            "finding_count": finding_count,

            "reference_count": answer_summary.get(
                "reference_count", 0
            ),

            "document_count": answer_summary.get(
                "document_count", 0
            ),

            "missing_steps": answer_summary.get(
                "missing_steps", 0
            ),

            "potential_conflicts": answer_summary.get(
                "potential_conflicts", 0
            ),

            "abstained": int(abstained),

            "expected_abstention": int(
                expected_abstention
            ),

            "abstention_correct": int(
                abstained == expected_abstention
            ),

            "cited_document_ids": json.dumps(
                sorted(cited_documents)
            ),

            "cited_chunk_ids": json.dumps(
                sorted(cited_chunks)
            ),

            "document_hit": int(
                bool(matched_documents)
            ),

            "passage_hit": int(
                bool(matched_chunks)
            ),

            "recovered_claims": (
                verification_summary.get(
                    "recovered_claims", 0
                )
            ),

            "additional_retrieval_operations": (
                verification_summary.get(
                    "additional_retrieval_operations", 0
                )
            ),

            "latency_ms": result["latency_ms"]
        }

        if query["answerable"]:

            record["document_recall"] = (
                len(matched_documents)
                / len(relevant_documents)
            )

            record["passage_recall"] = (
                len(matched_chunks)
                / len(relevant_chunks)
            )

            record["all_required_documents"] = int(
                relevant_documents.issubset(
                    cited_documents
                )
            )

        records.append(record)

        detailed_results.append({
            "ground_truth": query,
            "pipeline_result": result
        })

        print(
            f"[{index:02d}/{len(queries)}] "
            f"{query['query_id']} | "
            f"Findings: {finding_count} | "
            f"Abstained: {abstained} | "
            f"Latency: {result['latency_ms']:.2f} ms"
        )

    elapsed = time.perf_counter() - start

    df = pd.DataFrame(records)

    assert len(df) == 50

    df.to_csv(
        EVALUATION_DIR / "answer_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    with (
        EVALUATION_DIR / "detailed_answer_results.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            detailed_results,
            file,
            indent=2,
            ensure_ascii=False,
            default=str
        )

    answerable = df[df["answerable"] == True]

    negative = df[df["answerable"] == False]

    relationship = df[
        df["category"] == "relationship"
    ]

    summary = {
        "total_queries": len(df),

        "answerable_queries": len(answerable),

        "unanswerable_queries": len(negative),

        "overall_answerability_accuracy": float(
            df["abstention_correct"].mean()
        ),

        "answerable_response_rate": float(
            1 - answerable["abstained"].mean()
        ),

        "negative_control_abstention_rate": float(
            negative["abstained"].mean()
        ),

        "document_hit_rate": float(
            answerable["document_hit"].mean()
        ),

        "passage_hit_rate": float(
            answerable["passage_hit"].mean()
        ),

        "mean_document_recall": float(
            answerable["document_recall"].mean()
        ),

        "mean_passage_recall": float(
            answerable["passage_recall"].mean()
        ),

        "multi_document_complete_coverage": float(
            relationship[
                "all_required_documents"
            ].mean()
        ),

        "total_recovered_claims": int(
            df["recovered_claims"].sum()
        ),

        "total_additional_retrieval_operations": int(
            df["additional_retrieval_operations"].sum()
        ),

        "mean_latency_ms": float(
            df["latency_ms"].mean()
        ),

        "median_latency_ms": float(
            df["latency_ms"].median()
        ),

        "p95_latency_ms": float(
            df["latency_ms"].quantile(0.95)
        ),

        "evaluation_seconds": elapsed
    }

    with (
        EVALUATION_DIR / "answer_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(summary, file, indent=2)

    # Prepare a separate human assessment worksheet.

    review = df[[
        "query_id",
        "category",
        "query",
        "answerable",
        "reference_answer",
        "generated_answer",
        "cited_document_ids",
        "cited_chunk_ids"
    ]].copy()

    review["correctness_score"] = ""
    review["completeness_score"] = ""
    review["citation_support_score"] = ""
    review["reviewer_notes"] = ""

    review.to_csv(
        EVALUATION_DIR / "answer_human_review.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)
    print("ANSWER EVALUATION SUMMARY")
    print("=" * 70)

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\n========== NEGATIVE CONTROLS ==========")

    print(
        negative[[
            "query_id",
            "abstained",
            "finding_count",
            "abstention_correct"
        ]].to_string(index=False)
    )

    print("\nAll 50 investigations completed.")
    print("Answer evaluation results saved.")


if __name__ == "__main__":
    main()