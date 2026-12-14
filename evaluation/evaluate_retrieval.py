import json
import sys
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.pipeline import MedEvidencePipeline


EVALUATION_DIR = ROOT / "evaluation"

RETRIEVAL_DEPTHS = [3, 5, 10]


def load_ground_truth():

    path = EVALUATION_DIR / "ground_truth.jsonl"

    with path.open(encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def calculate_metrics(retrieved_ids, relevant_ids, k):

    relevant_ids = set(relevant_ids)

    retrieved_ids = retrieved_ids[:k]

    matched = set(retrieved_ids) & relevant_ids

    precision = len(matched) / k

    recall = (
        len(matched) / len(relevant_ids)
        if relevant_ids else 0.0
    )

    reciprocal_rank = 0.0

    for rank, item_id in enumerate(
        retrieved_ids, start=1
    ):

        if item_id in relevant_ids:

            reciprocal_rank = 1.0 / rank
            break

    hit = int(bool(matched))

    return {
        "precision": precision,
        "recall": recall,
        "reciprocal_rank": reciprocal_rank,
        "hit": hit
    }


def calculate_document_metrics(
    results,
    relevant_document_ids
):

    retrieved_documents = list(dict.fromkeys(
        result["document_id"]
        for result in results
    ))

    relevant_documents = set(
        relevant_document_ids
    )

    matched_documents = (
        set(retrieved_documents)
        & relevant_documents
    )

    precision = (
        len(matched_documents)
        / len(retrieved_documents)
        if retrieved_documents else 0.0
    )

    recall = (
        len(matched_documents)
        / len(relevant_documents)
        if relevant_documents else 0.0
    )

    reciprocal_rank = 0.0

    for rank, document_id in enumerate(
        retrieved_documents, start=1
    ):

        if document_id in relevant_documents:

            reciprocal_rank = 1.0 / rank
            break

    return {
        "document_precision": precision,
        "document_recall": recall,
        "document_mrr": reciprocal_rank,
        "document_hit": int(bool(matched_documents)),
        "all_required_documents": int(
            bool(relevant_documents)
            and relevant_documents.issubset(
                retrieved_documents
            )
        )
    }


def main():

    queries = load_ground_truth()

    assert len(queries) == 50

    print("Initialising MedEvidence...")

    pipeline = MedEvidencePipeline()

    print("\nCorpus statistics:")

    for key, value in (
        pipeline.corpus_statistics().items()
    ):
        print(f"{key}: {value}")

    # Warm up all retrieval methods before timing.
    pipeline.compare_retrieval(
        "type 2 diabetes research",
        top_k=5
    )

    records = []

    experiment_start = time.perf_counter()

    for k in RETRIEVAL_DEPTHS:

        print("\n" + "=" * 70)
        print(f"Evaluating retrieval depth K = {k}")
        print("=" * 70)

        for index, query in enumerate(
            queries, start=1
        ):

            comparison = pipeline.compare_retrieval(
                query["query"],
                top_k=k
            )

            for method, response in comparison.items():

                results = response["results"]

                retrieved_chunk_ids = [
                    result["chunk_id"]
                    for result in results
                ]

                retrieved_document_ids = list(
                    dict.fromkeys(
                        result["document_id"]
                        for result in results
                    )
                )

                record = {
                    "query_id": query["query_id"],
                    "query": query["query"],
                    "category": query["category"],
                    "answerable": query["answerable"],
                    "method": method,
                    "k": k,
                    "latency_ms": response["latency_ms"],
                    "result_count": len(results),
                    "document_count": len(
                        retrieved_document_ids
                    ),
                    "retrieved_chunk_ids": json.dumps(
                        retrieved_chunk_ids
                    ),
                    "retrieved_document_ids": json.dumps(
                        retrieved_document_ids
                    ),
                    "empty_retrieval": int(
                        len(results) == 0
                    )
                }

                if query["answerable"]:

                    passage_metrics = calculate_metrics(
                        retrieved_chunk_ids,
                        query["relevant_chunk_ids"],
                        k
                    )

                    document_metrics = (
                        calculate_document_metrics(
                            results,
                            query["relevant_document_ids"]
                        )
                    )

                    record.update(passage_metrics)
                    record.update(document_metrics)

                records.append(record)

            print(
                f"[{index:02d}/{len(queries)}] "
                f"{query['query_id']} completed"
            )

    total_seconds = (
        time.perf_counter() - experiment_start
    )

    results_df = pd.DataFrame(records)

    assert len(results_df) == 750

    results_df.to_csv(
        EVALUATION_DIR / "retrieval_results.csv",
        index=False
    )

    answerable_df = results_df[
        results_df["answerable"] == True
    ].copy()

    unanswerable_df = results_df[
        results_df["answerable"] == False
    ].copy()

    assert len(answerable_df) == 600
    assert len(unanswerable_df) == 150

    # Passage-level and document-level evaluation.
    summary = (
        answerable_df
        .groupby(["method", "k"])
        .agg(
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            mrr=("reciprocal_rank", "mean"),
            hit_rate=("hit", "mean"),
            document_precision=(
                "document_precision", "mean"
            ),
            document_recall=(
                "document_recall", "mean"
            ),
            document_mrr=("document_mrr", "mean"),
            document_hit_rate=("document_hit", "mean"),
            mean_latency_ms=("latency_ms", "mean"),
            median_latency_ms=("latency_ms", "median"),
            p95_latency_ms=(
                "latency_ms",
                lambda values: values.quantile(0.95)
            ),
            mean_document_count=(
                "document_count", "mean"
            )
        )
        .reset_index()
    )

    summary.to_csv(
        EVALUATION_DIR / "retrieval_summary.csv",
        index=False
    )

    # Performance by query category.
    category_summary = (
        answerable_df
        .groupby(["category", "method", "k"])
        .agg(
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            mrr=("reciprocal_rank", "mean"),
            hit_rate=("hit", "mean"),
            document_recall=(
                "document_recall", "mean"
            ),
            mean_latency_ms=("latency_ms", "mean")
        )
        .reset_index()
    )

    category_summary.to_csv(
        EVALUATION_DIR / "retrieval_by_category.csv",
        index=False
    )

    # Multi-document retrieval coverage.
    relationship_df = answerable_df[
        answerable_df["category"] == "relationship"
    ]

    relationship_summary = (
        relationship_df
        .groupby(["method", "k"])
        .agg(
            document_recall=(
                "document_recall", "mean"
            ),
            complete_document_coverage=(
                "all_required_documents", "mean"
            ),
            mean_latency_ms=("latency_ms", "mean")
        )
        .reset_index()
    )

    relationship_summary.to_csv(
        EVALUATION_DIR / "multi_document_retrieval.csv",
        index=False
    )

    # Negative controls are evaluated separately.
    negative_summary = (
        unanswerable_df
        .groupby(["method", "k"])
        .agg(
            empty_retrieval_rate=(
                "empty_retrieval", "mean"
            ),
            mean_result_count=("result_count", "mean"),
            mean_latency_ms=("latency_ms", "mean")
        )
        .reset_index()
    )

    negative_summary.to_csv(
        EVALUATION_DIR / "negative_retrieval_results.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 70)

    print(
        summary.round(4).to_string(index=False)
    )

    print("\n========== RESULTS AT K = 5 ==========")

    print(
        summary[summary["k"] == 5]
        .sort_values("mrr", ascending=False)
        .round(4)
        .to_string(index=False)
    )

    print("\n========== MULTI-DOCUMENT RESULTS ==========")

    print(
        relationship_summary[
            relationship_summary["k"] == 5
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n========== NEGATIVE CONTROLS ==========")

    print(
        negative_summary[
            negative_summary["k"] == 5
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nTotal queries:", len(queries))
    print("Total retrieval experiments:", len(results_df))
    print("Answerable experiments:", len(answerable_df))
    print("Negative control experiments:", len(unanswerable_df))
    print(f"Total evaluation time: {total_seconds:.3f} seconds")

    print("\nAll retrieval evaluation assertions passed.")
    print("Evaluation results saved successfully.")


if __name__ == "__main__":
    main()