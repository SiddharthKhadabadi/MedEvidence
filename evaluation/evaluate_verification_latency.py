import sys
import json

from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.pipeline import MedEvidencePipeline

from evaluate_controlled_ablation import (
    bypass_verification,
    label_unverified_answer
)


EVALUATION_DIR = ROOT / "evaluation"

REPEATS = 3


def load_ground_truth():

    with (
        EVALUATION_DIR / "ground_truth.jsonl"
    ).open(encoding="utf-8-sig") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def prepare_upstream(pipeline, query):

    start = perf_counter()

    investigation = pipeline.engine.investigate(
        query
    )

    analysis = pipeline.analyzer.analyze(
        investigation
    )

    quality = pipeline.quality_filter.filter(
        investigation,
        analysis
    )

    latency = (
        perf_counter() - start
    ) * 1000

    return investigation, analysis, quality, latency


def run_configuration(
    pipeline,
    investigation,
    analysis,
    quality,
    configuration
):

    # Copy inputs before timing to avoid mutation
    # and isolate the two configurations.

    investigation = deepcopy(investigation)
    analysis = deepcopy(analysis)
    quality = deepcopy(quality)

    start = perf_counter()

    if configuration == "with_verification":

        verification = pipeline.verifier.verify(
            investigation,
            quality
        )

    else:

        verification = bypass_verification(
            investigation,
            quality
        )

    verification_latency = (
        perf_counter() - start
    ) * 1000

    generation_start = perf_counter()

    answer = pipeline.generator.generate(
        investigation,
        analysis,
        verification
    )

    if configuration == "without_verification":

        answer = label_unverified_answer(
            answer
        )

    generation_latency = (
        perf_counter() - generation_start
    ) * 1000

    total_latency = (
        perf_counter() - start
    ) * 1000

    return {
        "verification_or_bypass_ms":
            verification_latency,

        "generation_ms":
            generation_latency,

        "downstream_latency_ms":
            total_latency,

        "finding_count":
            answer["summary"]["finding_count"],

        "additional_retrieval_operations":
            verification["summary"].get(
                "additional_retrieval_operations",
                0
            )
    }


def main():

    print("Initialising MedEvidence...")

    pipeline = MedEvidencePipeline()

    truth = load_ground_truth()

    assert len(truth) == 50

    print(
        "Initialisation seconds:",
        round(pipeline.initialisation_seconds, 4)
    )

    print("Warming up pipeline...")

    pipeline.investigate(
        "Compare metformin and empagliflozin "
        "for HbA1c and kidney function."
    )

    records = []

    for index, item in enumerate(truth, start=1):

        query = item["query"]

        (
            investigation,
            analysis,
            quality,
            upstream_latency
        ) = prepare_upstream(
            pipeline,
            query
        )

        for repeat in range(REPEATS):

            configurations = [
                "without_verification",
                "with_verification"
            ]

            # Alternate execution order.

            if (index + repeat) % 2:

                configurations.reverse()

            for configuration in configurations:

                result = run_configuration(
                    pipeline,
                    investigation,
                    analysis,
                    quality,
                    configuration
                )

                records.append({
                    "query_id": item["query_id"],
                    "category": item["category"],
                    "answerable": item["answerable"],
                    "configuration": configuration,
                    "repeat": repeat + 1,
                    "upstream_latency_ms":
                        upstream_latency,

                    **result,

                    "estimated_pipeline_latency_ms": (
                        upstream_latency
                        + result["downstream_latency_ms"]
                    )
                })

        print(
            f"[{index:02d}/{len(truth)}] "
            f"{item['query_id']} completed"
        )

    df = pd.DataFrame(records)

    assert len(df) == 300

    assert (
        df["downstream_latency_ms"] >= 0
    ).all()

    assert (
        df.loc[
            df["configuration"]
            == "without_verification",
            "additional_retrieval_operations"
        ] == 0
    ).all()

    df.to_csv(
        EVALUATION_DIR
        / "verification_latency_results.csv",
        index=False
    )

    # Median across repeated runs for each query.

    per_query = df.groupby(
        [
            "query_id",
            "category",
            "configuration"
        ],
        as_index=False
    ).median(numeric_only=True)

    per_query.to_csv(
        EVALUATION_DIR
        / "verification_latency_per_query.csv",
        index=False
    )

    summary = []

    for configuration, group in per_query.groupby(
        "configuration"
    ):

        summary.append({
            "configuration": configuration,

            "mean_upstream_ms":
                group["upstream_latency_ms"].mean(),

            "mean_verification_or_bypass_ms":
                group["verification_or_bypass_ms"].mean(),

            "mean_generation_ms":
                group["generation_ms"].mean(),

            "mean_downstream_ms":
                group["downstream_latency_ms"].mean(),

            "mean_estimated_pipeline_ms":
                group[
                    "estimated_pipeline_latency_ms"
                ].mean(),

            "p95_estimated_pipeline_ms":
                group[
                    "estimated_pipeline_latency_ms"
                ].quantile(0.95),

            "mean_finding_count":
                group["finding_count"].mean(),

            "mean_additional_retrieval_operations":
                group[
                    "additional_retrieval_operations"
                ].mean()
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        EVALUATION_DIR
        / "verification_latency_summary.csv",
        index=False
    )

    paired = per_query.pivot(
        index="query_id",
        columns="configuration",
        values="downstream_latency_ms"
    )

    overhead = (
        paired["with_verification"]
        - paired["without_verification"]
    )

    paired["verification_overhead_ms"] = overhead

    paired.to_csv(
        EVALUATION_DIR
        / "verification_latency_paired.csv"
    )

    print(
        "\n========== VERIFICATION LATENCY ==========\n"
    )

    print(
        summary_df.round(4).to_string(index=False)
    )

    print(
        "\nMean additional downstream cost (ms):",
        round(overhead.mean(), 4)
    )

    print(
        "Median additional downstream cost (ms):",
        round(overhead.median(), 4)
    )

    print(
        "P95 additional downstream cost (ms):",
        round(overhead.quantile(0.95), 4)
    )

    print("\nTotal queries:", len(truth))
    print("Repeats:", REPEATS)
    print("Total experimental runs:", len(df))

    print("\nAll verification latency assertions passed.")
    print("Evaluation files saved successfully.")


if __name__ == "__main__":
    main()