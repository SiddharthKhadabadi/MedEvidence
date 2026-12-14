import json
import sys
import re
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.reasoning.answer_generator import AnswerGenerator


EVALUATION_DIR = ROOT / "evaluation"


def load_results():

    with (
        EVALUATION_DIR / "detailed_answer_results.json"
    ).open(encoding="utf-8") as file:

        return json.load(file)


def bypass_verification(investigation, quality):

    findings = []

    for claim in quality["accepted"]:

        candidate = deepcopy(claim)

        # Compatibility flag required by the generator.
        # This does NOT mean verification was performed.
        candidate["source_valid"] = True

        candidate["verification_status"] = (
            "not_independently_verified"
        )

        candidate["additional_support"] = []
        candidate["potential_conflicts"] = []

        findings.append(candidate)

    covered_steps = {
        step_id
        for claim in findings
        for step_id in claim["matched_steps"]
    }

    missing_steps = [
        step
        for step in investigation["plan"]["subqueries"]
        if step["step_id"] not in covered_steps
    ]

    return {
        "findings": findings,
        "missing_steps": missing_steps,
        "additional_evidence": [],
        "recovered_claims": [],
        "summary": {
            "additional_retrieval_operations": 0
        }
    }


def label_unverified_answer(answer):

    # Correct verification-specific wording in the
    # original generator for the bypass experiment.

    text = answer["answer"]

    replacements = {
        "## Source-supported findings":
            "## Unverified candidate findings",

        "No sufficiently relevant source-supported "
        "findings were identified":
            "No suitable candidate findings were identified",

        "No potential contradictions were identified "
        "among the independently checked findings. "
        "This does not establish scientific consensus.":
            "Independent contradiction verification "
            "was disabled in this experiment.",

        "source-supported findings from":
            "unverified candidate findings from",

        "at least one source-supported finding":
            "at least one unverified candidate finding"
    }

    for original, replacement in replacements.items():

        text = text.replace(original, replacement)

    answer["answer"] = (
        "**Experimental configuration: "
        "independent verification disabled.**\n\n"
        + text
    )

    return answer


def evaluate_answer(truth, answer, configuration, latency):

    references = answer["references"]

    documents = {
        reference["document_id"]
        for reference in references.values()
    }

    chunks = {
        reference["chunk_id"]
        for reference in references.values()
    }

    relevant_documents = set(
        truth["relevant_document_ids"]
    )

    relevant_chunks = set(
        truth["relevant_chunk_ids"]
    )

    finding_count = answer["summary"]["finding_count"]

    abstained = finding_count == 0

    record = {
        "query_id": truth["query_id"],
        "category": truth["category"],
        "query": truth["query"],
        "answerable": truth["answerable"],
        "configuration": configuration,
        "reference_answer": truth["reference_answer"],
        "generated_answer": answer["answer"],
        "finding_count": finding_count,
        "abstained": int(abstained),
        "answerability_correct": int(
            abstained == (not truth["answerable"])
        ),
        "document_count": len(documents),
        "reference_count": len(references),
        "missing_steps": answer["summary"]["missing_steps"],
        "generation_latency_ms": latency,
        "cited_document_ids": json.dumps(sorted(documents)),
        "cited_chunk_ids": json.dumps(sorted(chunks))
    }

    if truth["answerable"]:

        record.update({
            "document_hit": int(
                bool(documents & relevant_documents)
            ),
            "document_recall": (
                len(documents & relevant_documents)
                / len(relevant_documents)
            ),
            "passage_hit": int(
                bool(chunks & relevant_chunks)
            ),
            "passage_recall": (
                len(chunks & relevant_chunks)
                / len(relevant_chunks)
            ),
            "complete_document_coverage": int(
                relevant_documents.issubset(documents)
            )
        })

    return record


def main():

    results = load_results()

    generator = AnswerGenerator()

    records = []

    original_matches = 0

    for index, item in enumerate(results, start=1):

        truth = item["ground_truth"]
        pipeline = item["pipeline_result"]

        investigation = pipeline["investigation"]
        analysis = pipeline["analysis"]
        quality = pipeline["quality"]

        # Configuration A: bypass verification.

        start = perf_counter()

        bypass = bypass_verification(
            investigation,
            quality
        )

        answer_without = generator.generate(
            investigation,
            analysis,
            bypass
        )

        answer_without = label_unverified_answer(
            answer_without
        )

        latency_without = (
            perf_counter() - start
        ) * 1000

        # Configuration B: original verification results.

        start = perf_counter()

        answer_with = generator.generate(
            investigation,
            analysis,
            pipeline["verification"]
        )

        latency_with = (
            perf_counter() - start
        ) * 1000

        # Confirm that the original answer is reproducible.

        assert (
            answer_with["answer"]
            == pipeline["answer"]["answer"]
        ), f"Original answer mismatch: {truth['query_id']}"

        original_matches += 1

        assert (
            answer_without["summary"]["finding_count"]
            == len(quality["accepted"])
        )

        assert all(
            claim["verification_status"]
            == "not_independently_verified"
            for claim in answer_without["findings"]
        )

        records.append(
            evaluate_answer(
                truth,
                answer_without,
                "without_verification",
                latency_without
            )
        )

        records.append(
            evaluate_answer(
                truth,
                answer_with,
                "with_verification",
                latency_with
            )
        )

        print(
            f"[{index:02d}/{len(results)}] "
            f"{truth['query_id']} | "
            f"Without: "
            f"{answer_without['summary']['finding_count']} | "
            f"With: "
            f"{answer_with['summary']['finding_count']}"
        )

    df = pd.DataFrame(records)

    assert len(results) == 50
    assert len(df) == 100
    assert original_matches == 50

    df.to_csv(
        EVALUATION_DIR / "controlled_ablation_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = []

    for configuration, group in df.groupby(
        "configuration",
        sort=False
    ):

        positive = group[group["answerable"] == True]

        negative = group[group["answerable"] == False]

        relationship = positive[
            positive["category"] == "relationship"
        ]

        summary.append({
            "configuration": configuration,
            "total_queries": len(group),
            "total_findings": int(
                group["finding_count"].sum()
            ),
            "answerability_accuracy": (
                group["answerability_correct"].mean()
            ),
            "answerable_response_rate": (
                1 - positive["abstained"].mean()
            ),
            "negative_abstention_rate": (
                negative["abstained"].mean()
            ),
            "document_hit_rate": (
                positive["document_hit"].mean()
            ),
            "document_recall": (
                positive["document_recall"].mean()
            ),
            "passage_hit_rate": (
                positive["passage_hit"].mean()
            ),
            "passage_recall": (
                positive["passage_recall"].mean()
            ),
            "complete_multi_document_coverage": (
                relationship[
                    "complete_document_coverage"
                ].mean()
            ),
            "mean_missing_steps": (
                group["missing_steps"].mean()
            ),
            "mean_generation_latency_ms": (
                group["generation_latency_ms"].mean()
            )
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        EVALUATION_DIR / "controlled_ablation_summary.csv",
        index=False
    )

    # Prepare paired answers for factual assessment.

    review = df[[
        "query_id",
        "category",
        "configuration",
        "query",
        "reference_answer",
        "generated_answer"
    ]].copy()

    review["correctness_score"] = ""
    review["completeness_score"] = ""
    review["citation_support_score"] = ""
    review["reviewer_notes"] = ""

    review.to_csv(
        EVALUATION_DIR / "controlled_ablation_review.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== CONTROLLED ABLATION ==========\n")

    print(
        summary_df.round(4).to_string(index=False)
    )

    print("\nOriginal answers reproduced:", original_matches)
    print("Evaluation queries:", len(results))
    print("Generated answers:", len(df))

    print("\nAll controlled ablation assertions passed.")
    print("Evaluation files saved successfully.")


if __name__ == "__main__":
    main()