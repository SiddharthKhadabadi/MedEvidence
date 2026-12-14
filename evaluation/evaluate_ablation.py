import json
from pathlib import Path
from collections import Counter

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = ROOT / "evaluation"

with (
    EVALUATION_DIR / "detailed_answer_results.json"
).open(encoding="utf-8") as file:

    results = json.load(file)


STAGES = {
    "selected_evidence": (
        "investigation", "evidence"
    ),
    "extracted_claims": (
        "analysis", "claims"
    ),
    "quality_filtered": (
        "quality", "accepted"
    ),
    "additional_evidence": (
        "verification", "additional_evidence"
    ),
    "verified_findings": (
        "verification", "findings"
    ),
    "final_answer": (
        "answer", "findings"
    )
}


records = []
verification_statuses = Counter()
rejection_reasons = Counter()


for item in results:

    truth = item["ground_truth"]
    pipeline = item["pipeline_result"]

    relevant_documents = set(
        truth["relevant_document_ids"]
    )

    relevant_chunks = set(
        truth["relevant_chunk_ids"]
    )

    for stage, (component, key) in STAGES.items():

        findings = pipeline[component][key]

        documents = {
            finding["document_id"]
            for finding in findings
        }

        chunks = {
            finding["chunk_id"]
            for finding in findings
        }

        matched_documents = (
            documents & relevant_documents
        )

        matched_chunks = (
            chunks & relevant_chunks
        )

        record = {
            "query_id": truth["query_id"],
            "category": truth["category"],
            "answerable": truth["answerable"],
            "stage": stage,
            "item_count": len(findings),
            "document_count": len(documents),
            "abstained": int(not findings),
            "answerability_correct": int(
                bool(findings) == truth["answerable"]
            ),
            "document_ids": json.dumps(
                sorted(documents)
            ),
            "chunk_ids": json.dumps(
                sorted(chunks)
            )
        }

        if truth["answerable"]:

            record.update({
                "document_hit": int(
                    bool(matched_documents)
                ),
                "document_recall": (
                    len(matched_documents)
                    / len(relevant_documents)
                ),
                "passage_hit": int(
                    bool(matched_chunks)
                ),
                "passage_recall": (
                    len(matched_chunks)
                    / len(relevant_chunks)
                ),
                "complete_document_coverage": int(
                    relevant_documents.issubset(
                        documents
                    )
                )
            })

        records.append(record)

    for finding in pipeline["verification"]["findings"]:

        verification_statuses[
            finding["verification_status"]
        ] += 1

    for claim in pipeline["quality"]["rejected"]:

        rejection_reasons.update(
            claim["rejection_reasons"]
        )


df = pd.DataFrame(records)

assert len(results) == 50
assert len(df) == 300

df.to_csv(
    EVALUATION_DIR / "ablation_results.csv",
    index=False
)

answerable = df[df["answerable"] == True]

summary = (
    answerable
    .groupby("stage", sort=False)
    .agg(
        document_hit_rate=("document_hit", "mean"),
        document_recall=("document_recall", "mean"),
        passage_hit_rate=("passage_hit", "mean"),
        passage_recall=("passage_recall", "mean"),
        mean_item_count=("item_count", "mean")
    )
    .reset_index()
)

summary.to_csv(
    EVALUATION_DIR / "pipeline_stage_summary.csv",
    index=False
)


# Compare pre-verification and post-verification findings.

comparison = []

for stage in [
    "quality_filtered",
    "verified_findings"
]:

    subset = df[df["stage"] == stage]

    positive = subset[
        subset["answerable"] == True
    ]

    negative = subset[
        subset["answerable"] == False
    ]

    relationship = positive[
        positive["category"] == "relationship"
    ]

    comparison.append({
        "configuration": (
            "without_verification_proxy"
            if stage == "quality_filtered"
            else "with_verification"
        ),
        "total_findings": int(
            subset["item_count"].sum()
        ),
        "answerability_accuracy": (
            subset["answerability_correct"].mean()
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
        "passage_recall": (
            positive["passage_recall"].mean()
        ),
        "complete_multi_document_coverage": (
            relationship[
                "complete_document_coverage"
            ].mean()
        )
    })


comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    EVALUATION_DIR / "verification_ablation.csv",
    index=False
)


# Save claim filtering and verification statistics.

quality_report = {
    "total_candidate_claims": sum(
        len(item["pipeline_result"]["analysis"]["claims"])
        for item in results
    ),
    "total_accepted_claims": sum(
        len(item["pipeline_result"]["quality"]["accepted"])
        for item in results
    ),
    "total_rejected_claims": sum(
        len(item["pipeline_result"]["quality"]["rejected"])
        for item in results
    ),
    "rejection_reasons": dict(rejection_reasons),
    "verification_statuses": dict(
        verification_statuses
    )
}

with (
    EVALUATION_DIR / "verification_analysis.json"
).open("w", encoding="utf-8") as file:

    json.dump(quality_report, file, indent=2)


print("\n========== PIPELINE STAGE ANALYSIS ==========\n")

print(summary.round(4).to_string(index=False))

print("\n========== VERIFICATION ABLATION ==========\n")

print(comparison_df.round(4).to_string(index=False))

print("\n========== QUALITY FILTERING ==========\n")

print(json.dumps(quality_report, indent=2))

print("\nEvaluation queries:", len(results))
print("Stage observations:", len(df))

print("\nAll ablation analysis assertions passed.")
print("Evaluation files saved successfully.")