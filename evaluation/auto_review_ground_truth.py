
import csv
import hashlib
import json
import re
import unicodedata

from pathlib import Path
from collections import Counter
from decimal import Decimal
from datetime import datetime, timezone

from src.reasoning.nli_classifier import NLIClassifier


ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "evaluation"

GROUND_TRUTH = EVALUATION / "ground_truth.jsonl"

CORPUS = (
    ROOT / "data/processed/enriched_chunks.jsonl"
)

OUTPUT_JSONL = (
    EVALUATION / "ground_truth_auto_review.jsonl"
)

OUTPUT_CSV = (
    EVALUATION / "ground_truth_auto_review.csv"
)

OUTPUT_SUMMARY = (
    EVALUATION / "ground_truth_auto_review_summary.json"
)

OUTPUT_FLAGGED = (
    EVALUATION / "ground_truth_flagged.jsonl"
)

ENTAILMENT_THRESHOLD = 0.80
CONTRADICTION_THRESHOLD = 0.80


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


def normalise(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("−", "-")
    text = text.replace("–", "-")
    text = text.replace("‐", "-")

    return " ".join(text.lower().split())


def extract_numbers(text):
    text = normalise(text)

    matches = re.findall(
        r"(?<!\w)[+-]?\d+(?:\.\d+)?",
        text
    )

    return {
        str(Decimal(value).normalize())
        for value in matches
    }


def extract_percentages(text):
    text = normalise(text)

    matches = re.findall(
        r"([+-]?\d+(?:\.\d+)?)\s*%",
        text
    )

    return {
        str(Decimal(value).normalize())
        for value in matches
    }


def validate_evidence(record, lookup):
    errors = []

    for chunk_id in record["relevant_chunk_ids"]:
        if chunk_id not in lookup:
            errors.append(
                f"Missing chunk: {chunk_id}"
            )

    for evidence in record["supporting_evidence"]:
        chunk = lookup.get(evidence["chunk_id"])

        if chunk is None:
            errors.append("Evidence chunk missing")
            continue

        if chunk["text"] != evidence["text"]:
            errors.append("Evidence text mismatch")

        if (
            chunk["document_id"]
            != evidence["document_id"]
        ):
            errors.append("Document ID mismatch")

    return errors


def check_unanswerable(record, chunks):
    query = normalise(record["query"])

    # Restrict automatic passes to explicit
    # publication-year constraints.
    pattern = (
        r"\b(?:published|publication)"
        r"\s+(after|in|since)\s+(\d{4})\b"
    )

    match = re.search(pattern, query)

    if not match:
        return (
            "review_required",
            "Unsupported temporal query pattern."
        )

    operator = match.group(1)
    target_year = int(match.group(2))

    years = set()
    unknown_years = False

    for chunk in chunks:
        try:
            year = int(chunk["year"])

            if not 1000 <= year <= 9999:
                raise ValueError

            years.add(year)

        except (KeyError, TypeError, ValueError):
            unknown_years = True

    if not years or unknown_years:
        return (
            "review_required",
            "Corpus year metadata is incomplete."
        )

    if operator == "after":
        eligible = [
            year for year in years
            if year > target_year
        ]

    elif operator == "since":
        eligible = [
            year for year in years
            if year >= target_year
        ]

    else:
        eligible = [
            year for year in years
            if year == target_year
        ]

    if not eligible:
        return (
            "temporal_constraint_supported",
            f"No eligible corpus year. "
            f"Latest recorded year: {max(years)}."
        )

    return (
        "review_required",
        "Eligible corpus years exist."
    )


def assess_reference(record, lookup, chunks, nli):

    result = {
        "query_id": record["query_id"],
        "category": record["category"],
        "query": record["query"],
        "reference_answer": record["reference_answer"],
        "answerable": record["answerable"],
        "evidence_integrity": False,
        "numeric_consistency": None,
        "percentage_consistency": None,
        "literal_answer_match": None,
        "nli_entailment": None,
        "nli_contradiction": None,
        "auto_review_status": None,
        "review_notes": [],
        "assessment_method": "automated",
    }

    errors = validate_evidence(record, lookup)

    result["evidence_integrity"] = not errors

    if errors:
        result["auto_review_status"] = (
            "integrity_failure"
        )
        result["review_notes"].extend(errors)
        return result

    if not record["answerable"]:

        status, note = check_unanswerable(
            record,
            chunks
        )

        result["auto_review_status"] = status
        result["review_notes"].append(note)

        return result

    answer = record["reference_answer"]

    passages = [
        item["text"]
        for item in record["supporting_evidence"]
    ]

    if not passages:
        result["auto_review_status"] = (
            "review_required"
        )

        result["review_notes"].append(
            "No supporting passages."
        )

        return result

    evidence_text = " ".join(passages)

    answer_numbers = extract_numbers(answer)
    evidence_numbers = extract_numbers(evidence_text)

    if answer_numbers:
        result["numeric_consistency"] = (
            answer_numbers.issubset(evidence_numbers)
        )

    answer_percentages = extract_percentages(answer)

    evidence_percentages = extract_percentages(
        evidence_text
    )

    if answer_percentages:
        result["percentage_consistency"] = (
            answer_percentages.issubset(
                evidence_percentages
            )
        )

    result["literal_answer_match"] = (
        normalise(answer).rstrip(".")
        in normalise(evidence_text)
    )

    if (
        result["numeric_consistency"] is False
        or result["percentage_consistency"] is False
    ):
        result["auto_review_status"] = (
            "review_required"
        )

        result["review_notes"].append(
            "Numerical mismatch or derived value."
        )

        return result

    # Short answers are not suitable standalone
    # NLI hypotheses.
    if len(answer.split()) < 6:

        result["auto_review_status"] = (
            "short_answer_consistency_only"
        )

        result["review_notes"].append(
            "Contextual correctness not established "
            "by numerical or literal matching."
        )

        return result

    # A relationship question may require facts
    # from multiple documents.
    if len(record["relevant_document_ids"]) > 1:

        result["auto_review_status"] = (
            "review_required"
        )

        result["review_notes"].append(
            "Multi-document support requires "
            "claim-level assessment."
        )

        return result

    pairs = []

    for passage in passages:

        token_ids = nli.tokenizer(
            passage,
            answer,
            add_special_tokens=True,
            truncation=False
        )["input_ids"]

        if len(token_ids) <= 256:
            pairs.append((passage, answer))

    if not pairs:
        result["auto_review_status"] = (
            "review_required"
        )

        result["review_notes"].append(
            "Evidence-answer pair exceeds "
            "the NLI token limit."
        )

        return result

    predictions = nli.predict_batch(pairs)

    entailment = max(
        item["probabilities"]["entailment"]
        for item in predictions
    )

    contradiction = max(
        item["probabilities"]["contradiction"]
        for item in predictions
    )

    result["nli_entailment"] = round(
        entailment, 6
    )

    result["nli_contradiction"] = round(
        contradiction, 6
    )

    if contradiction >= CONTRADICTION_THRESHOLD:

        result["auto_review_status"] = (
            "potential_contradiction"
        )

    elif entailment >= ENTAILMENT_THRESHOLD:

        result["auto_review_status"] = (
            "automated_support"
        )

    else:

        result["auto_review_status"] = (
            "review_required"
        )

    result["review_notes"].append(
        "NLI assessment is a heuristic, not "
        "independent factual verification."
    )

    return result


def main():

    records = load_jsonl(GROUND_TRUTH)
    chunks = load_jsonl(CORPUS)

    lookup = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    assert len(records) == 50
    assert len(lookup) == len(chunks)

    print("Loading NLI model...")

    nli = NLIClassifier()

    print("Model:", nli.MODEL_NAME)
    print("Device:", nli.device)
    print("Evaluation questions:", len(records))
    print("Corpus passages:", len(chunks))

    results = []

    for index, record in enumerate(records, 1):

        result = assess_reference(
            record,
            lookup,
            chunks,
            nli
        )

        results.append(result)

        print(
            f"[{index:02d}/{len(records)}] "
            f"{result['query_id']} | "
            f"{result['auto_review_status']}"
        )

    save_jsonl(OUTPUT_JSONL, results)

    with OUTPUT_CSV.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    statuses = Counter(
        result["auto_review_status"]
        for result in results
    )

    flagged_ids = {
        result["query_id"]
        for result in results
        if result["auto_review_status"] not in {
            "automated_support",
            "temporal_constraint_supported"
        }
    }

    flagged = [
        record for record in records
        if record["query_id"] in flagged_ids
    ]

    save_jsonl(OUTPUT_FLAGGED, flagged)

    summary = {
        "assessment_method": "automated",
        "evaluation_questions": len(records),
        "corpus_passages": len(chunks),
        "nli_model": nli.MODEL_NAME,
        "entailment_threshold": ENTAILMENT_THRESHOLD,
        "contradiction_threshold":
            CONTRADICTION_THRESHOLD,
        "status_counts": dict(statuses),
        "flagged_questions": len(flagged),
        "human_verification_performed": False,
        "ground_truth_sha256": hashlib.sha256(
            GROUND_TRUTH.read_bytes()
        ).hexdigest(),
        "corpus_sha256": hashlib.sha256(
            CORPUS.read_bytes()
        ).hexdigest(),
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    OUTPUT_SUMMARY.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n========== AUTOMATED REVIEW ==========")

    for status, count in statuses.items():
        print(f"{status}: {count}")

    print("Flagged questions:", len(flagged))
    print("Human verification performed: False")

    print("\nGenerated files:")

    for path in [
        OUTPUT_JSONL,
        OUTPUT_CSV,
        OUTPUT_SUMMARY,
        OUTPUT_FLAGGED
    ]:
        print(path.name)


if __name__ == "__main__":
    main()
