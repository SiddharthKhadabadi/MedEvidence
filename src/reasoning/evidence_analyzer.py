import re

from itertools import combinations
from collections import Counter
from time import perf_counter

from .contradiction_detector import ContradictionDetector


class EvidenceAnalyzer:

    def __init__(self, detector=None):

        self.detector = (
            detector
            if detector is not None
            else ContradictionDetector()
        )

        self.extractor = self.detector.extractor

    def split_sentences(self, text):

        sentences = re.split(
            r"(?<=[.!?])\s+(?=[A-Z])",
            text
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def extract_claims(
        self,
        investigation,
        max_claims_per_evidence=3
    ):

        claims = []

        seen = set()

        for evidence in investigation["evidence"]:

            sentences = self.split_sentences(
                evidence["text"]
            )

            accepted = 0

            for sentence in sentences:

                if not 6 <= len(sentence.split()) <= 100:
                    continue

                claim = self.extractor.extract(
                    sentence
                )

                # Require identifiable drugs and outcomes.
                if not claim["drugs"]:
                    continue

                if not claim["outcomes"]:
                    continue

                # Require a directional statement.
                if claim["direction"] in {
                    "unknown",
                    "mixed"
                }:
                    continue

                # Exclude obvious planned research statements.
                if re.search(
                    r"\b(will assess|will evaluate|"
                    r"aims to|objective was to|"
                    r"planned to)\b",
                    sentence,
                    flags=re.IGNORECASE
                ):
                    continue

                key = (
                    evidence["document_id"],
                    sentence.lower()
                )

                if key in seen:
                    continue

                seen.add(key)

                claims.append({
                    **claim,

                    "claim_id":
                        f"C{len(claims) + 1}",

                    "evidence_id":
                        evidence["evidence_id"],

                    "chunk_id":
                        evidence["chunk_id"],

                    "document_id":
                        evidence["document_id"],

                    "title":
                        evidence.get("title"),

                    "year":
                        evidence.get("year"),

                    "section":
                        evidence.get("section_heading"),

                    "source_url":
                        evidence.get("source_url"),

                    "supporting_steps":
                        evidence["supporting_steps"],

                    "status":
                        "candidate_claim"
                })

                accepted += 1

                if accepted >= max_claims_per_evidence:
                    break

        return claims

    def should_compare(self, claim_a, claim_b):

        # Only compare claims from different documents.
        if (
            claim_a["document_id"]
            == claim_b["document_id"]
        ):
            return False

        shared_drugs = (
            set(claim_a["drugs"])
            & set(claim_b["drugs"])
        )

        shared_outcomes = (
            set(claim_a["outcomes"])
            & set(claim_b["outcomes"])
        )

        return bool(
            shared_drugs and shared_outcomes
        )

    def analyze(
        self,
        investigation,
        max_pairs=30
    ):

        start = perf_counter()

        claims = self.extract_claims(
            investigation
        )

        eligible_pairs = [
            (claim_a, claim_b)
            for claim_a, claim_b
            in combinations(claims, 2)
            if self.should_compare(
                claim_a,
                claim_b
            )
        ]

        comparisons = []

        for claim_a, claim_b in eligible_pairs[:max_pairs]:

            result = self.detector.compare(
                claim_a["statement"],
                claim_b["statement"]
            )

            comparisons.append({
                **result,

                "comparison_id":
                    f"P{len(comparisons) + 1}",

                "claim_a_id":
                    claim_a["claim_id"],

                "claim_b_id":
                    claim_b["claim_id"],

                "evidence_a_id":
                    claim_a["evidence_id"],

                "evidence_b_id":
                    claim_b["evidence_id"],

                "document_a":
                    claim_a["document_id"],

                "document_b":
                    claim_b["document_id"],

                "source_a":
                    claim_a["source_url"],

                "source_b":
                    claim_b["source_url"]
            })

        labels = [
            "consistent",
            "contextual_difference",
            "potential_contradiction",
            "insufficient_information"
        ]

        grouped = {
            label: [
                comparison
                for comparison in comparisons
                if comparison["label"] == label
            ]
            for label in labels
        }

        counts = Counter(
            comparison["label"]
            for comparison in comparisons
        )

        return {
            "query": investigation["query"],

            "claims": claims,

            "comparisons": comparisons,

            "consistent":
                grouped["consistent"],

            "contextual_differences":
                grouped["contextual_difference"],

            "potential_contradictions":
                grouped["potential_contradiction"],

            "insufficient_information":
                grouped["insufficient_information"],

            "summary": {
                "claim_count": len(claims),

                "eligible_pairs":
                    len(eligible_pairs),

                "compared_pairs":
                    len(comparisons),

                "skipped_pairs":
                    len(eligible_pairs) - len(comparisons),

                "label_counts": {
                    label: counts.get(label, 0)
                    for label in labels
                },

                "latency_ms":
                    (perf_counter() - start) * 1000
            }
        }