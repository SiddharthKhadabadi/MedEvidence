from time import perf_counter

from src.reasoning.evidence_analyzer import EvidenceAnalyzer
from .claim_quality_filter import ClaimQualityFilter


class EvidenceVerifier:

    def __init__(
        self,
        bm25_retriever,
        analyzer=None
    ):

        self.bm25 = bm25_retriever

        self.analyzer = (
            analyzer
            if analyzer is not None
            else EvidenceAnalyzer()
        )

        self.detector = self.analyzer.detector

        self.quality_filter = ClaimQualityFilter()

    def normalise(self, text):

        return " ".join(
            text.lower().split()
        )

    def validate_source(
        self,
        claim,
        evidence_registry
    ):

        evidence = evidence_registry.get(
            claim["evidence_id"]
        )

        if evidence is None:
            return False

        if (
            evidence["document_id"]
            != claim["document_id"]
        ):
            return False

        if (
            evidence["chunk_id"]
            != claim["chunk_id"]
        ):
            return False

        statement = self.normalise(
            claim["statement"]
        )

        passage = self.normalise(
            evidence["text"]
        )

        return bool(
            statement
            and statement in passage
        )

    def retrieve_additional(
        self,
        step,
        investigation,
        top_k=15
    ):

        results = self.bm25.search(
            step["query"],
            top_k=top_k,
            max_per_document=3
        )

        existing_chunks = {
            evidence["chunk_id"]
            for evidence in investigation["evidence"]
        }

        evidence = []

        for result in results:

            if result["chunk_id"] in existing_chunks:
                continue

            evidence.append({
                **result,

                "evidence_id": (
                    f"V{step['step_id']}-"
                    f"{len(evidence) + 1}"
                ),

                "supporting_steps": [
                    step["step_id"]
                ]
            })

        temporary_investigation = {
            "query": investigation["query"],

            "plan": {
                "subqueries": [step]
            },

            "evidence": evidence
        }

        claims = self.analyzer.extract_claims(
            temporary_investigation
        )

        quality = self.quality_filter.filter(
            temporary_investigation,
            {"claims": claims}
        )

        accepted = quality["accepted"]

        for index, claim in enumerate(
            accepted,
            start=1
        ):

            claim["claim_id"] = (
                f"VC{step['step_id']}-{index}"
            )

        return {
            "evidence": evidence,

            "claims": accepted,

            "retrieved_count": len(results),

            "accepted_count": len(accepted)
        }

    def verify_claim(
        self,
        claim,
        evidence_registry,
        additional_claims,
        max_comparisons=5
    ):

        source_valid = self.validate_source(
            claim,
            evidence_registry
        )

        result = {
            **claim,

            "source_valid": source_valid,

            "additional_support": [],

            "potential_conflicts": [],

            "verification_comparisons": []
        }

        if not source_valid:

            result["verification_status"] = (
                "unsupported"
            )

            return result

        eligible = [
            candidate
            for candidate in additional_claims
            if (
                self.analyzer.should_compare(
                    claim,
                    candidate
                )
                and set(claim["matched_steps"])
                & set(candidate["matched_steps"])
            )
        ]

        for candidate in eligible[:max_comparisons]:

            comparison = self.detector.compare(
                candidate["statement"],
                claim["statement"]
            )

            record = {
                "candidate_claim": candidate,

                "label": comparison["label"],

                "reason": comparison["reason"],

                "nli_forward": comparison[
                    "nli_forward"
                ],

                "nli_reverse": comparison[
                    "nli_reverse"
                ]
            }

            result[
                "verification_comparisons"
            ].append(record)

            if comparison["label"] == "consistent":

                result["additional_support"].append(
                    candidate
                )

            elif comparison["label"] == (
                "potential_contradiction"
            ):

                result["potential_conflicts"].append(
                    candidate
                )

        if result["potential_conflicts"]:

            status = "potential_conflict"

        elif result["additional_support"]:

            status = "additional_support_found"

        else:

            status = "source_supported_only"

        result["verification_status"] = status

        return result

    def verify(
        self,
        investigation,
        quality
    ):

        start = perf_counter()

        registry = {
            evidence["evidence_id"]: evidence
            for evidence in investigation["evidence"]
        }

        additional_claims = []

        additional_evidence = []

        retrieval_operations = 0

        steps = investigation["plan"]["subqueries"]

        # Avoid relaxing temporal constraints during
        # independent retrieval.
        temporal_constraint = investigation[
            "plan"
        ].get("temporal_constraint", False)

        if not temporal_constraint:

            for step in steps:

                additional = self.retrieve_additional(
                    step,
                    investigation
                )

                retrieval_operations += 1

                additional_claims.extend(
                    additional["claims"]
                )

                additional_evidence.extend(
                    additional["evidence"]
                )

        registry.update({
            evidence["evidence_id"]: evidence
            for evidence in additional_evidence
        })

        verified = [
            self.verify_claim(
                claim,
                registry,
                additional_claims
            )
            for claim in quality["accepted"]
        ]

        covered_steps = {
            step_id
            for claim in verified
            if claim["source_valid"]
            for step_id in claim["matched_steps"]
        }

        recovered = []

        # Attempt recovery for unanswered steps.
        for step in steps:

            step_id = step["step_id"]

            if step_id in covered_steps:
                continue

            candidates = [
                claim
                for claim in additional_claims
                if step_id in claim["matched_steps"]
            ]

            for candidate in candidates[:2]:

                result = self.verify_claim(
                    candidate,
                    registry,
                    additional_claims
                )

                if result["source_valid"]:

                    result["recovered"] = True

                    recovered.append(result)

                    covered_steps.update(
                        result["matched_steps"]
                    )

        missing_steps = [
            step
            for step in steps
            if step["step_id"] not in covered_steps
        ]

        findings = verified + recovered

        return {
            "query": investigation["query"],

            "findings": findings,

            "recovered_claims": recovered,

            "additional_evidence":
                additional_evidence,

            "missing_steps": missing_steps,

            "summary": {
                "original_claims":
                    len(quality["accepted"]),

                "verified_claims":
                    len(verified),

                "recovered_claims":
                    len(recovered),

                "additional_retrieval_operations":
                    retrieval_operations,

                "additional_candidate_claims":
                    len(additional_claims),

                "covered_steps":
                    len(covered_steps),

                "total_steps":
                    len(steps),

                "missing_steps":
                    len(missing_steps),

                "latency_ms":
                    (perf_counter() - start) * 1000
            }
        }