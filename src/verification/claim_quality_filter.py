import re

from src.reasoning.evidence_selector import EvidenceSelector


class ClaimQualityFilter:

    def __init__(self):

        self.selector = EvidenceSelector()

    def inspect(self, claim, investigation):

        statement = claim["statement"]

        text = statement.lower()

        reasons = []

        warnings = []

        # Reject potentially truncated sentences.
        if not statement.rstrip().endswith(
            (".", "!", "?")
        ):

            reasons.append("incomplete_sentence")

        if len(statement.split()) < 6:

            reasons.append("sentence_too_short")

        # Correct obvious insulin entity ambiguity.
        drug_text = re.sub(
            r"\binsulin\s+"
            r"(resistance|sensitivity|secretion|levels?)\b",
            "",
            text
        )

        drugs = [
            drug
            for drug in claim["drugs"]
            if self.selector.contains_term(
                drug_text,
                drug
            )
        ]

        if not drugs:

            reasons.append("no_unambiguous_drug")

        # Check relevance to individual research steps.
        matched_steps = []

        for step in investigation["plan"]["subqueries"]:

            if step["step_id"] not in claim[
                "supporting_steps"
            ]:
                continue

            drug = step["target_drug"]

            topic = step["target_topic"]

            drug_match = (
                drug is None
                or drug in drugs
            )

            topic_match = (
                topic in [None, "research"]
                or self.selector.contains_term(
                    text,
                    topic
                )
            )

            population_match = all(
                self.selector.contains_term(
                    text,
                    population
                )
                for population in step.get(
                    "populations",
                    []
                )
            )

            if (
                drug_match
                and topic_match
                and population_match
            ):

                matched_steps.append(
                    step["step_id"]
                )

        if not matched_steps:

            reasons.append(
                "irrelevant_to_target_research_step"
            )

        # Detect research objectives and methods.
        if re.search(
            r"\b(to evaluate|to investigate|"
            r"to assess|aimed to|aims to|"
            r"will assess|will evaluate|"
            r"were assessed|were measured|"
            r"was designed to)\b",
            text
        ):

            reasons.append(
                "possible_method_or_objective"
            )

        # Reject obvious bibliography content.
        if self.selector.is_reference_section(
            claim.get("section")
        ):

            reasons.append("reference_section")

        # Preserve stability as a separate direction.
        direction = claim["direction"]

        if re.search(
            r"\b(remained stable|"
            r"remained unchanged|"
            r"was unchanged|"
            r"stayed stable)\b",
            text
        ):

            direction = "stability"

        # Detect possible combination treatment.
        if (
            len(drugs) > 1
            or claim["treatment"] == "combination"
            or re.search(
                r"\b(combined|concurrent|"
                r"combination|add-on)\b",
                text
            )
        ):

            warnings.append(
                "possible_combination_therapy"
            )

        # Avoid generalising animal studies.
        if "animal" in claim["species"]:

            warnings.append("animal_study")

        # Preserve explicit uncertainty.
        if claim["uncertain"]:

            warnings.append("uncertain_claim")

        if re.search(
            r"\b(associated with|association|"
            r"correlated with)\b",
            text
        ):

            warnings.append(
                "association_not_proven_causation"
            )

        if re.search(
            r"\b(discontinuing|discontinuation|"
            r"withdrawal|stopping)\b",
            text
        ):

            warnings.append(
                "treatment_discontinuation_context"
            )

        if re.search(
            r"\b(other studies|previous studies|"
            r"emerging evidence|prior research)\b",
            text
        ):

            warnings.append(
                "possible_secondary_evidence"
            )

        return {
            **claim,

            "original_drugs": claim["drugs"],

            "drugs": drugs,

            "original_direction":
                claim["direction"],

            "direction": direction,

            "matched_steps": matched_steps,

            "quality_status": (
                "rejected"
                if reasons
                else "accepted"
            ),

            "rejection_reasons": reasons,

            "warnings": warnings
        }

    def filter(self, investigation, analysis):

        inspected = [
            self.inspect(claim, investigation)
            for claim in analysis["claims"]
        ]

        accepted = [
            claim
            for claim in inspected
            if claim["quality_status"] == "accepted"
        ]

        rejected = [
            claim
            for claim in inspected
            if claim["quality_status"] == "rejected"
        ]

        return {
            "accepted": accepted,

            "rejected": rejected,

            "summary": {
                "total_claims": len(inspected),

                "accepted_claims": len(accepted),

                "rejected_claims": len(rejected),

                "acceptance_rate": (
                    len(accepted) / len(inspected)
                    if inspected
                    else 0.0
                )
            }
        }