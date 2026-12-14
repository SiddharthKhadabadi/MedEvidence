from .claim_extractor import ClaimExtractor

from .nli_classifier import NLIClassifier


class ContradictionDetector:

    def __init__(
        self,
        nli_classifier=None,
        confidence_threshold=0.70
    ):

        self.extractor = ClaimExtractor()

        self.nli = (
            nli_classifier
            if nli_classifier is not None
            else NLIClassifier()
        )

        self.confidence_threshold = (
            confidence_threshold
        )

    def compare_context(self, claim_a, claim_b):

        differences = []

        # Compare explicitly identified entities.
        for field in [
            "drugs",
            "outcomes",
            "species"
        ]:

            values_a = set(claim_a[field])

            values_b = set(claim_b[field])

            if (
                values_a
                and values_b
                and values_a.isdisjoint(values_b)
            ):

                differences.append({
                    "field": field,
                    "claim_a": sorted(values_a),
                    "claim_b": sorted(values_b)
                })

        # Older adults and adults can overlap.
        populations_a = set(
            claim_a["populations"]
        )

        populations_b = set(
            claim_b["populations"]
        )

        adult_groups = {
            "adults",
            "older_adults"
        }

        age_difference = (
            (
                "children" in populations_a
                and populations_b & adult_groups
                and "children" not in populations_b
            )
            or
            (
                "children" in populations_b
                and populations_a & adult_groups
                and "children" not in populations_a
            )
        )

        if age_difference:

            differences.append({
                "field": "populations",
                "claim_a": sorted(populations_a),
                "claim_b": sorted(populations_b)
            })

        durations_a = claim_a["durations_days"]

        durations_b = claim_b["durations_days"]

        # Compare only unambiguous single durations.
        if len(durations_a) == len(durations_b) == 1:

            duration_a = durations_a[0]

            duration_b = durations_b[0]

            if duration_a != duration_b:

                differences.append({
                    "field": "duration",
                    "claim_a": duration_a,
                    "claim_b": duration_b
                })

        treatment_a = claim_a["treatment"]

        treatment_b = claim_b["treatment"]

        if (
            treatment_a != "unknown"
            and treatment_b != "unknown"
            and treatment_a != treatment_b
        ):

            differences.append({
                "field": "treatment",
                "claim_a": treatment_a,
                "claim_b": treatment_b
            })

        return differences

    def compare(self, statement_a, statement_b):

        claim_a = self.extractor.extract(
            statement_a
        )

        claim_b = self.extractor.extract(
            statement_b
        )

        differences = self.compare_context(
            claim_a,
            claim_b
        )

        # Evaluate both directions because
        # entailment is directional.
        forward, reverse = self.nli.predict_batch([
            (statement_a, statement_b),
            (statement_b, statement_a)
        ])

        result = {
            "claim_a": claim_a,

            "claim_b": claim_b,

            "context_differences": differences,

            "nli_forward": forward,

            "nli_reverse": reverse
        }

        if differences:

            result["label"] = "contextual_difference"

            result["reason"] = (
                "The statements differ in one or "
                "more explicitly identified "
                "research conditions."
            )

            return result

        contradiction_score = min(
            forward["probabilities"]["contradiction"],
            reverse["probabilities"]["contradiction"]
        )

        entailment_score = min(
            forward["probabilities"]["entailment"],
            reverse["probabilities"]["entailment"]
        )

        if (
            claim_a["uncertain"]
            or claim_b["uncertain"]
        ):

            label = "insufficient_information"

            reason = (
                "At least one statement contains "
                "explicit uncertainty."
            )

        elif (
            contradiction_score
            >= self.confidence_threshold
        ):

            label = "potential_contradiction"

            reason = (
                "Both NLI directions indicate "
                "contradiction. No explicit context "
                "difference was detected, but full "
                "comparability remains unverified."
            )

        elif (
            entailment_score
            >= self.confidence_threshold
        ):

            label = "consistent"

            reason = (
                "Both statements mutually entail "
                "each other according to the model."
            )

        else:

            label = "insufficient_information"

            reason = (
                "The available statements do not "
                "establish a sufficiently clear "
                "logical relationship."
            )

        result["label"] = label

        result["reason"] = reason

        result["contradiction_score"] = (
            contradiction_score
        )

        result["entailment_score"] = (
            entailment_score
        )

        return result