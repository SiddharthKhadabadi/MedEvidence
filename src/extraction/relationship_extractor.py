
import re

from .entity_extractor import MedicalEntityExtractor


class RelationshipExtractor:

    def __init__(self):

        self.entity_extractor = MedicalEntityExtractor()

        self.effect_patterns = [
            (
                "NO_SIGNIFICANT_EFFECT",
                r"\b(?:did not|does not|failed to)\s+"
                r"(?:significantly\s+)?"
                r"(?:reduce|increase|improve|decrease)\b"
            ),
            (
                "REDUCES",
                r"\b(?:reduce[sd]?|reducing|"
                r"decrease[sd]?|decreasing|"
                r"lower(?:ed|s|ing)?)\b"
            ),
            (
                "INCREASES",
                r"\b(?:increase[sd]?|increasing|"
                r"raise[sd]?|raising)\b"
            ),
            (
                "IMPROVES",
                r"\b(?:improve[sd]?|improving)\b"
            )
        ]

        self.mention_relations = {
            "ADVERSE_EVENT": "ADVERSE_EVENT_MENTION",
            "DOSAGE": "DOSAGE_MENTION",
            "DURATION": "DURATION_MENTION",
            "DISEASE": "DISEASE_MENTION"
        }

    def split_sentences(self, text):

        return re.split(
            r"(?<=[.!?])\s+(?=[A-Z])",
            text
        )

    def extract(self, text):

        relationships = []

        for sentence in self.split_sentences(text):

            entities = self.entity_extractor.extract(
                sentence
            )

            drugs = [
                entity for entity in entities
                if entity["label"] == "DRUG"
            ]

            # Avoid assigning effects to the wrong drug
            # in sentences mentioning multiple drugs.
            if len(drugs) != 1:
                continue

            drug = drugs[0]

            for entity in entities:

                if entity["label"] == "DRUG":
                    continue

                relation = None

                if entity["label"] == "OUTCOME":

                    # Only inspect text between the
                    # drug and the outcome.
                    if drug["end"] > entity["start"]:
                        continue

                    context = sentence[
                        drug["end"]:entity["start"]
                    ]

                    for label, pattern in self.effect_patterns:

                        if re.search(
                            pattern,
                            context,
                            re.IGNORECASE
                        ):
                            relation = label
                            break

                    # Conservative fallback for
                    # uncertain or negated effects.
                    if relation not in (
                        None,
                        "NO_SIGNIFICANT_EFFECT"
                    ):

                        if re.search(
                            r"\b(?:not|no|never|"
                            r"may|might|could|"
                            r"without|whether)\b",
                            context,
                            re.IGNORECASE
                        ):
                            relation = None

                else:

                    relation = self.mention_relations.get(
                        entity["label"]
                    )

                if relation is None:
                    continue

                relationships.append({
                    "subject": drug["text"].lower(),
                    "subject_type": "DRUG",
                    "relation": relation,
                    "object": entity["text"],
                    "object_type": entity["label"],
                    "evidence": sentence.strip(),
                    "method": "rule_based",
                    "verification_status": "unverified"
                })

        return relationships
