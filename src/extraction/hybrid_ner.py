
from .entity_extractor import MedicalEntityExtractor
from .transformer_ner import TransformerEntityExtractor


LABEL_MAPPING = {
    "Medication": "DRUG",
    "Disease_disorder": "DISEASE",
    "Dosage": "DOSAGE",
    "Sign_symptom": "SYMPTOM",
    "Diagnostic_procedure": "DIAGNOSTIC_PROCEDURE"
}


class HybridEntityExtractor:

    def __init__(self, confidence_threshold=0.55):

        self.rule_extractor = MedicalEntityExtractor()

        self.transformer_extractor = (
            TransformerEntityExtractor()
        )

        self.confidence_threshold = confidence_threshold

    @staticmethod
    def overlaps(first, second):

        return (
            first["start"] < second["end"]
            and second["start"] < first["end"]
        )

    def merge(self, rule_entities, transformer_entities):

        merged = list(rule_entities)

        transformer_entities = sorted(
            transformer_entities,
            key=lambda entity: entity["confidence"],
            reverse=True
        )

        for entity in transformer_entities:

            if entity["confidence"] < self.confidence_threshold:
                continue

            mapped_label = LABEL_MAPPING.get(
                entity["label"]
            )

            if mapped_label is None:
                continue

            if any(
                self.overlaps(entity, existing)
                for existing in merged
            ):
                continue

            merged.append({
                **entity,
                "original_label": entity["label"],
                "label": mapped_label
            })

        return sorted(
            merged,
            key=lambda entity: entity["start"]
        )

    def extract(self, text):

        return self.extract_batch([text])[0]

    def extract_batch(self, texts, batch_size=8):

        transformer_results = (
            self.transformer_extractor.extract_batch(
                texts,
                batch_size=batch_size
            )
        )

        results = []

        for text, transformer_entities in zip(
            texts, transformer_results
        ):

            rule_entities = self.rule_extractor.extract(
                text
            )

            merged = self.merge(
                rule_entities,
                transformer_entities
            )

            results.append(merged)

        return results
