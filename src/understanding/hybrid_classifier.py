from .query_classifier import QueryClassifier

from .transformer_classifier import (
    TransformerQueryClassifier
)


class HybridQueryClassifier:

    def __init__(self, transformer=None):

        self.rule_classifier = QueryClassifier()

        self.transformer = (
            transformer
            if transformer is not None
            else TransformerQueryClassifier()
        )

        self.rule_priority_labels = {
            "exact",
            "temporal",
            "relationship"
        }

    def predict(self, query):

        if not query.strip():

            return {
                "label": "general",
                "method": "empty_query",
                "rule_prediction": "general",
                "transformer_prediction": None,
                "confidence": None
            }

        rule_prediction = (
            self.rule_classifier.classify(query)
        )

        # Preserve explicit rule-based predictions
        if rule_prediction in self.rule_priority_labels:

            return {
                "label": rule_prediction,
                "method": "rule_based",
                "rule_prediction": rule_prediction,
                "transformer_prediction": None,
                "confidence": None
            }

        # Use the transformer for less explicit queries
        transformer_result = (
            self.transformer.predict(query)
        )

        return {
            "label": transformer_result["label"],

            "method": "transformer",

            "rule_prediction": rule_prediction,

            "transformer_prediction":
                transformer_result["label"],

            "confidence":
                transformer_result["confidence"]
        }

    def classify(self, query):

        return self.predict(query)["label"]