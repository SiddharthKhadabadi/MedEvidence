import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class NLIClassifier:

    MODEL_NAME = "cross-encoder/nli-MiniLM2-L6-H768"

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.MODEL_NAME
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(self.MODEL_NAME)
        )

        self.model.to(self.device)

        self.model.eval()

        self.labels = {
            int(index): label.lower()
            for index, label
            in self.model.config.id2label.items()
        }

        # This model uses the following label order.
        if set(self.labels.values()) != {
            "contradiction",
            "entailment",
            "neutral"
        }:

            self.labels = {
                0: "contradiction",
                1: "entailment",
                2: "neutral"
            }

    def predict_batch(
        self,
        pairs,
        batch_size=8
    ):

        if not pairs:
            return []

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be positive."
            )

        results = []

        for start in range(
            0,
            len(pairs),
            batch_size
        ):

            batch = pairs[
                start:start + batch_size
            ]

            premises = [
                pair[0] for pair in batch
            ]

            hypotheses = [
                pair[1] for pair in batch
            ]

            inputs = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            with torch.inference_mode():

                outputs = self.model(**inputs)

                probabilities = torch.softmax(
                    outputs.logits,
                    dim=-1
                ).cpu().tolist()

            for pair, scores in zip(
                batch,
                probabilities
            ):

                predicted_index = max(
                    range(len(scores)),
                    key=lambda index: scores[index]
                )

                results.append({
                    "premise": pair[0],

                    "hypothesis": pair[1],

                    "label": self.labels[
                        predicted_index
                    ],

                    "confidence": scores[
                        predicted_index
                    ],

                    "probabilities": {
                        self.labels[index]: score
                        for index, score
                        in enumerate(scores)
                    }
                })

        return results

    def predict(
        self,
        premise,
        hypothesis
    ):

        return self.predict_batch([
            (premise, hypothesis)
        ])[0]