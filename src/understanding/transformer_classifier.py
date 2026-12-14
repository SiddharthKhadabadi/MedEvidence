from pathlib import Path

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models" / "intent_classifier"


class TransformerQueryClassifier:

    def __init__(self, model_path=MODEL_DIR, device=None):

        self.device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                str(model_path),
                local_files_only=True
            )
        )

        self.model.to(self.device)

        self.model.eval()

    def predict(self, query):

        if not query.strip():

            return {
                "label": "general",
                "confidence": None,
                "probabilities": {}
            }

        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            truncation=True,
            max_length=128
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
            )[0]

        predicted_id = probabilities.argmax().item()

        predicted_label = self.model.config.id2label[
            predicted_id
        ]

        return {
            "label": predicted_label,

            "confidence": float(
                probabilities[predicted_id].item()
            ),

            "probabilities": {
                self.model.config.id2label[index]:
                float(probability.item())

                for index, probability
                in enumerate(probabilities)
            }
        }

    def classify(self, query):

        return self.predict(query)["label"]