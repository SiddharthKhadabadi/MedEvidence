
import torch

from transformers import pipeline


MODEL_NAME = "d4data/biomedical-ner-all"


class TransformerEntityExtractor:

    def __init__(self):

        self.device = (
            0 if torch.cuda.is_available()
            else -1
        )

        self.ner_pipeline = pipeline(
            task="token-classification",
            model=MODEL_NAME,
            tokenizer=MODEL_NAME,
            aggregation_strategy="average",
            device=self.device
        )

    def extract(self, text):

        return self.extract_batch([text])[0]

    def extract_batch(self, texts, batch_size=8):

        predictions = self.ner_pipeline(
            texts,
            batch_size=batch_size
        )

        results = []

        for text, entities in zip(
            texts, predictions
        ):

            extracted = []

            for entity in entities:

                start = int(entity["start"])
                end = int(entity["end"])

                extracted.append({
                    "text": text[start:end],
                    "label": entity["entity_group"],
                    "start": start,
                    "end": end,
                    "confidence": round(
                        float(entity["score"]), 6
                    ),
                    "method": "transformer"
                })

            results.append(extracted)

        return results
