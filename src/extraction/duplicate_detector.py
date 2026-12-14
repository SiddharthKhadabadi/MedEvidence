
from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.metrics.pairwise import (
    cosine_similarity
)

from src.preprocessing.text_cleaner import (
    lexical_tokenize
)


class DuplicateDetector:

    def __init__(self, threshold=0.85):

        self.threshold = threshold

        self.vectorizer = TfidfVectorizer(
            tokenizer=lexical_tokenize,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            sublinear_tf=True
        )

    def detect(self, documents):

        if len(documents) < 2:
            return [], []

        texts = [
            document["text"]
            for document in documents
        ]

        vectors = self.vectorizer.fit_transform(
            texts
        )

        similarities = cosine_similarity(
            vectors
        )

        duplicate_pairs = []
        all_pairs = []

        for i in range(len(documents)):

            for j in range(
                i + 1, len(documents)
            ):

                score = float(
                    similarities[i, j]
                )

                pair = {
                    "document_a": documents[i][
                        "document_id"
                    ],

                    "document_b": documents[j][
                        "document_id"
                    ],

                    "title_a": documents[i]["title"],
                    "title_b": documents[j]["title"],

                    "similarity": round(score, 6)
                }

                all_pairs.append(pair)

                if score >= self.threshold:

                    duplicate_pairs.append(pair)

        all_pairs.sort(
            key=lambda pair: pair["similarity"],
            reverse=True
        )

        duplicate_pairs.sort(
            key=lambda pair: pair["similarity"],
            reverse=True
        )

        return duplicate_pairs, all_pairs
