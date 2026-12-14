
import numpy as np

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.metrics.pairwise import (
    cosine_similarity
)

from src.preprocessing.text_cleaner import (
    lexical_tokenize
)


class TFIDFRetriever:

    def __init__(self, chunks):

        self.chunks = chunks

        self.vectorizer = TfidfVectorizer(
            tokenizer=lexical_tokenize,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm="l2"
        )

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        self.document_vectors = (
            self.vectorizer.fit_transform(texts)
        )

    def search(
        self,
        query,
        top_k=5,
        max_per_document=None
    ):

        if not query.strip() or top_k <= 0:
            return []

        query_vector = (
            self.vectorizer.transform([query])
        )

        scores = cosine_similarity(
            query_vector,
            self.document_vectors
        ).ravel()

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        results = []

        document_counts = {}

        for index in ranked_indices:

            score = float(scores[index])

            if score <= 0:
                break

            chunk = self.chunks[index]

            document_id = chunk["document_id"]

            count = document_counts.get(
                document_id, 0
            )

            if (
                max_per_document is not None
                and count >= max_per_document
            ):
                continue

            results.append({
                **chunk,
                "score": score,
                "retrieval_method": "tfidf",
                "rank": len(results) + 1
            })

            document_counts[document_id] = (
                count + 1
            )

            if len(results) >= top_k:
                break

        return results
