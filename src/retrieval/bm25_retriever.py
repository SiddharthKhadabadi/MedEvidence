
import math
import numpy as np

from collections import Counter, defaultdict

from src.preprocessing.text_cleaner import (
    lexical_tokenize
)


class BM25Retriever:

    def __init__(
        self,
        chunks,
        k1=1.5,
        b=0.75,
        positive_idf=True
    ):

        if not chunks:
            raise ValueError("Corpus is empty.")

        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters.")

        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.positive_idf = positive_idf

        self.corpus_size = len(chunks)

        self.document_lengths = np.zeros(
            self.corpus_size
        )

        self.document_frequency = Counter()

        self.inverted_index = defaultdict(list)

        # Build term frequencies and inverted index.
        for index, chunk in enumerate(chunks):

            tokens = lexical_tokenize(
                chunk["text"]
            )

            frequencies = Counter(tokens)

            self.document_lengths[index] = len(tokens)

            for term, frequency in frequencies.items():

                self.document_frequency[term] += 1

                self.inverted_index[term].append(
                    (index, frequency)
                )

        self.average_document_length = float(
            np.mean(self.document_lengths)
        )

        if self.average_document_length == 0:
            raise ValueError("Corpus contains no tokens.")

        self.idf = {}

        for term, frequency in (
            self.document_frequency.items()
        ):

            ratio = (
                self.corpus_size - frequency + 0.5
            ) / (frequency + 0.5)

            if self.positive_idf:

                self.idf[term] = math.log1p(ratio)

            else:

                self.idf[term] = math.log(ratio)

        # Precompute length normalisation.
        self.length_normalisation = self.k1 * (
            1 - self.b
            + self.b
            * self.document_lengths
            / self.average_document_length
        )

    def score(self, query):

        query_tokens = set(
            lexical_tokenize(query)
        )

        scores = np.zeros(self.corpus_size)

        matched = np.zeros(
            self.corpus_size,
            dtype=bool
        )

        for term in query_tokens:

            if term not in self.inverted_index:
                continue

            idf = self.idf[term]

            for index, frequency in (
                self.inverted_index[term]
            ):

                numerator = frequency * (
                    self.k1 + 1
                )

                denominator = (
                    frequency
                    + self.length_normalisation[index]
                )

                scores[index] += (
                    idf * numerator / denominator
                )

                matched[index] = True

        return scores, matched

    def search(
        self,
        query,
        top_k=5,
        max_per_document=None
    ):

        if not query.strip() or top_k <= 0:
            return []

        scores, matched = self.score(query)

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        results = []

        document_counts = {}

        for index in ranked_indices:

            if not matched[index]:
                continue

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
                "score": float(scores[index]),
                "retrieval_method": "bm25",
                "rank": len(results) + 1
            })

            document_counts[document_id] = (
                count + 1
            )

            if len(results) >= top_k:
                break

        return results
