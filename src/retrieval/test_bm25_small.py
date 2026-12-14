
import math
import numpy as np

from .bm25_retriever import BM25Retriever


texts = [
    "AI detects algae",
    "AI predicts pollution",
    "IoT sensors for algae",
    "AI for image recognition",
    "Satellite data for lakes"
]


chunks = [
    {
        "chunk_id": f"C{index + 1}",
        "document_id": f"D{index + 1}",
        "text": text
    }
    for index, text in enumerate(texts)
]


retriever = BM25Retriever(chunks)

query = "AI algae detection"


print("\n========== CORPUS STATISTICS ==========")

print("Documents:", retriever.corpus_size)

print(
    "Average document length:",
    retriever.average_document_length
)

print("\nDocument frequencies:")

for term in ["ai", "algae", "detection"]:

    print(
        term,
        retriever.document_frequency.get(term, 0)
    )


print("\n========== POSITIVE IDF BM25 ==========")

results = retriever.search(query)

for result in results:

    print(
        result["rank"],
        result["document_id"],
        round(result["score"], 6),
        result["text"]
    )


assert retriever.corpus_size == 5

assert np.isclose(
    retriever.average_document_length,
    3.6
)

assert retriever.document_frequency["ai"] == 3

assert retriever.document_frequency["algae"] == 2

assert results[0]["document_id"] == "D1"


# Independently calculate the expected D1 score.
expected_idf_ai = math.log(1 + 2.5 / 3.5)

expected_idf_algae = math.log(1 + 3.5 / 2.5)

expected_score = (
    expected_idf_ai + expected_idf_algae
) * 2.5 / (
    1 + 1.5 * (0.25 + 0.75 * 3 / 3.6)
)

assert np.isclose(
    results[0]["score"],
    expected_score
)


assert retriever.search("") == []

assert retriever.search("nonexistentword") == []


print("\n========== SIGNED IDF BM25 ==========")

signed_retriever = BM25Retriever(
    chunks,
    positive_idf=False
)

scores, matched = signed_retriever.score(query)

for index in np.argsort(-scores, kind="stable"):

    print(
        chunks[index]["document_id"],
        round(float(scores[index]), 6),
        chunks[index]["text"]
    )


assert np.isclose(scores[0], 0)

assert scores[1] < 0

assert scores[2] > 0

assert np.isclose(scores[4], 0)

print("\nAll small-corpus BM25 assertions passed.")
