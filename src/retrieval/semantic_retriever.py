
import json
import hashlib

import numpy as np
import torch

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .corpus import ROOT, CORPUS_PATH


class SemanticRetriever:

    def __init__(self, chunks):

        self.chunks = chunks

        processed_dir = ROOT / "data" / "processed"

        embeddings_path = processed_dir / "embeddings.npy"

        metadata_path = (
            processed_dir / "embedding_metadata.json"
        )

        # Load previously generated embeddings.
        self.embeddings = np.load(
            embeddings_path,
            allow_pickle=False
        )

        with metadata_path.open(
            "r", encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        # Verify corpus integrity.
        current_hash = hashlib.sha256(
            CORPUS_PATH.read_bytes()
        ).hexdigest()

        if current_hash != self.metadata["corpus_sha256"]:

            raise ValueError(
                "Corpus has changed. Rebuild embeddings."
            )

        current_ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        if current_ids != self.metadata["chunk_ids"]:

            raise ValueError(
                "Chunk IDs do not match embeddings."
            )

        expected_shape = (
            len(chunks),
            self.metadata["embedding_dimension"]
        )

        if self.embeddings.shape != expected_shape:

            raise ValueError(
                "Invalid embedding dimensions."
            )

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.model = SentenceTransformer(
            self.metadata["model_name"],
            device=self.device
        )

    def score(self, query):

        # Convert the query into an embedding.
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        # Compare query against all corpus embeddings.
        scores = cosine_similarity(
            query_embedding,
            self.embeddings
        )[0]

        return scores

    def search(
        self,
        query,
        top_k=5,
        max_per_document=None
    ):

        if not query.strip() or top_k <= 0:
            return []

        scores = self.score(query)

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )

        results = []

        document_counts = {}

        for index in ranked_indices:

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
                "retrieval_method": "semantic",
                "rank": len(results) + 1
            })

            document_counts[document_id] = count + 1

            if len(results) >= top_k:
                break

        return results
