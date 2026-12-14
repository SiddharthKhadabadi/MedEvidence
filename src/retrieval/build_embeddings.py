
import json
import time
import hashlib

import numpy as np
import torch

from sentence_transformers import SentenceTransformer

from .corpus import load_corpus, ROOT, CORPUS_PATH


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

OUTPUT_DIR = ROOT / "data" / "processed"

EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npy"

METADATA_PATH = OUTPUT_DIR / "embedding_metadata.json"


def main():

    chunks = load_corpus()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)
    print("Model:", MODEL_NAME)
    print("Chunks:", len(chunks))

    start = time.perf_counter()

    model = SentenceTransformer(
        MODEL_NAME,
        device=device
    )

    model_load_time = time.perf_counter() - start

    start = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    encoding_time = time.perf_counter() - start

    embeddings = embeddings.astype(np.float32)

    assert embeddings.shape == (len(chunks), 384)

    assert np.isfinite(embeddings).all()

    assert np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-5
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(EMBEDDINGS_PATH, embeddings)

    metadata = {
        "model_name": MODEL_NAME,
        "device": device,
        "chunk_count": len(chunks),
        "embedding_dimension": embeddings.shape[1],
        "normalized": True,
        "dtype": str(embeddings.dtype),
        "batch_size": 32,
        "model_load_seconds": model_load_time,
        "encoding_seconds": encoding_time,
        "storage_mb": (
            EMBEDDINGS_PATH.stat().st_size / 1e6
        ),
        "corpus_sha256": hashlib.sha256(
            CORPUS_PATH.read_bytes()
        ).hexdigest(),
        "chunk_ids": [
            chunk["chunk_id"]
            for chunk in chunks
        ]
    }

    with METADATA_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=2)

    print("\n========== EMBEDDING SUMMARY ==========")

    for key, value in metadata.items():

        if key != "chunk_ids":
            print(f"{key}: {value}")

    print("\nEmbeddings saved successfully.")


if __name__ == "__main__":
    main()
