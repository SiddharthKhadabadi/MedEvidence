def main():
    import json
    import hashlib
    
    from pathlib import Path
    
    import numpy as np
    
    
    backup = Path("data/backup")
    processed = Path("data/processed")
    
    old_embeddings = np.load(
        backup / "embeddings.npy",
        allow_pickle=False
    )
    
    new_embeddings = np.load(
        processed / "embeddings.npy",
        allow_pickle=False
    )
    
    old_count = len(old_embeddings)
    new_count = len(new_embeddings)
    
    with (
        processed / "embedding_metadata.json"
    ).open(encoding="utf-8") as file:
    
        metadata = json.load(file)
    
    with (
        processed / "enriched_chunks.jsonl"
    ).open(encoding="utf-8") as file:
    
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]
    
    print("Original embeddings:", old_count)
    
    print("Updated embeddings:", new_count)
    
    print("New embeddings:", new_count - old_count)
    
    print("Embedding dimensions:", new_embeddings.shape)
    
    preserved = np.array_equal(
        old_embeddings,
        new_embeddings[:old_count]
    )
    
    print("Original embeddings preserved:", preserved)
    
    assert old_count == 5021
    
    assert new_count == old_count + 1
    
    assert preserved
    
    assert len(chunks) == new_count
    
    assert metadata["chunk_count"] == new_count
    
    assert metadata["chunk_ids"] == [
        chunk["chunk_id"]
        for chunk in chunks
    ]
    
    current_hash = hashlib.sha256(
        (
            processed / "enriched_chunks.jsonl"
        ).read_bytes()
    ).hexdigest()
    
    assert current_hash == metadata["corpus_sha256"]
    
    print("Corpus hash validated: True")
    
    print("Chunk ID alignment validated: True")
    
    print("\nAll incremental indexing assertions passed.")

if __name__ == "__main__":
    main()
